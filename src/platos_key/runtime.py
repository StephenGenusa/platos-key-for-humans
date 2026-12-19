"""Adaptive Local / Hugging Face runtime profiling, canonical artifact naming,
partial-shard early-exit downloading, and Local / HF Hub staging storage.

Enables the exact same ``platos-key pipeline`` command to run on a local 24 GB
workstation or fan out large ``70B–123B+`` donor extractions on Hugging Face
Jobs (``A100`` / ``H200`` / multi-GPU) with zero manual re-wiring.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Protocol, Sequence

import torch

RuntimeMode = Literal["auto", "local", "hf"]

# Matches common transformer block layer indices inside HF safetensors keys
_LAYER_KEY_RE = re.compile(
    r"(?:^|\.)(?:layers|h|blocks|transformer\.h|decoder\.layers)\.(\d+)\."
)
_HEAD_KEY_RE = re.compile(r"(?:^|\.)(?:lm_head|output|embed_out)(?:\.|$)")
_FINAL_NORM_RE = re.compile(r"(?:^|\.)(?:model\.norm|language_model\.norm|ln_f)\.(?:weight|bias)$")
_SINGLE_BANK_RE = re.compile(
    r"^(?P<donor_key>D_.+?_L\d+)-to-(?P<recipient_key>R_.+?_L\d+)_(?P<method>[A-Za-z0-9-]+)_(?P<storage>fp32|fp16|int8|int4|pca_fp16)\.npz$"
)
_MERGED_BANK_RE = re.compile(
    r"^(?P<recipient_key>R_.+?_L\d+)_(?P<method>[A-Za-z0-9-]+)_(?P<storage>fp32|fp16|int8|int4|pca_fp16)_(?P<mix_hash>[0-9a-f]{6})(?:_(?P<tag>[A-Za-z0-9._-]+))?\.npz$"
)
_MERGED_BANK_MD_RE = re.compile(
    r"^(?P<recipient_key>R_.+?_L\d+)_(?P<method>[A-Za-z0-9-]+)_(?P<storage>fp32|fp16|int8|int4|pca_fp16)_(?P<mix_hash>[0-9a-f]{6})(?:_(?P<tag>[A-Za-z0-9._-]+))?\.md$"
)
_LEGACY_MERGED_BANK_RE = re.compile(
    r"^M_(?P<n_donors>\d+)donors-to-(?P<recipient_key>R_.+?_L\d+)_(?P<method>[A-Za-z0-9-]+)_(?P<storage>fp32|fp16|int8|int4|pca_fp16)(?:_(?P<tag>[A-Za-z0-9._-]+))?\.npz$"
)
_RECIPIENT_STATE_RE = re.compile(r"^(?P<recipient_key>R_.+?_L\d+)_(?P<catalog>[A-Za-z0-9._-]+)\.npz$")
_DONOR_STATE_RE = re.compile(r"^(?P<donor_key>D_.+?_L\d+)_(?P<catalog>[A-Za-z0-9._-]+)\.npz$")
_BRIDGE_RE = re.compile(
    r"^B_(?P<donor_key>D_.+?_L\d+)-to-(?P<recipient_key>R_.+?_L\d+)_(?P<method>[A-Za-z0-9-]+)\.npz$"
)
_GATE_RE = re.compile(r"^G_(?P<recipient_key>R_.+_L\d+)_inhook\.npz$")
# Matches size tokens like "70B", "3.5b", "1.5B", "E2B" while ignoring version suffixes like "v2b"
_PARAM_SIZE_RE = re.compile(r"(?:^|[^A-Za-z0-9.])(?:[eE])?(\d+(?:\.\d+)?)\s*[Bb](?:$|[^A-Za-z0-9])")

# Known MoE multiplier families checked before single-<N>B regex (e.g. Mixtral-8x7B != 7B, Llama-4-Scout-17B-16E != 17B)
_KNOWN_MOE_PARAMS_B: tuple[tuple[str, float], ...] = (
    ("llama-4-maverick", 400.0),
    ("llama-4-scout", 109.0),
    ("mixtral-8x22b", 141.0),
    ("mixtral-8x7b", 46.7),
)

# Known frontier model families whose Hugging Face IDs omit an explicit "<N>B" parameter count
_KNOWN_FAMILY_PARAMS_B: tuple[tuple[str, float], ...] = (
    ("kimi-k2", 1000.0),
    ("deepseek-v3", 671.0),
    ("deepseek-r1", 671.0),
    ("mistral-large", 123.0),
    ("command-a", 111.0),
    ("command-r-plus", 104.0),
    ("command-r+", 104.0),
    ("dbrx", 132.0),
    ("arctic", 480.0),
    ("grok-1", 314.0),
)

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_SIZE_UNIT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(TB|TiB|GB|GiB|MB|MiB|KB|KiB)?", re.IGNORECASE)
_INT_PREFIX_RE = re.compile(r"(\d+)")


def parse_size_gb(raw: str | float | int | None) -> float:
    """Parse human-readable HF hardware size strings (e.g. ``'20 GB'``, ``'1.5 TB'``, ``'512 MB'``) to GB."""
    if raw is None:
        return 0.0
    if isinstance(raw, (int, float)):
        return max(0.0, float(raw))
    m = _SIZE_UNIT_RE.search(str(raw).strip())
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = (m.group(2) or "GB").upper()
    if unit in ("TB", "TIB"):
        return val * 1024.0
    if unit in ("GB", "GIB"):
        return val
    if unit in ("MB", "MIB"):
        return val / 1024.0
    if unit in ("KB", "KIB"):
        return val / (1024.0 * 1024.0)
    return val


def parse_hourly_cost_usd(unit_cost_usd: float, unit_label: str) -> float:
    """Convert HF Jobs ``(unit_cost_usd, unit_label)`` pricing to USD per hour."""
    lbl = str(unit_label or "minute").strip().lower()
    cost = max(0.0, float(unit_cost_usd))
    if lbl.startswith("sec"):
        return cost * 3600.0
    if lbl.startswith("min"):
        return cost * 60.0
    if lbl.startswith("hour") or lbl.startswith("hr"):
        return cost
    return cost * 60.0


@dataclass(frozen=True)
class HFHardwareFlavor:
    """Normalized Hugging Face Jobs hardware specification and live pricing."""

    name: str
    pretty_name: str
    cpu_count: int
    ram_gb: float
    ephemeral_storage_gb: float
    gpu_count: int
    gpu_model: str | None
    gpu_vram_gb: float
    unit_cost_usd: float
    unit_label: str
    hourly_cost_usd: float
    availability: str | None = "available"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_FALLBACK_HF_HARDWARE: tuple[HFHardwareFlavor, ...] = (
    HFHardwareFlavor("cpu-basic", "CPU Basic", 2, 16.0, 20.0, 0, None, 0.0, 0.000167, "minute", 0.01),
    HFHardwareFlavor("cpu-upgrade", "CPU Upgrade", 8, 32.0, 50.0, 0, None, 0.0, 0.0005, "minute", 0.03),
    HFHardwareFlavor("cpu-performance", "CPU Performance", 16, 64.0, 200.0, 0, None, 0.0, 0.002, "minute", 0.12),
    HFHardwareFlavor("l4x1", "Nvidia L4", 8, 30.0, 150.0, 1, "L4", 24.0, 0.0133, "minute", 0.80),
    HFHardwareFlavor("l40sx1", "Nvidia L40S", 8, 62.0, 200.0, 1, "L40S", 48.0, 0.03, "minute", 1.80),
    HFHardwareFlavor("a100-large", "Nvidia A100 80GB", 12, 142.0, 300.0, 1, "A100", 80.0, 0.042, "minute", 2.52),
    HFHardwareFlavor("h200", "Nvidia H200 141GB", 16, 200.0, 1024.0, 1, "H200", 141.0, 0.075, "minute", 4.50),
    HFHardwareFlavor("a100x4", "Nvidia 4xA100 320GB", 48, 512.0, 1536.0, 4, "A100", 320.0, 0.167, "minute", 10.02),
)


def fetch_hf_jobs_hardware(
    *,
    token: str | None = None,
    api: Any = None,
    allow_fallback: bool = False,
) -> tuple[list[HFHardwareFlavor], str]:
    """Query ``HfApi.list_jobs_hardware()`` for live GPU VRAM, RAM, ephemeral disk, and USD rates."""
    try:
        client = api
        if client is None:
            from huggingface_hub import HfApi

            client = HfApi(token=token)
        raw_list = client.list_jobs_hardware(token=token) if api is None else client.list_jobs_hardware()
        parsed: list[HFHardwareFlavor] = []
        for item in raw_list:
            cpu_m = _INT_PREFIX_RE.search(str(getattr(item, "cpu", "") or ""))
            cpu_n = int(cpu_m.group(1)) if cpu_m else 0
            ram_gb = parse_size_gb(getattr(item, "ram", None))
            disk_gb = parse_size_gb(getattr(item, "ephemeral_storage", None))
            acc = getattr(item, "accelerator", None)
            if acc is not None:
                qty_m = _INT_PREFIX_RE.search(str(getattr(acc, "quantity", "1") or "1"))
                gpu_n = int(qty_m.group(1)) if qty_m else 1
                gpu_model = str(getattr(acc, "model", "") or "") or None
                gpu_vram = parse_size_gb(getattr(acc, "vram", None))
            else:
                gpu_n = 0
                gpu_model = None
                gpu_vram = 0.0
            uc = float(getattr(item, "unit_cost_usd", 0.0) or 0.0)
            ul = str(getattr(item, "unit_label", "minute") or "minute")
            parsed.append(
                HFHardwareFlavor(
                    name=str(getattr(item, "name")),
                    pretty_name=str(getattr(item, "pretty_name", getattr(item, "name"))),
                    cpu_count=cpu_n,
                    ram_gb=round(ram_gb, 2),
                    ephemeral_storage_gb=round(disk_gb, 2),
                    gpu_count=gpu_n,
                    gpu_model=gpu_model,
                    gpu_vram_gb=round(gpu_vram, 2),
                    unit_cost_usd=uc,
                    unit_label=ul,
                    hourly_cost_usd=round(parse_hourly_cost_usd(uc, ul), 4),
                    availability=getattr(item, "availability", None),
                )
            )
        return parsed, "hf_api"
    except Exception:
        if allow_fallback:
            return list(_FALLBACK_HF_HARDWARE), "fallback_static"
        raise


# ---------------------------------------------------------------------------
# Canonical R_ / D_ / B_ / D_...-to-R_ / M_...-to-R_ / G_ Naming Helpers
# ---------------------------------------------------------------------------


def normalize_method_tag(method: str) -> str:
    """Normalize method names (e.g. ``'teacher_kl'`` -> ``'teacherkl'``) consistently."""
    m = re.sub(r"[^A-Za-z0-9-]+", "", str(method).strip().lower())
    return m or "procrustes"


def model_slug(model_id: str) -> str:
    """Return a clean, portable model-name slug without org or local directory prefixes.

    Examples:
      - ``"Qwen/Qwen4-35B-A3B"`` -> ``"Qwen4-35B-A3B"``
      - ``"meta-llama/Llama-3.3-70B-Instruct"`` -> ``"Llama-3.3-70B-Instruct"``
      - ``"/path/to/local/Qwen4-35B-A3B"`` -> ``"Qwen4-35B-A3B"``
    """
    raw = str(model_id).strip().rstrip("/\\")
    if not raw:
        raise ValueError("model_id must be non-empty")
    if "/" in raw or "\\" in raw:
        raw = re.split(r"[/\\]", raw)[-1]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", raw)
    slug = re.sub(r"-{2,}", "-", slug).strip("-")
    if not slug:
        raise ValueError(f"Could not derive safe slug from model_id={model_id!r}")
    return slug


def catalog_slug(name: str) -> str:
    """Sanitize a catalog label for filenames."""
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", str(name).strip()).strip("-")
    return s or "catalog"


def recipient_key(recipient_model: str, recipient_layer: int) -> str:
    """Canonical recipient identifier: ``R_<Vendor>-<Model>_L<layer>``."""
    return f"R_{model_slug(recipient_model)}_L{int(recipient_layer)}"


def donor_key(donor_model: str, donor_layer: int) -> str:
    """Canonical donor identifier: ``D_<Vendor>-<Model>_L<layer>``."""
    return f"D_{model_slug(donor_model)}_L{int(donor_layer)}"


def recipient_state_filename(recipient_model: str, recipient_layer: int, catalog_name: str) -> str:
    """Relative store path for a cached recipient extraction archive."""
    return f"recipients/{recipient_key(recipient_model, recipient_layer)}_{catalog_slug(catalog_name)}.npz"


def donor_state_filename(donor_model: str, donor_layer: int, catalog_name: str) -> str:
    """Relative store path for a reusable raw donor extraction archive."""
    return f"donors/{donor_key(donor_model, donor_layer)}_{catalog_slug(catalog_name)}.npz"


def bridge_filename(
    donor_model: str,
    donor_layer: int,
    recipient_model: str,
    recipient_layer: int,
    method: str = "procrustes",
) -> str:
    """Relative store path for a fitted/refined alignment Bridge ``.npz``."""
    m = normalize_method_tag(method)
    return f"bridges/B_{donor_key(donor_model, donor_layer)}-to-{recipient_key(recipient_model, recipient_layer)}_{m}.npz"


def single_donor_bank_filename(
    donor_model: str,
    donor_layer: int,
    recipient_model: str,
    recipient_layer: int,
    method: str = "procrustes",
    storage: str = "int8",
) -> str:
    """Relative store path for a standalone single-donor ``SubjectDeltaBank``."""
    m = normalize_method_tag(method)
    return (
        f"banks/{donor_key(donor_model, donor_layer)}"
        f"-to-{recipient_key(recipient_model, recipient_layer)}_{m}_{storage}.npz"
    )


def donor_mix_hash(donor_keys: Sequence[str]) -> str:
    """Return a deterministic 6-hex SHA-256 fingerprint of a sorted list of donor identifiers."""
    cleaned = sorted(str(k).strip() for k in donor_keys if str(k).strip())
    if not cleaned:
        return "000000"
    return hashlib.sha256("\n".join(cleaned).encode("utf-8")).hexdigest()[:6]


def merged_bank_filename(
    recipient_model: str,
    recipient_layer: int,
    *,
    donor_keys: Sequence[str],
    method: str = "procrustes",
    storage: str = "int4",
    tag: str | None = None,
) -> str:
    """Relative store path for a final merged ``SubjectDeltaBank``:
    ``banks/R_<Model>_L<Lr>_<method>_<storage>_<mix6>[_<tag>].npz``.
    """
    m = normalize_method_tag(method)
    mix_h = donor_mix_hash(donor_keys)
    suffix = f"_{catalog_slug(tag)}" if tag else ""
    return f"banks/{recipient_key(recipient_model, recipient_layer)}_{m}_{storage}_{mix_h}{suffix}.npz"


def merged_bank_markdown_filename(merged_rel_path: str | Path) -> str:
    """Relative store path for the companion Markdown sidecar describing a merged bank."""
    clean = _norm_rel(str(merged_rel_path))
    if clean.endswith(".npz"):
        return clean[:-4] + ".md"
    return clean + ".md"


def gate_filename(recipient_model: str, recipient_layer: int) -> str:
    """Relative store path for a recipient's 1-pass ``InHookUncertaintyGate``."""
    return f"gates/G_{recipient_key(recipient_model, recipient_layer)}_inhook.npz"


def recipient_confidence_filename(recipient_model: str, recipient_layer: int, catalog_name: str) -> str:
    """Relative store path for a compact recipient confidence-scores sidecar (avoids loading full R_ states on merge)."""
    return f"recipients/C_{recipient_key(recipient_model, recipient_layer)}_{catalog_slug(catalog_name)}.npz"


def cal_deltas_filename(
    donor_model: str,
    donor_layer: int,
    recipient_model: str,
    recipient_layer: int,
    method: str = "procrustes",
) -> str:
    """Relative store path for compact int8 calibration deltas used for multi-donor merged norm clipping."""
    m = normalize_method_tag(method)
    return f"bridges/CD_{donor_key(donor_model, donor_layer)}-to-{recipient_key(recipient_model, recipient_layer)}_{m}.npz"


def meta_sidecar_filename(rel_path: str) -> str:
    """Relative store path for a tiny JSON provenance sidecar under ``manifests/``."""
    return f"manifests/{_norm_rel(rel_path)}.meta.json"


def parse_bank_filename(path_or_name: str | Path) -> dict[str, Any] | None:
    """Parse canonical ``D_...-to-R_...`` or ``R_..._<mix6>`` (plus legacy ``M_...``) bank filenames."""
    name = Path(path_or_name).name
    m_single = _SINGLE_BANK_RE.match(name)
    if m_single:
        return {
            "kind": "single_donor",
            "donor_key": m_single.group("donor_key"),
            "recipient_key": m_single.group("recipient_key"),
            "method": m_single.group("method"),
            "storage": m_single.group("storage"),
        }
    m_merged = _MERGED_BANK_RE.match(name)
    if m_merged:
        return {
            "kind": "merged",
            "recipient_key": m_merged.group("recipient_key"),
            "method": m_merged.group("method"),
            "storage": m_merged.group("storage"),
            "mix_hash": m_merged.group("mix_hash"),
            "tag": m_merged.group("tag"),
        }
    m_legacy = _LEGACY_MERGED_BANK_RE.match(name)
    if m_legacy:
        return {
            "kind": "merged",
            "n_donors": int(m_legacy.group("n_donors")),
            "recipient_key": m_legacy.group("recipient_key"),
            "method": m_legacy.group("method"),
            "storage": m_legacy.group("storage"),
            "mix_hash": None,
            "tag": m_legacy.group("tag"),
        }
    return None


def parse_artifact_filename(path_or_name: str | Path) -> dict[str, Any] | None:
    """Parse any canonical pipeline artifact filename (``R_``, ``D_``, ``B_``, ``D_...-to-R_``, ``R_..._<mix6>``, ``.md``, ``G_``)."""
    bank_parsed = parse_bank_filename(path_or_name)
    if bank_parsed is not None:
        return bank_parsed
    name = Path(path_or_name).name
    m_md = _MERGED_BANK_MD_RE.match(name)
    if m_md:
        return {
            "kind": "merged_markdown",
            "recipient_key": m_md.group("recipient_key"),
            "method": m_md.group("method"),
            "storage": m_md.group("storage"),
            "mix_hash": m_md.group("mix_hash"),
            "tag": m_md.group("tag"),
        }
    m_b = _BRIDGE_RE.match(name)
    if m_b:
        return {
            "kind": "bridge",
            "donor_key": m_b.group("donor_key"),
            "recipient_key": m_b.group("recipient_key"),
            "method": m_b.group("method"),
        }
    m_g = _GATE_RE.match(name)
    if m_g:
        return {
            "kind": "gate",
            "recipient_key": m_g.group("recipient_key"),
        }
    m_r = _RECIPIENT_STATE_RE.match(name)
    if m_r:
        return {
            "kind": "recipient_states",
            "recipient_key": m_r.group("recipient_key"),
            "catalog": m_r.group("catalog"),
        }
    m_d = _DONOR_STATE_RE.match(name)
    if m_d:
        return {
            "kind": "donor_states",
            "donor_key": m_d.group("donor_key"),
            "catalog": m_d.group("catalog"),
        }
    return None


def probe_model_metadata(
    model_id: str,
    *,
    local_files_only: bool = False,
    token: str | None = None,
    max_loaded_layers: int | None = None,
    include_lm_head: bool = False,
) -> dict[str, Any]:
    """Read ``config.json`` and ``model.safetensors.index.json`` (without downloading weights)
    to determine exact ``orig_num_layers``, ``hidden_size``, ``hc_count`` (including ``hc_mult``),
    ``ple_layer_ids``, ``engram_layer_ids``, quantization metadata, and ``total_weight_bytes``.
    """
    info: dict[str, Any] = {
        "model_id": str(model_id),
        "orig_num_layers": None,
        "hidden_size": None,
        "hc_count": 1,
        "unfolded_hidden_size": None,
        "ple_layer_ids": [],
        "first_layer_after_ple": 1,
        "engram_layer_ids": [],
        "first_layer_after_engram": 1,
        "min_recommended_layer": 1,
        "hidden_size_per_layer_input": 0,
        "loop_num_passes": 1,
        "total_weight_bytes": None,
        "early_exit_shard_frac": None,
        "is_prequantized": False,
        "quant_method": None,
        "expert_dtype": None,
        "scale_fmt": None,
        "min_gpu_arch": "any",
    }
    p = Path(model_id)
    cfg_obj: dict[str, Any] | None = None
    idx_obj: dict[str, Any] | None = None

    if p.is_dir():
        cfg_file = p / "config.json"
        if cfg_file.is_file():
            cfg_obj = json.loads(cfg_file.read_text(encoding="utf-8"))
        idx_file = p / "model.safetensors.index.json"
        if idx_file.is_file():
            idx_obj = json.loads(idx_file.read_text(encoding="utf-8"))
    else:
        try:
            from huggingface_hub import hf_hub_download

            cfg_dl = hf_hub_download(
                repo_id=model_id, filename="config.json", local_files_only=local_files_only, token=token
            )
            cfg_obj = json.loads(Path(cfg_dl).read_text(encoding="utf-8"))
        except Exception:
            cfg_obj = None
        try:
            from huggingface_hub import hf_hub_download

            idx_dl = hf_hub_download(
                repo_id=model_id,
                filename="model.safetensors.index.json",
                local_files_only=local_files_only,
                token=token,
            )
            idx_obj = json.loads(Path(idx_dl).read_text(encoding="utf-8"))
        except Exception:
            idx_obj = None

    if isinstance(cfg_obj, dict):
        tc = cfg_obj.get("text_config") if isinstance(cfg_obj.get("text_config"), dict) else cfg_obj
        layers = tc.get("num_hidden_layers") or tc.get("n_layer") or cfg_obj.get("num_hidden_layers")
        hdim = tc.get("hidden_size") or tc.get("n_embd") or cfg_obj.get("hidden_size")
        hc_raw = tc.get("hc_count") or tc.get("hc_mult") or cfg_obj.get("hc_count") or cfg_obj.get("hc_mult") or 1
        hc = max(1, int(hc_raw))
        info["orig_num_layers"] = int(layers) if layers is not None else None
        info["hidden_size"] = int(hdim) if hdim is not None else None
        info["hc_count"] = hc
        info["unfolded_hidden_size"] = (int(hdim) * hc) if hdim is not None else None
        ple_ids = [int(i) for i in (tc.get("ple_layer_ids") or cfg_obj.get("ple_layer_ids") or [])]
        engram_ids = [int(i) for i in (tc.get("engram_layer_ids") or cfg_obj.get("engram_layer_ids") or [])]
        first_ple = (max(ple_ids) + 2) if ple_ids else 1
        first_engram = (max(engram_ids) + 2) if engram_ids else 1
        info["ple_layer_ids"] = ple_ids
        info["first_layer_after_ple"] = first_ple
        info["engram_layer_ids"] = engram_ids
        info["first_layer_after_engram"] = first_engram
        info["min_recommended_layer"] = max(first_ple, first_engram)
        info["hidden_size_per_layer_input"] = int(tc.get("hidden_size_per_layer_input", 0) or 0)
        info["loop_num_passes"] = int(tc.get("loop_num_passes", 1) or 1)
        qcfg = cfg_obj.get("quantization_config") or (tc.get("quantization_config") if isinstance(tc, dict) else None)
        if isinstance(qcfg, dict) and qcfg.get("quant_method"):
            qm = str(qcfg.get("quant_method")).strip().lower()
            ed = str(qcfg.get("expert_dtype")).strip().lower() if qcfg.get("expert_dtype") else None
            sf = str(qcfg.get("scale_fmt")).strip().lower() if qcfg.get("scale_fmt") else None
            info["is_prequantized"] = True
            info["quant_method"] = qm
            info["expert_dtype"] = ed
            info["scale_fmt"] = sf
            fp4_tags = ("fp4", "mxfp4", "nvfp4")
            fp8_tags = ("fp8", "fbgemm_fp8", "finegrained_fp8")
            if any(t in qm for t in fp4_tags) or (ed is not None and any(t in ed for t in fp4_tags)):
                info["min_gpu_arch"] = "fp4"
            elif any(t in qm for t in fp8_tags) or sf == "ue8m0":
                info["min_gpu_arch"] = "fp8"

    if isinstance(idx_obj, dict):
        meta = idx_obj.get("metadata")
        if isinstance(meta, dict) and meta.get("total_size"):
            info["total_weight_bytes"] = int(meta["total_size"])
        wm = idx_obj.get("weight_map")
        if max_loaded_layers is not None and isinstance(wm, Mapping) and wm:
            _, st = select_early_exit_shards(wm, int(max_loaded_layers), include_lm_head=include_lm_head)
            if st["total_shards"] >= 2:
                info["early_exit_shard_frac"] = round(float(st["kept_shards"]) / float(st["total_shards"]), 4)

    info["estimated_params_b"] = estimate_params_billions(
        model_id, total_weight_bytes=info["total_weight_bytes"]
    )
    return info


def probe_early_exit_shard_fraction(
    model_id: str,
    max_loaded_layers: int,
    *,
    include_lm_head: bool = False,
    local_files_only: bool = False,
    token: str | None = None,
) -> float | None:
    """Compute the exact ``kept_shards / total_shards`` fraction from ``model.safetensors.index.json``."""
    if int(max_loaded_layers) < 1:
        return None
    p = Path(model_id)
    idx_obj: dict[str, Any] | None = None
    if p.is_dir():
        idx_file = p / "model.safetensors.index.json"
        if idx_file.is_file():
            idx_obj = json.loads(idx_file.read_text(encoding="utf-8"))
    else:
        try:
            from huggingface_hub import hf_hub_download

            idx_dl = hf_hub_download(
                repo_id=model_id,
                filename="model.safetensors.index.json",
                local_files_only=local_files_only,
                token=token,
            )
            idx_obj = json.loads(Path(idx_dl).read_text(encoding="utf-8"))
        except Exception:
            idx_obj = None
    if not isinstance(idx_obj, dict):
        return None
    wm = idx_obj.get("weight_map")
    if not isinstance(wm, Mapping) or not wm:
        return None
    _, st = select_early_exit_shards(wm, int(max_loaded_layers), include_lm_head=include_lm_head)
    if st["total_shards"] < 2:
        return None
    return float(st["kept_shards"]) / float(st["total_shards"])


@dataclass(frozen=True)
class ResourceEstimate:
    """Pre-flight GPU VRAM and peak disk budget check for local or HF Jobs execution."""

    model_id: str
    estimated_params_b: float
    effective_params_b: float
    selected_precision: Literal["bf16", "int4", "native_quant", "cpu"]
    bf16_vram_gb: float
    int4_vram_gb: float
    required_vram_gb: float
    available_vram_gb: float
    vram_ok: bool
    shards_disk_gb: float
    states_and_checkpoints_disk_gb: float
    peak_disk_gb: float
    available_disk_gb: float
    disk_ok: bool
    recommended_hf_flavor: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_resource_requirements(
    *,
    model_id: str,
    profile: RuntimeProfile,
    n_subjects: int,
    hidden_size: int = 4096,
    layer_frac: float = 0.35,
    exact_shard_frac: float | None = None,
    include_full_model: bool = False,
    include_jepa_backward: bool = False,
    total_weight_bytes: int | None = None,
    local_weights_cached: bool = False,
    force_4bit: bool = False,
    is_prequantized: bool = False,
    min_gpu_arch: Literal["any", "fp8", "fp4"] = "any",
) -> ResourceEstimate:
    """Estimate GPU VRAM (bf16, 4-bit floor, native pre-quantized, JEPA backward) and peak disk space."""
    params_b = estimate_params_billions(model_id, total_weight_bytes=total_weight_bytes)
    full = bool(include_full_model or include_jepa_backward)
    if full:
        eff_frac = 1.0
    elif exact_shard_frac is not None:
        eff_frac = min(1.0, max(0.05, float(exact_shard_frac)))
    else:
        eff_frac = min(1.0, max(0.15, float(layer_frac) + 0.05))
    eff_params_b = params_b * eff_frac

    # Backward pass with gradient checkpointing + top-k lm_head logits needs extra activation headroom
    bwd_overhead = max(4.0, 0.25 * params_b) if include_jepa_backward else 1.5
    if is_prequantized:
        weight_gib = (
            float(total_weight_bytes) / (1024.0**3)
            if (total_weight_bytes is not None and int(total_weight_bytes) > 0)
            else params_b * 2.0
        )
        # Pre-quantized FP8/FP4 weights load in their native packed dtype; bitsandbytes 4-bit cannot stack on top
        native_vram = (weight_gib * eff_frac) * 1.15 + bwd_overhead
        bf16_vram = native_vram
        int4_vram = native_vram
    else:
        bf16_vram = eff_params_b * 2.2 + bwd_overhead
        int4_vram = eff_params_b * 0.65 + (max(4.0, 0.20 * params_b) if include_jepa_backward else 1.5)

    if profile.device == "cpu":
        selected: Literal["bf16", "int4", "native_quant", "cpu"] = "cpu"
        req_vram = 0.0
        vram_ok = True
    elif is_prequantized:
        selected = "native_quant"
        req_vram = bf16_vram
        vram_ok = req_vram <= (0.85 * profile.total_vram_gb)
    else:
        if (not force_4bit) and bf16_vram <= (0.85 * profile.total_vram_gb):
            selected = "bf16"
            req_vram = bf16_vram
        else:
            selected = "int4"
            req_vram = int4_vram
        vram_ok = req_vram <= (0.90 * profile.total_vram_gb)

    # Disk estimate: downloaded shards (partial if shard pruning active, full otherwise)
    # + .checkpoints/*.npy + temp .npz export + staging cache mirror + bank/bridge work files + buffer
    if local_weights_cached:
        shards_gb = 0.0
    elif total_weight_bytes is not None and int(total_weight_bytes) > 0:
        disk_total_gb = float(total_weight_bytes) / (1024.0**3)
        shards_gb = (disk_total_gb * eff_frac if (profile.use_partial_shard_download and not full) else disk_total_gb) * 1.03
    elif profile.use_partial_shard_download and not full:
        shards_gb = eff_params_b * 2.05
    else:
        shards_gb = params_b * 2.05
    raw_states_gb = (int(n_subjects) * int(hidden_size) * 4.0) / (1024.0**3)
    states_and_ckpt_gb = raw_states_gb * 2.6 + 1.0
    peak_disk_gb = shards_gb + states_and_ckpt_gb + 4.0
    disk_ok = profile.free_disk_gb >= peak_disk_gb

    if min_gpu_arch == "fp4":
        if bf16_vram <= 80.0:
            rec_flavor = "rtx-pro-6000"
        elif bf16_vram <= 160.0:
            rec_flavor = "rtx-pro-6000x2"
        elif bf16_vram <= 325.0:
            rec_flavor = "rtx-pro-6000x4"
        else:
            rec_flavor = "rtx-pro-6000x8"
    elif min_gpu_arch == "fp8":
        if bf16_vram <= 40.0:
            rec_flavor = "l40sx1"
        elif bf16_vram <= 120.0:
            rec_flavor = "h200"
        elif bf16_vram <= 240.0:
            rec_flavor = "h200x2"
        else:
            rec_flavor = "h200x4"
    elif bf16_vram <= 68.0:
        rec_flavor = "a100-large"
    elif bf16_vram <= 122.0:
        rec_flavor = "h200"
    else:
        rec_flavor = "a100x4"

    return ResourceEstimate(
        model_id=model_id,
        estimated_params_b=round(params_b, 2),
        effective_params_b=round(eff_params_b, 2),
        selected_precision=selected,
        bf16_vram_gb=round(bf16_vram, 2),
        int4_vram_gb=round(int4_vram, 2),
        required_vram_gb=round(req_vram, 2),
        available_vram_gb=round(profile.total_vram_gb, 2),
        vram_ok=vram_ok,
        shards_disk_gb=round(shards_gb, 2),
        states_and_checkpoints_disk_gb=round(states_and_ckpt_gb, 2),
        peak_disk_gb=round(peak_disk_gb, 2),
        available_disk_gb=round(profile.free_disk_gb, 2),
        disk_ok=disk_ok,
        recommended_hf_flavor=rec_flavor,
    )


def estimate_params_billions(
    model_id: str,
    default: float = 8.0,
    *,
    total_weight_bytes: int | None = None,
) -> float:
    """Estimate total parameter count (in billions) from weight size, known families, or model ID."""
    if total_weight_bytes is not None and int(total_weight_bytes) > 0:
        # Assume standard 2-byte bf16/fp16 checkpoint storage
        return round(float(total_weight_bytes) / (2.0 * 1e9), 2)

    low = str(model_id).lower()
    for moe_key, params_b in _KNOWN_MOE_PARAMS_B:
        if moe_key in low:
            return float(params_b)

    # Explicit size tokens (e.g. DeepSeek-R1-Distill-Qwen-7B -> 7.0B) take precedence over family defaults
    m = _PARAM_SIZE_RE.search(str(model_id))
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass

    for family_key, params_b in _KNOWN_FAMILY_PARAMS_B:
        if family_key in low:
            return float(params_b)
    return float(default)


# ---------------------------------------------------------------------------
# RuntimeProfile: Local vs. Hugging Face Auto-Adaptation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RuntimeProfile:
    """Hardware- and environment-aware execution profile for adaptive distillation."""

    mode: Literal["local", "hf"]
    device: Literal["cuda", "cpu"]
    num_gpus: int
    gpu_vram_gb: float
    total_vram_gb: float
    bf16_supported: bool
    free_disk_gb: float
    evict_cache_after_donor: bool
    use_partial_shard_download: bool
    extraction_batch_size: int
    chunk_size: int
    staging_repo: str | None = None

    @classmethod
    def detect(
        cls,
        *,
        mode: RuntimeMode = "auto",
        staging_repo: str | None = None,
        env: Mapping[str, str] | None = None,
        gpu_vram_gb_list: Sequence[float] | None = None,
        bf16_supported: bool | None = None,
        free_disk_gb: float | None = None,
        work_dir: str | Path = ".",
    ) -> RuntimeProfile:
        """Auto-detect local workstation vs. Hugging Face Jobs/Spaces runtime settings."""
        env_map = os.environ if env is None else env
        in_hf_env = bool(
            env_map.get("HF_JOB_ID")
            or env_map.get("SPACE_ID")
            or env_map.get("HF_ENDPOINT_JOB")
        )
        resolved_mode: Literal["local", "hf"]
        if mode == "auto":
            resolved_mode = "hf" if in_hf_env else "local"
        elif mode in ("local", "hf"):
            resolved_mode = mode
        else:
            raise ValueError(f"Unsupported runtime mode: {mode!r}; expected 'auto', 'local', or 'hf'")

        if gpu_vram_gb_list is None:
            if torch.cuda.is_available():
                vrams = [
                    float(torch.cuda.get_device_properties(i).total_memory) / (1024.0**3)
                    for i in range(torch.cuda.device_count())
                ]
            else:
                vrams = []
        else:
            vrams = [float(v) for v in gpu_vram_gb_list]

        num_gpus = len(vrams)
        device: Literal["cuda", "cpu"] = "cuda" if num_gpus > 0 else "cpu"
        gpu_vram = max(vrams) if vrams else 0.0
        total_vram = sum(vrams)

        if bf16_supported is None:
            bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()) if num_gpus > 0 else False
        else:
            bf16 = bool(bf16_supported)

        if free_disk_gb is None:
            target = Path(work_dir)
            probe = target if target.exists() else Path(".")
            free_disk = float(shutil.disk_usage(probe).free) / (1024.0**3)
        else:
            free_disk = float(free_disk_gb)

        if num_gpus == 0:
            batch_size = 32
        elif gpu_vram >= 100.0:
            batch_size = 256
        elif gpu_vram >= 40.0:
            batch_size = 128
        else:
            batch_size = 64

        chunk_size = 50_000 if resolved_mode == "hf" else 25_000
        evict_cache = resolved_mode == "hf"
        partial_shards = resolved_mode == "hf" or free_disk < 120.0

        return cls(
            mode=resolved_mode,
            device=device,
            num_gpus=num_gpus,
            gpu_vram_gb=round(gpu_vram, 2),
            total_vram_gb=round(total_vram, 2),
            bf16_supported=bf16,
            free_disk_gb=round(free_disk, 2),
            evict_cache_after_donor=evict_cache,
            use_partial_shard_download=partial_shards,
            extraction_batch_size=batch_size,
            chunk_size=chunk_size,
            staging_repo=staging_repo,
        )

    def model_load_kwargs(
        self,
        *,
        estimated_params_b: float,
        layer_frac: float = 0.32,
        exact_shard_frac: float | None = None,
        include_full_model: bool = False,
        include_jepa_backward: bool = False,
        force_4bit: bool = False,
        is_prequantized: bool = False,
    ) -> dict[str, Any]:
        """Choose optimal ``HFModelAdapter`` loading kwargs (``bf16`` vs ``4-bit`` vs native pre-quantized, ``device_map``)."""
        if self.device == "cpu":
            return {
                "device": "cpu",
                "load_in_4bit": False,
                "device_map": None,
            }

        full = bool(include_full_model or include_jepa_backward)
        if full:
            eff_frac = 1.0
        elif exact_shard_frac is not None:
            eff_frac = min(1.0, max(0.05, float(exact_shard_frac)))
        else:
            eff_frac = min(1.0, max(0.15, float(layer_frac) + 0.05))
        eff_params_b = float(estimated_params_b) * eff_frac
        bwd_overhead = max(4.0, 0.25 * float(estimated_params_b)) if include_jepa_backward else 1.5
        bf16_gib = eff_params_b * 2.2 + bwd_overhead
        fits_bf16_single = bf16_gib <= (0.85 * self.gpu_vram_gb)
        fits_bf16_total = bf16_gib <= (0.85 * self.total_vram_gb)

        # Never stack bitsandbytes 4-bit quantization onto an already pre-quantized (FP8/FP4/AWQ/GPTQ) model
        use_4bit = False if is_prequantized else bool(force_4bit or (not fits_bf16_total))
        device_map: str | dict[str, int] | None = None
        if self.num_gpus >= 2 and (not fits_bf16_single or use_4bit or is_prequantized):
            device_map = "auto"
        elif not use_4bit and eff_params_b >= 15.0:
            # Stream directly onto GPU 0 to avoid 2x host-RAM spike on large checkpoints
            device_map = {"": 0}

        out_kw: dict[str, Any] = {
            "device": None if device_map is not None else "cuda",
            "dtype": torch.bfloat16 if self.bf16_supported else torch.float16,
            "load_in_4bit": use_4bit,
            "device_map": device_map,
        }
        if device_map == "auto" and self.num_gpus >= 2 and self.gpu_vram_gb > 0:
            # Prevent accelerate from packing GPU 0 to ~99% (leaving <100 MiB for lm_head/batch activations)
            # while secondary GPUs sit underutilized. Give GPU 0 extra activation headroom when total VRAM allows.
            per_gpu = float(self.gpu_vram_gb)
            caps_comfortable = [
                max(1, int(per_gpu * (0.78 if idx == 0 else 0.85)))
                for idx in range(self.num_gpus)
            ]
            caps_tight = [max(1, int(per_gpu * 0.90)) for _ in range(self.num_gpus)]
            eff_need = (eff_params_b * 0.65 + 2.0) if use_4bit else bf16_gib
            chosen_caps = caps_comfortable if sum(caps_comfortable) >= eff_need else caps_tight
            out_kw["max_memory"] = {idx: f"{cap}GiB" for idx, cap in enumerate(chosen_caps)}
        return out_kw

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Partial-Shard Early-Exit Safetensors Downloader
# ---------------------------------------------------------------------------


def select_early_exit_shards(
    weight_map: Mapping[str, str],
    max_loaded_layers: int,
    *,
    include_lm_head: bool = False,
) -> tuple[list[str], dict[str, int]]:
    """Select the minimal set of safetensors shards required to load layers ``0..max_loaded_layers-1``."""
    if max_loaded_layers < 1:
        raise ValueError(f"max_loaded_layers must be >= 1, got {max_loaded_layers}")

    all_shards = sorted(set(weight_map.values()))
    needed: set[str] = set()
    for tensor_name, shard in weight_map.items():
        m = _LAYER_KEY_RE.search(tensor_name)
        if m is not None:
            if int(m.group(1)) < max_loaded_layers:
                needed.add(shard)
            continue
        if _HEAD_KEY_RE.search(tensor_name) is not None:
            if include_lm_head:
                needed.add(shard)
            continue
        if not include_lm_head and _FINAL_NORM_RE.search(tensor_name) is not None:
            continue
        needed.add(shard)

    kept = sorted(needed)
    stats = {
        "kept_shards": len(kept),
        "total_shards": len(all_shards),
        "skipped_shards": len(all_shards) - len(kept),
    }
    return kept, stats


def filter_safetensors_index(
    index_obj: Mapping[str, Any],
    max_loaded_layers: int,
    *,
    include_lm_head: bool = False,
) -> tuple[dict[str, Any], list[str], dict[str, int]]:
    """Return a filtered ``model.safetensors.index.json`` dict matching only the kept early-exit shards.

    Rewriting the index ensures ``transformers.AutoModelForCausalLM.from_pretrained()`` never
    attempts to open skipped upper-layer shards.
    """
    weight_map = index_obj.get("weight_map", {})
    if not isinstance(weight_map, Mapping) or not weight_map:
        raise ValueError("Empty weight_map in safetensors index")
    kept_shards, stats = select_early_exit_shards(
        weight_map, max_loaded_layers, include_lm_head=include_lm_head
    )
    kept_set = set(kept_shards)
    filtered_weight_map: dict[str, str] = {}
    for tensor_name, shard in weight_map.items():
        if shard not in kept_set:
            continue
        m = _LAYER_KEY_RE.search(tensor_name)
        if m is not None:
            if int(m.group(1)) >= max_loaded_layers:
                continue
        elif not include_lm_head and (
            _HEAD_KEY_RE.search(tensor_name) is not None
            or _FINAL_NORM_RE.search(tensor_name) is not None
        ):
            continue
        filtered_weight_map[tensor_name] = shard

    filtered_index = {
        "metadata": dict(index_obj.get("metadata", {})),
        "weight_map": filtered_weight_map,
    }
    return filtered_index, kept_shards, stats


def download_early_exit_shards(
    model_id: str,
    max_loaded_layers: int,
    *,
    local_dir: str | Path,
    include_lm_head: bool = False,
    token: str | None = None,
) -> tuple[Path, dict[str, int]]:
    """Download config/tokenizer files plus *only* the early-exit safetensors shards, then rewrite
    ``model.safetensors.index.json`` so ``AutoModelForCausalLM.from_pretrained`` loads cleanly.

    Automatically skips shard pruning for packed-PLE (e.g., Gemma-4 E2B/E4B) or looped models
    whose full depth is required by ``HFModelAdapter``, and only falls back to full download when
    the repo has no ``model.safetensors.index.json`` (``EntryNotFoundError``).
    """
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.errors import EntryNotFoundError

    dest = Path(local_dir)
    dest.mkdir(parents=True, exist_ok=True)

    # Check config first for packed-PLE / looped architectures that cannot truncate layers
    try:
        cfg_path = hf_hub_download(repo_id=model_id, filename="config.json", local_dir=str(dest), token=token)
        cfg_obj = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        target_cfg = cfg_obj.get("text_config") if isinstance(cfg_obj.get("text_config"), dict) else cfg_obj
        ple_dim = int(target_cfg.get("hidden_size_per_layer_input", 0) or 0)
        loop_passes = int(target_cfg.get("loop_num_passes", 1) or 1)
        if ple_dim > 0 or loop_passes > 1:
            snapshot_download(repo_id=model_id, local_dir=str(dest), token=token)
            return dest, {"kept_shards": 1, "total_shards": 1, "skipped_shards": 0}
    except EntryNotFoundError:
        pass

    index_name = "model.safetensors.index.json"
    try:
        idx_path = hf_hub_download(
            repo_id=model_id,
            filename=index_name,
            local_dir=str(dest),
            token=token,
        )
    except EntryNotFoundError:
        snapshot_download(repo_id=model_id, local_dir=str(dest), token=token)
        return dest, {"kept_shards": 1, "total_shards": 1, "skipped_shards": 0}

    index_obj = json.loads(Path(idx_path).read_text(encoding="utf-8"))
    filtered_index, shards, stats = filter_safetensors_index(
        index_obj, max_loaded_layers, include_lm_head=include_lm_head
    )
    allow_patterns = [
        "*.json",
        "*.jinja",
        "*.bpe",
        "*.spm",
        "tokenizer*",
        "*.model",
        "*.txt",
        "*.tiktoken",
        *shards,
    ]
    snapshot_download(
        repo_id=model_id,
        local_dir=str(dest),
        allow_patterns=allow_patterns,
        token=token,
    )
    # Rewrite index AFTER snapshot_download so "*.json" does not clobber our filtered weight_map
    (dest / index_name).write_text(json.dumps(filtered_index, indent=2), encoding="utf-8")
    return dest, stats


# ---------------------------------------------------------------------------
# ArtifactStore: Unified LocalStore & HFStagingStore
# ---------------------------------------------------------------------------


class ArtifactStore(Protocol):
    """Unified content-addressed artifact store for local disk or HF Hub staging repos."""

    def exists(self, rel_path: str) -> bool: ...
    def get(self, rel_path: str) -> Path: ...
    def put(self, local_path: str | Path, rel_path: str, *, message: str | None = None) -> str: ...
    def list(self, prefix: str = "") -> list[str]: ...


def _norm_rel(rel_path: str) -> str:
    raw = str(rel_path).strip()
    if not raw or raw.startswith(("/", "\\")) or _WINDOWS_DRIVE_RE.match(raw):
        raise ValueError(f"Invalid relative store path: {rel_path!r}")
    norm = raw.replace("\\", "/")
    parts = [p for p in norm.split("/") if p != ""]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Invalid relative store path: {rel_path!r}")
    return "/".join(parts)


class LocalStore:
    """Local filesystem ``ArtifactStore`` with atomic writes and path-containment verification."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._root_resolved = self.root.resolve()

    def _full(self, rel_path: str) -> Path:
        p = self.root / _norm_rel(rel_path)
        resolved = p.resolve()
        if not resolved.is_relative_to(self._root_resolved):
            raise ValueError(f"Invalid relative store path (escapes root): {rel_path!r}")
        return p

    def exists(self, rel_path: str) -> bool:
        return self._full(rel_path).is_file()

    def get(self, rel_path: str) -> Path:
        p = self._full(rel_path)
        if not p.is_file():
            raise FileNotFoundError(f"Artifact not found in LocalStore: {rel_path}")
        return p

    def put(self, local_path: str | Path, rel_path: str, *, message: str | None = None) -> str:
        del message
        src = Path(local_path)
        dst = self._full(rel_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() == dst.resolve():
            return str(dst)
        with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False, suffix=".tmp") as tmp:
            tmp_path = Path(tmp.name)
        try:
            shutil.copy2(src, tmp_path)
            os.replace(tmp_path, dst)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return str(dst)

    def list(self, prefix: str = "") -> list[str]:
        norm_pref = _norm_rel(prefix) if prefix else ""
        if norm_pref and str(prefix).rstrip().endswith(("/", "\\")):
            norm_pref = norm_pref + "/"
        out: list[str] = []
        for p in sorted(self.root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(self.root).as_posix()
            if rel.startswith(".checkpoints/"):
                continue
            if not norm_pref or rel.startswith(norm_pref):
                out.append(rel)
        return out


def ensure_hf_repo(
    api: Any,
    repo_id: str,
    *,
    repo_type: str = "dataset",
    private: bool = True,
    space_sdk: str = "static",
) -> None:
    """Create a Hugging Face repo if it does not exist, handling ``repo_type='space'`` safely.

    Real ``HfApi.create_repo`` raises ``ValueError`` whenever ``repo_type='space'`` and
    ``space_sdk`` is omitted, even with ``exist_ok=True`` on an already-existing Space.
    """
    if repo_type == "space" and hasattr(api, "repo_exists"):
        try:
            if api.repo_exists(repo_id=repo_id, repo_type="space"):
                return
        except TypeError:
            if api.repo_exists(repo_id, repo_type="space"):
                return
        except Exception:
            pass
    kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "repo_type": repo_type,
        "private": private,
        "exist_ok": True,
    }
    if repo_type == "space":
        kwargs["space_sdk"] = space_sdk
    try:
        api.create_repo(**kwargs)
    except TypeError:
        kwargs.pop("space_sdk", None)
        try:
            api.create_repo(**kwargs)
        except TypeError:
            kwargs.pop("exist_ok", None)
            api.create_repo(**kwargs)


class HFStagingStore:
    """Hugging Face Hub dataset-backed ``ArtifactStore`` with local cache mirroring.

    Persists stage outputs (``R_...``, ``D_...``, ``B_...``, ``D_...-to-R_...``, ``M_...-to-R_...``)
    across ephemeral HF Jobs containers and enables hybrid Local + HF fan-out workflows.
    """

    def __init__(
        self,
        repo_id: str,
        *,
        cache_dir: str | Path,
        repo_type: str = "dataset",
        private: bool = True,
        token: str | None = None,
        api: Any = None,
    ) -> None:
        self.repo_id = repo_id
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_resolved = self.cache_dir.resolve()
        self.repo_type = repo_type
        self.private = bool(private)
        self.token = token
        if api is None:
            from huggingface_hub import HfApi

            self._api = HfApi(token=token)
        else:
            self._api = api
        self._repo_ensured = False
        self._remote_files_cache: set[str] | None = None

    def _local_path(self, rel_path: str) -> Path:
        p = self.cache_dir / _norm_rel(rel_path)
        if not p.resolve().is_relative_to(self._cache_resolved):
            raise ValueError(f"Invalid relative store path (escapes cache_dir): {rel_path!r}")
        return p

    def _remote_files(self, *, refresh: bool = False) -> set[str]:
        if self._remote_files_cache is None or refresh:
            try:
                files = self._api.list_repo_files(self.repo_id, repo_type=self.repo_type)
                self._remote_files_cache = set(files)
            except Exception as exc:
                # Only treat missing repo (404 / RepositoryNotFoundError) as empty; surface 401/403/429/network errors
                cls_name = type(exc).__name__
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if cls_name == "RepositoryNotFoundError" or status == 404:
                    self._remote_files_cache = set()
                else:
                    raise
        return self._remote_files_cache

    def exists(self, rel_path: str) -> bool:
        clean = _norm_rel(rel_path)
        return clean in self._remote_files(refresh=True)

    def get(self, rel_path: str, *, refresh: bool = True) -> Path:
        clean = _norm_rel(rel_path)
        local = self._local_path(clean)
        if local.is_file() and not refresh:
            return local
        local.parent.mkdir(parents=True, exist_ok=True)
        # Delegate to hf_hub_download so ETag / remote updates always refresh stale local copies
        if hasattr(self._api, "hf_hub_download"):
            downloaded = self._api.hf_hub_download(
                repo_id=self.repo_id,
                filename=clean,
                repo_type=self.repo_type,
                local_dir=str(self.cache_dir),
            )
            return Path(downloaded)
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=self.repo_id,
            filename=clean,
            repo_type=self.repo_type,
            local_dir=str(self.cache_dir),
            token=self.token,
        )
        return Path(downloaded)

    def put(self, local_path: str | Path, rel_path: str, *, message: str | None = None) -> str:
        clean = _norm_rel(rel_path)
        src = Path(local_path)
        if not self._repo_ensured:
            ensure_hf_repo(
                self._api,
                self.repo_id,
                repo_type=self.repo_type,
                private=self.private,
            )
            self._repo_ensured = True
        # Upload BEFORE committing to local cache so a failed upload never leaves a phantom cached file
        url = self._api.upload_file(
            path_or_fileobj=str(src),
            path_in_repo=clean,
            repo_id=self.repo_id,
            repo_type=self.repo_type,
            commit_message=message or f"Stage artifact {clean}",
        )
        local = self._local_path(clean)
        local.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != local.resolve():
            with tempfile.NamedTemporaryFile(dir=local.parent, delete=False, suffix=".tmp") as tmp:
                tmp_path = Path(tmp.name)
            try:
                shutil.copy2(src, tmp_path)
                os.replace(tmp_path, local)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
        if self._remote_files_cache is not None:
            self._remote_files_cache.add(clean)
        return str(url)

    def list(self, prefix: str = "") -> list[str]:
        norm_pref = _norm_rel(prefix) if prefix else ""
        if norm_pref and str(prefix).rstrip().endswith(("/", "\\")):
            norm_pref = norm_pref + "/"
        remote = self._remote_files(refresh=True)
        merged = sorted(
            f
            for f in remote
            if not f.startswith((".checkpoints/", ".cache/", ".huggingface/"))
        )
        if not norm_pref:
            return merged
        return [f for f in merged if f.startswith(norm_pref)]


def evict_hf_model_cache(
    model_id: str,
    *,
    hub_cache_dir: str | Path | None = None,
) -> bool:
    """Delete a finished HF Hub model's cache folder inside an ephemeral remote HF session.

    Safety guarantees:
      - Refuses local filesystem paths so user-managed local model directories are NEVER touched.
      - Intended ONLY for remote HF Jobs containers (``RuntimeProfile.mode == "hf"`` and
        ``evict_cache_after_donor=True``); local workstation HF caches must never be evicted.
    """
    raw = str(model_id or "").strip()
    if not raw:
        return False
    if (
        raw.startswith(("/", ".", "~"))
        or _WINDOWS_DRIVE_RE.match(raw)
        or "\\" in raw
        or raw.count("/") != 1
        or Path(raw).exists()
    ):
        return False

    if hub_cache_dir is not None:
        cache_root = Path(hub_cache_dir)
    else:
        env_dir = os.environ.get("HF_HUB_CACHE")
        if env_dir:
            cache_root = Path(env_dir)
        else:
            try:
                from huggingface_hub.constants import HF_HUB_CACHE

                cache_root = Path(HF_HUB_CACHE)
            except Exception:
                cache_root = Path.home() / ".cache" / "huggingface" / "hub"

    if not cache_root.is_dir():
        return False

    org, repo = raw.split("/", 1)
    folder_name = f"models--{org}--{repo}"
    target = cache_root / folder_name
    try:
        resolved_root = cache_root.resolve()
        resolved_target = target.resolve()
    except OSError:
        return False
    if not resolved_target.is_relative_to(resolved_root) or resolved_target == resolved_root:
        return False
    if not target.exists():
        return False
    shutil.rmtree(target, ignore_errors=True)
    return not target.exists()


def build_artifact_store(
    *,
    work_dir: str | Path,
    staging_repo: str | None = None,
    staging_repo_type: Literal["dataset", "space"] = "dataset",
    private: bool = True,
    token: str | None = None,
    api: Any = None,
) -> ArtifactStore:
    """Create a ``LocalStore`` when ``staging_repo`` is omitted, or an ``HFStagingStore`` when set."""
    if staging_repo:
        # Preserve org + repo in local cache path so alice/staging and bob/staging never collide
        repo_cache_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", str(staging_repo).strip()).strip("-") or "staging"
        scoped_cache = Path(work_dir) / "hf_staging_cache" / f"{staging_repo_type}_{repo_cache_slug}"
        return HFStagingStore(
            staging_repo,
            cache_dir=scoped_cache,
            repo_type=staging_repo_type,
            private=private,
            token=token,
            api=api,
        )
    return LocalStore(work_dir)
