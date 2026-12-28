"""Sequential, resumable offline distillation pipeline (any donor size -> any recipient size).

Builds a compact ``int8`` ``SubjectDeltaBank`` from one or multiple donor models
without ever loading two models on GPU simultaneously:

  1. Load recipient model, extract relation-free subject states for calibration
     and target catalog subjects at ``recipient_layer`` (early-exit skips upper
     layers), then unload recipient.
  2. For each donor model (any size: 0.5B to 100B+, via ``device_map="auto"`` or
     4-bit/8-bit), extract states at candidate proportional-depth layer(s) with
     early-exit truncation, then unload donor.
  3. Fit a subject-space alignment map (``ProcrustesMap`` with
     ``scale_mode="projected_frobenius"`` or ``PCACompressedMap`` when rank-capped),
     verify held-out top-1 subject retrieval on a disjoint calibration slice,
     and build the recipient-space delta bank.
  4. When multiple donors are supplied, merge all single-donor banks into one
     ``int8`` bank via ``SubjectDeltaBank.merge()`` (zero extra serving bytes).
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
import torch
from numpy.typing import NDArray

from platos_key.bridge import Bridge
from platos_key.datasets import DEFAULT_COMPLETION_PREFIX
from platos_key.utils import (
    audit_coordinate_outliers,
    clamp_coordinate_outliers,
    filter_norm_outliers,
)
from platos_key.maps import (
    KeyMap,
    PCACompressedMap,
    ProcrustesMap,
    ScaleMode,
    SufficientStats,
    fit_bures_wasserstein_map,
    fit_deviation_norm_ridge,
    fit_read_aware_procrustes,
    fit_ridge_map,
    fit_soft_whitened_procrustes,
)
from platos_key.model import HFModelAdapter
from platos_key.subject_bank import (
    MergeMode,
    StorageFormat,
    SubjectDeltaBank,
    extract_subject_states,
    normalize_subject,
)


def proportional_layer(target_layer: int, target_num_layers: int, source_num_layers: int) -> int:
    """Map a 1-indexed layer in one model to the nearest proportional depth in another."""
    frac = float(target_layer) / max(1, int(target_num_layers))
    return max(1, min(int(source_num_layers), int(round(frac * int(source_num_layers)))))


def default_recipient_layer(num_layers: int, depth_frac: float = 0.285) -> int:
    """Default ~28.5% recipient layer (gives L8/28 on Qwen2.5-7B, L10/36 on Qwen2.5-3B)."""
    return max(1, min(int(num_layers), int(round(depth_frac * int(num_layers)))))


@dataclass
class SubjectCatalog:
    """Normalized entity catalog with optional ``alias -> canonical_subject`` mappings."""

    subjects: list[str]
    aliases: dict[str, str] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.subjects)

    def merged_with(self, extra_aliases: Mapping[str, str] | None = None) -> SubjectCatalog:
        """Return a copy with ``extra_aliases`` merged (filtered to subjects in this catalog)."""
        subj_set = set(self.subjects)
        merged = {k: v for k, v in self.aliases.items() if v in subj_set and k != v}
        if extra_aliases:
            for k, v in extra_aliases.items():
                ak = normalize_subject(str(k))
                tv = normalize_subject(str(v))
                if ak and tv in subj_set and ak != tv:
                    merged[ak] = tv
        return SubjectCatalog(subjects=list(self.subjects), aliases=merged)


def _split_alias_field(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        out: list[str] = []
        for item in raw:
            s = normalize_subject(str(item))
            if s:
                out.append(s)
        return out
    text = str(raw).strip()
    if not text:
        return []
    sep = "|" if "|" in text else (";" if ";" in text else None)
    parts = text.split(sep) if sep is not None else [text]
    return [normalize_subject(p) for p in parts if normalize_subject(p)]


def parse_donor_spec(spec: str) -> tuple[str, int | None]:
    """Parse ``'model_id'`` or ``'model_id@layer'`` into ``(model_id, layer_or_None)``."""
    s = spec.strip()
    if "@" in s:
        head, tail = s.rsplit("@", 1)
        if tail.isdigit() and head.strip():
            return head.strip(), int(tail)
    return s, None


def load_subject_catalog(path: str | Path) -> SubjectCatalog:
    """Load unique normalized subjects and optional aliases from ``.txt``, ``.tsv``, ``.csv``, ``.jsonl``, or ``.json``.

    Supported alias conventions:
      - ``.txt`` / ``.tsv``: ``Canonical Name`` or ``Canonical Name | Alias 1 | Alias 2`` (or tab-separated).
      - ``.csv``: header with ``subject``/``name``/``label``/``entity`` and optional ``aliases``/``alias``
        column (``|`` or ``;`` delimited), or headerless ``canonical,alias1,alias2``.
      - ``.jsonl``: string lines or JSON objects ``{"subject": "...", "aliases": [...]}``.
      - ``.json``: list of strings/objects (including CounterFact ``requested_rewrite``),
        ``{"subjects": [...], "aliases": {"alias": "canonical"}}``, or ``{"Canonical": ["Alias1", ...]}``.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    raw_subjects: list[str] = []
    raw_aliases: list[tuple[str, str]] = []

    def _add_entry(subject_val: Any, alias_val: Any = None) -> None:
        ns = normalize_subject(str(subject_val)) if subject_val is not None else ""
        if not ns:
            return
        raw_subjects.append(ns)
        for al in _split_alias_field(alias_val):
            if al and al != ns:
                raw_aliases.append((al, ns))

    if suffix == ".jsonl":
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if isinstance(row, str):
                _add_entry(row)
            elif isinstance(row, dict):
                val = row.get("subject") or row.get("sub_label") or row.get("label") or row.get("name") or row.get("entity")
                als = row.get("aliases") if "aliases" in row else row.get("alias")
                _add_entry(val, als)
    elif suffix == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            for item in obj:
                if isinstance(item, str):
                    _add_entry(item)
                elif isinstance(item, dict):
                    if "requested_rewrite" in item and isinstance(item["requested_rewrite"], dict):
                        val = item["requested_rewrite"].get("subject")
                        als = item.get("aliases")
                    else:
                        val = (
                            item.get("subject")
                            or item.get("sub_label")
                            or item.get("label")
                            or item.get("name")
                            or item.get("entity")
                        )
                        als = item.get("aliases") if "aliases" in item else item.get("alias")
                    _add_entry(val, als)
        elif isinstance(obj, dict):
            if "subjects" in obj and isinstance(obj["subjects"], list):
                for item in obj["subjects"]:
                    if isinstance(item, str):
                        _add_entry(item)
                    elif isinstance(item, dict):
                        val = item.get("subject") or item.get("label") or item.get("name") or item.get("entity")
                        als = item.get("aliases") if "aliases" in item else item.get("alias")
                        _add_entry(val, als)
                if isinstance(obj.get("aliases"), Mapping):
                    for ak, tv in obj["aliases"].items():
                        nak = normalize_subject(str(ak))
                        ntv = normalize_subject(str(tv))
                        if nak and ntv and nak != ntv:
                            raw_aliases.append((nak, ntv))
            else:
                # Mapping format: {"Canonical": ["Alias1", "Alias2"]}
                for canon, als in obj.items():
                    _add_entry(canon, als)
    elif suffix in (".csv", ".tsv"):
        lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        if lines:
            rows = (
                [[c.strip() for c in ln.split("\t")] for ln in lines]
                if suffix == ".tsv"
                else list(csv.reader(lines))
            )
            header_lc = [c.strip().lower() for c in rows[0]]
            subj_keys = ("subject", "name", "label", "entity", "sub_label")
            alias_keys = ("aliases", "alias")
            has_header = any(c in subj_keys for c in header_lc)
            if has_header:
                s_col = next(i for i, c in enumerate(header_lc) if c in subj_keys)
                a_col = next((i for i, c in enumerate(header_lc) if c in alias_keys), None)
                for row in rows[1:]:
                    if s_col >= len(row):
                        continue
                    als = row[a_col] if (a_col is not None and a_col < len(row)) else None
                    _add_entry(row[s_col], als)
            else:
                for row in rows:
                    if not row:
                        continue
                    if suffix == ".tsv" and len(row) == 1 and "|" in row[0]:
                        parts = [x.strip() for x in row[0].split("|") if x.strip()]
                        if parts:
                            _add_entry(parts[0], parts[1:])
                        continue
                    extras: list[str] = []
                    for cell in row[1:]:
                        extras.extend(_split_alias_field(cell))
                    _add_entry(row[0], extras)
    else:
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if "\t" in s:
                parts = [x.strip() for x in s.split("\t") if x.strip()]
                _add_entry(parts[0], parts[1:])
            elif "|" in s:
                parts = [x.strip() for x in s.split("|") if x.strip()]
                _add_entry(parts[0], parts[1:])
            else:
                _add_entry(s)

    seen: set[str] = set()
    subjects: list[str] = []
    for s in raw_subjects:
        if s not in seen:
            seen.add(s)
            subjects.append(s)

    aliases: dict[str, str] = {}
    for al, target in raw_aliases:
        if target in seen and al != target and al not in aliases:
            aliases[al] = target
    return SubjectCatalog(subjects=subjects, aliases=aliases)


def load_aliases_file(path: str | Path) -> dict[str, str]:
    """Load standalone ``alias -> canonical_subject`` mappings from ``.json``, ``.csv``, ``.tsv``, or ``.txt``."""
    p = Path(path)
    suffix = p.suffix.lower()
    out: dict[str, str] = {}
    if suffix == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                if isinstance(v, (list, tuple)):
                    canon = normalize_subject(str(k))
                    for al in _split_alias_field(v):
                        if al and canon and al != canon:
                            out[al] = canon
                else:
                    al = normalize_subject(str(k))
                    canon = normalize_subject(str(v))
                    if al and canon and al != canon:
                        out[al] = canon
        return out
    cat = load_subject_catalog(p)
    return dict(cat.aliases)


def load_subject_list(path: str | Path) -> list[str]:
    """Load unique normalized subject strings from a .txt, .tsv, .csv, .jsonl, or .json file."""
    return load_subject_catalog(path).subjects


def load_jepa_calibration_specs(path: str | Path) -> list[dict[str, str]]:
    """Load offline JEPA / Teacher-KL calibration prompt pairs from ``.jsonl`` or ``.json``.

    Each record must provide ``subject`` plus either:
      - ``student_prompt`` and ``teacher_prompt`` directly, or
      - ``question`` (bare prompt) and ``fact`` / ``note`` (reference note prepended as
        ``Reference note: {fact}\\n{question}``).
    """
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        raw_rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        obj = json.loads(p.read_text(encoding="utf-8"))
        raw_rows = obj if isinstance(obj, list) else obj.get("pairs", obj.get("items", []))
    out: list[dict[str, str]] = []
    for row in raw_rows:
        if not isinstance(row, Mapping):
            continue
        subj = normalize_subject(str(row.get("subject") or row.get("sub_label") or ""))
        if not subj:
            continue
        s_prompt = row.get("student_prompt") or row.get("question")
        t_prompt = row.get("teacher_prompt")
        if t_prompt is None and s_prompt is not None:
            note = row.get("fact") or row.get("note") or row.get("context")
            if note:
                t_prompt = f"Reference note: {str(note).strip()}\n{str(s_prompt).strip()}"
        if not s_prompt or not t_prompt:
            continue
        out.append(
            {
                "subject": subj,
                "student_prompt": str(s_prompt),
                "teacher_prompt": str(t_prompt),
            }
        )
    if not out:
        raise ValueError(f"No valid JEPA calibration prompt pairs found in {p}")
    return out


def retrieval_top1(
    mapped: NDArray[np.float64],
    target: NDArray[np.float64],
    *,
    max_queries: int = 500,
) -> tuple[float, float]:
    """Return ``(top1_retrieval, mean_cosine)`` between mapped donor states and target states."""
    n = min(int(mapped.shape[0]), int(target.shape[0]), int(max_queries))
    if n < 2:
        return 0.0, 0.0
    m = mapped[:n] - mapped[:n].mean(axis=0, keepdims=True)
    t = target[:n] - target[:n].mean(axis=0, keepdims=True)
    m_unit = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
    t_unit = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    sims = m_unit @ t_unit.T
    top1 = float(np.mean(np.argmax(sims, axis=1) == np.arange(n)))
    mean_cos = float(np.mean(np.diag(sims)))
    return top1, mean_cos


def fit_subject_space_map(
    donor_states: NDArray[np.float32],
    recip_states: NDArray[np.float32],
    *,
    scale_mode: ScaleMode = "projected_frobenius",
    channel_standardize: bool | Literal["auto"] = "auto",
    donor_channel_standardize: bool | Literal["auto"] = "auto",
    max_norm_ratio: float = 5.0,
    pca_rank_cap: int | None = None,
    val_frac: float = 0.15,
    seed: int = 0,
    device: Any = None,
    clamp_outlier_dims: bool = False,
    max_var_share: float = 0.25,
    outlier_percentile: float = 99.5,
    metadata: dict[str, Any] | None = None,
) -> tuple[KeyMap, dict[str, Any]]:
    """Filter norm outliers, audit/optionally clamp coordinate spikes, split fit/val, fit map, and score retrieval."""
    d_arr = np.asarray(donor_states, dtype=np.float64)
    r_arr = np.asarray(recip_states, dtype=np.float64)
    if d_arr.ndim != 2 or r_arr.ndim != 2 or d_arr.shape[0] != r_arr.shape[0]:
        raise ValueError(f"State shape mismatch: donor={d_arr.shape}, recip={r_arr.shape}")

    donor_audit = audit_coordinate_outliers(d_arr, max_var_share=max_var_share)
    recip_audit = audit_coordinate_outliers(r_arr, max_var_share=max_var_share)
    donor_clamped_dims: list[int] = []
    recip_clamped_dims: list[int] = []
    if clamp_outlier_dims:
        if donor_audit.needs_clamping:
            d_arr, d_clamp_info = clamp_coordinate_outliers(
                d_arr, percentile=outlier_percentile, dims=donor_audit.outlier_dims
            )
            donor_clamped_dims = list(d_clamp_info["clamped_dims"])
        if recip_audit.needs_clamping:
            r_arr, r_clamp_info = clamp_coordinate_outliers(
                r_arr, percentile=outlier_percentile, dims=recip_audit.outlier_dims
            )
            recip_clamped_dims = list(r_clamp_info["clamped_dims"])

    clean = filter_norm_outliers({0: d_arr}, max_norm_ratio=max_norm_ratio) & filter_norm_outliers(
        {0: r_arr}, max_norm_ratio=max_norm_ratio
    )
    idx_clean = np.flatnonzero(clean)
    if len(idx_clean) < 4:
        raise ValueError(f"Too few clean calibration subjects ({len(idx_clean)}) after outlier filtering.")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(idx_clean)
    n_val = max(2, min(500, int(round(val_frac * len(perm)))))
    if len(perm) - n_val < 2:
        n_val = max(1, len(perm) // 4)
    val_idx = perm[:n_val]
    fit_idx = perm[n_val:]

    d_a, d_b = int(d_arr.shape[1]), int(r_arr.shape[1])
    use_pca = pca_rank_cap is not None and int(pca_rank_cap) < min(d_a, d_b)
    if use_pca:
        assert pca_rank_cap is not None
        rank = max(2, min(int(pca_rank_cap), len(fit_idx) - 1, d_a, d_b))
        mp: KeyMap = PCACompressedMap.fit(
            d_arr[fit_idx],
            r_arr[fit_idx],
            rank=rank,
            scale_mode=scale_mode,
            metadata=metadata,
        )
        map_kind = f"PCACompressedMap(rank={rank})"
    else:
        mp = ProcrustesMap.fit(
            d_arr[fit_idx],
            r_arr[fit_idx],
            scale_mode=scale_mode,
            channel_standardize=channel_standardize,
            donor_channel_standardize=donor_channel_standardize,
            device=device,
            metadata=metadata,
        )
        cstd_tags = []
        if mp.donor_channel_scale is not None:
            cstd_tags.append("donor_cstd")
        if mp.channel_scale is not None:
            cstd_tags.append("recip_cstd")
        cstd_tag = ("+" + "+".join(cstd_tags)) if cstd_tags else ""
        map_kind = f"ProcrustesMap({scale_mode}{cstd_tag})"

    mapped_val = np.asarray(mp.transform(d_arr[val_idx]), dtype=np.float64)
    top1, mean_cos = retrieval_top1(mapped_val, r_arr[val_idx], max_queries=min(500, len(val_idx)))
    metrics = {
        "map_kind": map_kind,
        "d_in": d_a,
        "d_out": d_b,
        "total_cal": int(d_arr.shape[0]),
        "clean_cal": int(len(idx_clean)),
        "fit_n": int(len(fit_idx)),
        "val_n": int(len(val_idx)),
        "val_retrieval_top1": round(top1, 4),
        "val_mean_cosine": round(mean_cos, 4),
        "donor_outlier_dims": list(donor_audit.outlier_dims),
        "recip_outlier_dims": list(recip_audit.outlier_dims),
        "donor_clamped_dims": donor_clamped_dims,
        "recip_clamped_dims": recip_clamped_dims,
    }
    if isinstance(mp, ProcrustesMap):
        metrics["scale"] = round(float(mp.scale), 6)
        metrics["channel_standardized"] = bool(mp.channel_scale is not None)
        metrics["donor_channel_standardized"] = bool(mp.donor_channel_scale is not None)
    return mp, metrics


def fit_full_rank_anchors(
    donor_states: NDArray[np.floating],
    recip_states: NDArray[np.floating],
    *,
    map_kind: Literal[
        "procrustes",
        "soft_whitened",
        "read_aware",
        "ridge",
        "ridge_rescaled",
        "deviation_norm_ridge",
        "bures_wasserstein",
    ] = "procrustes",
    min_rank_ratio: float = 1.0,
    max_norm_ratio: float = 5.0,
    use_streaming: bool = False,
    chunk_size: int = 2048,
    scale_mode: ScaleMode = "frobenius",
    alpha: float = 0.5,
    gamma: float = 0.02,
    ridge_alpha: float = 1.0,
    tau: float = 1e-3,
    gain_a: NDArray[np.floating] | None = None,
    gain_b: NDArray[np.floating] | None = None,
    metadata: dict[str, Any] | None = None,
) -> tuple[KeyMap, dict[str, Any]]:
    """Fit an alignment map on large generic/unlabeled anchor pools with rank-adequacy diagnostics.

    Avoids low-rank norm shrinkage caused by fitting ``d``-dimensional rotations on
    small jointly-recalled fact subsets (``N << d``). Reports ``rank_ratio = n_clean / min(d_a, d_b)``
    and ``is_full_rank = rank_ratio >= min_rank_ratio``.
    """
    d_arr = np.asarray(donor_states, dtype=np.float64)
    r_arr = np.asarray(recip_states, dtype=np.float64)
    if d_arr.ndim != 2 or r_arr.ndim != 2 or d_arr.shape[0] != r_arr.shape[0]:
        raise ValueError(f"Anchor state shape mismatch: donor={d_arr.shape}, recip={r_arr.shape}")

    clean = filter_norm_outliers({0: d_arr}, max_norm_ratio=max_norm_ratio) & filter_norm_outliers(
        {0: r_arr}, max_norm_ratio=max_norm_ratio
    )
    idx = np.flatnonzero(clean)
    if len(idx) < 2:
        raise ValueError(f"Too few clean anchors ({len(idx)}) after outlier filtering.")

    d_clean = d_arr[idx]
    r_clean = r_arr[idx]
    n_clean = int(len(idx))
    d_a, d_b = int(d_clean.shape[1]), int(r_clean.shape[1])
    rank_ratio = float(n_clean) / float(min(d_a, d_b))
    is_full_rank = bool(rank_ratio >= float(min_rank_ratio))

    mp: KeyMap
    if use_streaming and map_kind in ("procrustes", "ridge", "ridge_rescaled"):
        stats = SufficientStats(d_a, d_b, metadata=metadata)
        for s0 in range(0, n_clean, max(1, int(chunk_size))):
            stats.update(d_clean[s0 : s0 + chunk_size], r_clean[s0 : s0 + chunk_size])
        if map_kind == "procrustes":
            mp = stats.fit_procrustes(scale_mode=scale_mode, metadata=metadata)
        else:
            mp = stats.fit_ridge(
                alpha=ridge_alpha, rescale=(map_kind == "ridge_rescaled"), metadata=metadata
            )
    elif map_kind == "procrustes":
        mp = ProcrustesMap.fit(d_clean, r_clean, scale_mode=scale_mode, metadata=metadata)
    elif map_kind == "soft_whitened":
        mp = fit_soft_whitened_procrustes(d_clean, r_clean, alpha=alpha, gamma=gamma, metadata=metadata)
    elif map_kind == "read_aware":
        mp = fit_read_aware_procrustes(
            d_clean, r_clean, gain_a=gain_a, gain_b=gain_b, scale_mode=scale_mode, metadata=metadata
        )
    elif map_kind in ("ridge", "ridge_rescaled"):
        mp = fit_ridge_map(d_clean, r_clean, alpha=ridge_alpha, rescale=(map_kind == "ridge_rescaled"))
    elif map_kind == "deviation_norm_ridge":
        mp = fit_deviation_norm_ridge(d_clean, r_clean, alpha=ridge_alpha, metadata=metadata)
    elif map_kind == "bures_wasserstein":
        mp = fit_bures_wasserstein_map(d_clean, r_clean, tau=tau, metadata=metadata)
    else:
        raise ValueError(f"Unknown map_kind: {map_kind!r}")

    info: dict[str, Any] = {
        "map_kind": map_kind,
        "total_anchors": int(d_arr.shape[0]),
        "clean_anchors": n_clean,
        "d_in": d_a,
        "d_out": d_b,
        "rank_ratio": round(rank_ratio, 4),
        "is_full_rank": is_full_rank,
        "used_streaming": bool(use_streaming and map_kind in ("procrustes", "ridge", "ridge_rescaled")),
    }
    return mp, info


@dataclass
class DistillConfig:
    """Configuration for sequential offline SubjectDeltaBank distillation."""

    donor_models: list[str]
    recipient_model: str
    storage: StorageFormat = "int8"
    alpha: float = 0.75
    confidence_threshold: float | None = 0.50
    scale_mode: ScaleMode = "projected_frobenius"
    channel_standardize: bool | Literal["auto"] = "auto"
    donor_channel_standardize: bool | Literal["auto"] = "auto"
    merge_mode: MergeMode = "norm_matched"
    merge_weights: list[float] | None = None
    min_agreement: float | None = None
    recipient_layer: int | None = None
    donor_layers: dict[str, int] | None = None
    donor_candidate_offsets: tuple[int, ...] = (-1, 0, 1)
    donor_device_map: str | dict[str, Any] | None = "auto"
    donor_max_memory: dict[Any, Any] | None = None
    donor_load_in_4bit: bool = False
    donor_load_in_8bit: bool = False
    recipient_device: str | None = None
    recipient_chat_mode: bool = False
    recipient_system_prompt: str | None = None
    donor_prompt_prefix: str = DEFAULT_COMPLETION_PREFIX
    recipient_prompt_prefix: str | None = None
    subject_template: str = "{s}"
    pca_rank_cap: int | None = None
    max_norm_ratio: float = 5.0
    batch_size: int = 32
    seed: int = 0
    local_files_only: bool = False
    aliases: dict[str, str] | None = None
    clip_quantile: float | None = None
    prebuilt_maps: dict[str, KeyMap | Bridge | str | Path] | None = None
    jepa_refine: bool = False
    jepa_calibration_specs: Sequence[Mapping[str, str]] | None = None
    jepa_bridge_kind: Literal["global", "tokendyn"] = "global"
    jepa_objective: Literal["jepa", "teacher_kl", "contrastive_jepa"] = "jepa"
    jepa_epochs: int = 4
    jepa_lr: float = 3e-4
    jepa_batch_size: int = 8
    jepa_grad_accum: int = 4
    jepa_tokendyn_rank: int = 64
    jepa_tokendyn_basis: int = 16
    jepa_use_checkpoint: bool = True
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def _resolve_prebuilt_map(item: KeyMap | Bridge | str | Path) -> tuple[KeyMap, int | None, int | None]:
    """Load a pre-calibrated map or Bridge and return ``(key_map, layer_a, layer_b)``."""
    if isinstance(item, Bridge):
        return item.key_map, int(item.layer_a), int(item.layer_b)
    if isinstance(item, (str, Path)):
        p = Path(item)
        with np.load(p, allow_pickle=False) as z:
            files = set(z.files)
            map_type = str(z["map_type"]) if "map_type" in files else ""
        if "bridge_kind" in files or "bridge_meta" in files:
            br = Bridge.load(p)
            return br.key_map, int(br.layer_a), int(br.layer_b)
        is_pca = (
            map_type == "pca_compressed"
            or ("basis_a" in files and "basis_b" in files)
            or "pca_a_components" in files
        )
        mp: KeyMap = PCACompressedMap.load(p) if is_pca else ProcrustesMap.load(p)
        meta = getattr(mp, "metadata", {}) or {}
        la = int(meta["layer_a"]) if meta.get("layer_a") is not None else None
        lb = int(meta["layer_b"]) if meta.get("layer_b") is not None else None
        return mp, la, lb
    meta = getattr(item, "metadata", {}) or {}
    la = int(meta["layer_a"]) if meta.get("layer_a") is not None else None
    lb = int(meta["layer_b"]) if meta.get("layer_b") is not None else None
    return item, la, lb


def _safe_slug(model_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in model_id)


def _cache_fingerprint(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def distill_subject_bank(
    calibration_subjects: Sequence[str] | SubjectCatalog | None,
    target_subjects: Sequence[str] | SubjectCatalog,
    config: DistillConfig,
    *,
    work_dir: str | Path | None = None,
    adapter_factory: Callable[..., HFModelAdapter] | None = None,
    show_progress: bool = True,
) -> tuple[SubjectDeltaBank, dict[str, Any]]:
    """Distill one or more donor models of any size into a single compact ``SubjectDeltaBank``.

    Never loads two models simultaneously. If ``work_dir`` is supplied, extracted
    states are cached per model so interrupted runs resume without recomputation.
    When ``config.prebuilt_maps`` supplies a pre-calibrated ``ProcrustesMap`` or
    ``Bridge`` for every donor, ``calibration_subjects`` may be omitted or empty,
    allowing turnkey distillation of small custom domain catalogs.
    """
    if not config.donor_models:
        raise ValueError("config.donor_models must contain at least one donor model.")
    if config.clip_quantile is not None and not (0.0 < float(config.clip_quantile) <= 1.0):
        raise ValueError(f"config.clip_quantile must lie in (0, 1], got {config.clip_quantile}")

    # Resolve prebuilt maps (if any) and infer recipient_layer / donor_layers when omitted
    resolved_prebuilt: dict[str, tuple[KeyMap, int | None, int | None]] = {}
    if config.prebuilt_maps:
        for d_id, raw_mp in config.prebuilt_maps.items():
            resolved_prebuilt[d_id] = _resolve_prebuilt_map(raw_mp)

    all_prebuilt = all(d_id in resolved_prebuilt for d_id in config.donor_models)
    cal_raw = (
        calibration_subjects.subjects
        if isinstance(calibration_subjects, SubjectCatalog)
        else (list(calibration_subjects) if calibration_subjects is not None else [])
    )
    tgt_aliases_from_catalog = target_subjects.aliases if isinstance(target_subjects, SubjectCatalog) else {}
    tgt_raw = target_subjects.subjects if isinstance(target_subjects, SubjectCatalog) else list(target_subjects)

    cal_subjs = list(dict.fromkeys(normalize_subject(s) for s in cal_raw if normalize_subject(s)))
    tgt_subjs = list(dict.fromkeys(normalize_subject(s) for s in tgt_raw if normalize_subject(s)))
    if not all_prebuilt and len(cal_subjs) < 4:
        raise ValueError(
            f"Need at least 4 unique calibration subjects when fitting maps from scratch, got {len(cal_subjs)}."
        )
    if not tgt_subjs:
        raise ValueError("target_subjects must be non-empty.")

    inferred_recip_layer = config.recipient_layer
    if inferred_recip_layer is None and resolved_prebuilt:
        lbs = {lb for _, _, lb in resolved_prebuilt.values() if lb is not None}
        if len(lbs) == 1:
            inferred_recip_layer = next(iter(lbs))
        elif len(lbs) > 1:
            raise ValueError(f"Prebuilt maps disagree on recipient layer_b: {sorted(lbs)}")
    jepa_subjs = []
    all_subjs = list(dict.fromkeys(cal_subjs + tgt_subjs + jepa_subjs))
    idx_of = {s: i for i, s in enumerate(all_subjs)}
    cal_rows = np.array([idx_of[s] for s in cal_subjs], dtype=np.intp)
    tgt_rows = np.array([idx_of[s] for s in tgt_subjs], dtype=np.intp)

    work = Path(work_dir) if work_dir is not None else None
    if work is not None:
        work.mkdir(parents=True, exist_ok=True)

    factory = adapter_factory or HFModelAdapter
    t0 = time.time()

    # Stage 1: Recipient extraction (loaded alone, then unloaded)
    recip_prefix = (
        config.recipient_prompt_prefix
        if config.recipient_prompt_prefix is not None
        else ("" if config.recipient_chat_mode else DEFAULT_COMPLETION_PREFIX)
    )
    recip_fp = _cache_fingerprint(
        {
            "model": config.recipient_model,
            "layer": inferred_recip_layer,
            "chat_mode": config.recipient_chat_mode,
            "system_prompt": config.recipient_system_prompt,
            "prompt_prefix": recip_prefix,
            "template": config.subject_template,
            "subjects": all_subjs,
        }
    )
    recip_cache = work / f"recip_{_safe_slug(config.recipient_model)}_{recip_fp}.npz" if work is not None else None
    if recip_cache is not None and recip_cache.exists():
        with np.load(recip_cache, allow_pickle=False) as z:
            recip_num_layers = int(z["num_layers"])
            recip_layer = int(z["layer"])
            recip_all = np.asarray(z["states"], dtype=np.float32)
    else:
        recip_kwargs: dict[str, Any] = {
            "device": config.recipient_device,
            "local_files_only": config.local_files_only,
            "chat_mode": config.recipient_chat_mode,
            "system_prompt": config.recipient_system_prompt,
            "prompt_prefix": recip_prefix,
        }
        if adapter_factory is None and inferred_recip_layer is not None:
            recip_kwargs["max_loaded_layers"] = int(inferred_recip_layer)
        recip = factory(config.recipient_model, **recip_kwargs)
        try:
            recip_num_layers = int(getattr(recip, "orig_num_layers", recip.num_layers))
            recip_layer = (
                int(inferred_recip_layer)
                if inferred_recip_layer is not None
                else default_recipient_layer(recip_num_layers)
            )
            recip_all = extract_subject_states(
                recip,
                all_subjs,
                layers=[recip_layer],
                template=config.subject_template,
                batch_size=config.batch_size,
                show_progress=show_progress,
            )[recip_layer]
        finally:
            recip.unload()
            _free_gpu()
        if recip_cache is not None:
            np.savez(
                recip_cache,
                num_layers=np.array(recip_num_layers, dtype=np.int64),
                layer=np.array(recip_layer, dtype=np.int64),
                states=recip_all,
            )

    recip_cal = recip_all[cal_rows]
    recip_tgt = recip_all[tgt_rows]

    # Stage 2: Sequential donor extraction + subject-space map fit (one donor at a time)
    per_donor_staged: list[dict[str, Any]] = []
    map_device = "cuda" if torch.cuda.is_available() else "cpu"

    for donor_id in config.donor_models:
        prebuilt_entry = resolved_prebuilt.get(donor_id)
        explicit_dl: int | None = None
        if config.donor_layers and donor_id in config.donor_layers:
            explicit_dl = int(config.donor_layers[donor_id])
        elif prebuilt_entry is not None and prebuilt_entry[1] is not None:
            explicit_dl = int(prebuilt_entry[1])

        donor_fp = _cache_fingerprint(
            {
                "model": donor_id,
                "explicit_layer": explicit_dl,
                "offsets": list(config.donor_candidate_offsets),
                "recip_layer": recip_layer,
                "recip_num_layers": recip_num_layers,
                "prompt_prefix": config.donor_prompt_prefix,
                "template": config.subject_template,
                "load_in_4bit": config.donor_load_in_4bit,
                "load_in_8bit": config.donor_load_in_8bit,
                "subjects": all_subjs,
            }
        )
        donor_cache = work / f"donor_{_safe_slug(donor_id)}_{donor_fp}.npz" if work is not None else None
        if donor_cache is not None and donor_cache.exists():
            with np.load(donor_cache, allow_pickle=False) as z:
                donor_num_layers = int(z["num_layers"])
                cand_layers = [int(x) for x in z["layers"].tolist()]
                donor_states_by_layer = {l: np.asarray(z[f"L{l}"], dtype=np.float32) for l in cand_layers}
        else:
            donor_kwargs: dict[str, Any] = {
                "device": None if config.donor_device_map is not None else config.recipient_device,
                "device_map": config.donor_device_map,
                "max_memory": config.donor_max_memory,
                "load_in_4bit": config.donor_load_in_4bit,
                "load_in_8bit": config.donor_load_in_8bit,
                "local_files_only": config.local_files_only,
                "prompt_prefix": config.donor_prompt_prefix,
            }
            if adapter_factory is None and explicit_dl is not None:
                donor_kwargs["max_loaded_layers"] = int(explicit_dl)
            donor = factory(donor_id, **donor_kwargs)
            try:
                donor_num_layers = int(getattr(donor, "orig_num_layers", donor.num_layers))
                if explicit_dl is not None:
                    cand_layers = [explicit_dl]
                else:
                    center = proportional_layer(recip_layer, recip_num_layers, donor_num_layers)
                    cand_layers = sorted(
                        {
                            max(1, min(donor_num_layers, center + off))
                            for off in config.donor_candidate_offsets
                        }
                    )
                donor_states_by_layer = extract_subject_states(
                    donor,
                    all_subjs,
                    layers=cand_layers,
                    template=config.subject_template,
                    batch_size=config.batch_size,
                    show_progress=show_progress,
                )
            finally:
                donor.unload()
                _free_gpu()
            if donor_cache is not None:
                np.savez(
                    donor_cache,
                    num_layers=np.array(donor_num_layers, dtype=np.int64),
                    layers=np.array(cand_layers, dtype=np.int64),
                    **{f"L{l}": donor_states_by_layer[l] for l in cand_layers},
                )

        # Either reuse prebuilt map or select best candidate donor layer on calibration split
        if prebuilt_entry is not None:
            best_map: Any = prebuilt_entry[0]
            best_layer = cand_layers[0]
            mapped_check = np.asarray(best_map.transform(donor_states_by_layer[best_layer][tgt_rows]), dtype=np.float64)
            t1, mc = retrieval_top1(mapped_check, recip_tgt.astype(np.float64), max_queries=min(500, len(tgt_rows)))
            best_metrics = {
                "map_kind": f"prebuilt:{type(best_map).__name__}",
                "prebuilt": True,
                "target_retrieval_top1": round(t1, 4),
                "target_mean_cosine": round(mc, 4),
            }
            layer_scores = {best_layer: best_metrics}
        else:
            best_layer = cand_layers[0]
            best_map = None
            best_metrics = {}
            layer_scores = {}
            for la in cand_layers:
                mp, metrics = fit_subject_space_map(
                    donor_states_by_layer[la][cal_rows],
                    recip_cal,
                    scale_mode=config.scale_mode,
                    channel_standardize=config.channel_standardize,
                    donor_channel_standardize=config.donor_channel_standardize,
                    max_norm_ratio=config.max_norm_ratio,
                    pca_rank_cap=config.pca_rank_cap,
                    seed=config.seed,
                    device=map_device,
                    metadata={"donor": donor_id, "recipient": config.recipient_model, "layer_a": la, "layer_b": recip_layer},
                )
                layer_scores[la] = metrics
                if best_map is None or metrics["val_retrieval_top1"] > best_metrics["val_retrieval_top1"]:
                    best_layer = la
                    best_map = mp
                    best_metrics = metrics

        assert best_map is not None
        per_donor_staged.append(
            {
                "donor_id": donor_id,
                "donor_num_layers": donor_num_layers,
                "best_layer": best_layer,
                "best_map": best_map,
                "best_metrics": best_metrics,
                "layer_scores": layer_scores,
                "prebuilt": prebuilt_entry is not None,
                "donor_all": donor_states_by_layer[best_layer],
            }
        )

    per_donor_banks: list[SubjectDeltaBank] = []
    per_donor_cal_deltas: list[NDArray[np.float32]] = []
    donor_reports: list[dict[str, Any]] = []
    for st in per_donor_staged:
        donor_id = st["donor_id"]
        best_layer = st["best_layer"]
        best_map = st["best_map"]
        best_metrics = st["best_metrics"]
        d_all = st["donor_all"]
        if len(cal_rows) > 0:
            mapped_cal = np.asarray(best_map.transform(d_all[cal_rows]), dtype=np.float32)
            per_donor_cal_deltas.append((mapped_cal - recip_cal).astype(np.float32))

        bank_m = SubjectDeltaBank.build(
            tgt_subjs,
            d_all[tgt_rows],
            recip_tgt,
            best_map,
            recipient_layer=recip_layer,
            donor_layer=best_layer,
            storage="fp32" if (len(config.donor_models) > 1 or config.clip_quantile is not None) else config.storage,
            alpha=config.alpha,
            confidence_threshold=config.confidence_threshold,
            donor_model=donor_id,
            recipient_model=config.recipient_model,
            metadata={
                "distill_scale_mode": config.scale_mode,
                "val_retrieval_top1": best_metrics.get("val_retrieval_top1", best_metrics.get("target_retrieval_top1")),
                "val_mean_cosine": best_metrics.get("val_mean_cosine", best_metrics.get("target_mean_cosine")),
                "recipient_chat_mode": config.recipient_chat_mode,
                "recipient_prompt_prefix": recip_prefix,
                "recipient_system_prompt": config.recipient_system_prompt,
                **(
                    {"jepa_refinement": best_metrics["jepa_refinement"]}
                    if "jepa_refinement" in best_metrics
                    else {}
                ),
                **config.extra_metadata,
            },
        )
        per_donor_banks.append(bank_m)
        donor_reports.append(
            {
                "donor_model": donor_id,
                "donor_num_layers": st["donor_num_layers"],
                "selected_layer": best_layer,
                "candidate_scores": {str(k): v for k, v in st["layer_scores"].items()},
                "selected_metrics": best_metrics,
            }
        )

    # Stage 3: Single donor or multi-donor merge into one compact bank
    if len(per_donor_banks) == 1:
        final_bank = per_donor_banks[0]
    else:
        final_bank = SubjectDeltaBank.merge(
            per_donor_banks,
            weights=config.merge_weights,
            mode=config.merge_mode,
            join="intersection",
            min_agreement=config.min_agreement,
            storage="fp32" if config.clip_quantile is not None else config.storage,
            alpha=config.alpha,
            confidence_threshold=config.confidence_threshold,
            metadata={
                "recipient_chat_mode": config.recipient_chat_mode,
                "recipient_prompt_prefix": recip_prefix,
                "recipient_system_prompt": config.recipient_system_prompt,
                **config.extra_metadata,
            },
        )

    # Optional Stage 3b: R12 delta norm clipping (fitted strictly on calibration deltas when available)
    clip_norm_cap: float | None = None
    if config.clip_quantile is not None:
        if len(per_donor_cal_deltas) == len(per_donor_banks) and len(cal_rows) > 0:
            if len(per_donor_cal_deltas) == 1:
                ref_deltas = per_donor_cal_deltas[0]
            else:
                w = (
                    np.ones(len(per_donor_cal_deltas), dtype=np.float64)
                    if config.merge_weights is None
                    else np.asarray(config.merge_weights, dtype=np.float64)
                )
                w = w / w.sum()
                if config.merge_mode == "norm_matched":
                    rms_vals = [
                        max(float(np.sqrt(np.mean(np.sum(d.astype(np.float64) ** 2, axis=1)))), 1e-12)
                        for d in per_donor_cal_deltas
                    ]
                    target_rms = float(np.mean(rms_vals))
                    scaled = [d * (target_rms / r) for d, r in zip(per_donor_cal_deltas, rms_vals, strict=True)]
                else:
                    scaled = per_donor_cal_deltas
                ref_deltas = sum(wi * di for wi, di in zip(w, scaled, strict=True)).astype(np.float32)
        else:
            ref_deltas = final_bank.all_deltas()
        final_bank, clip_norm_cap = final_bank.clip_by_reference_quantile(ref_deltas, quantile=float(config.clip_quantile))
        if final_bank.storage != config.storage:
            final_bank = final_bank.quantize(config.storage)

    # Persist aliases from catalog + config onto final bank metadata for automatic SubjectMatcher support
    combined_aliases: dict[str, str] = dict(tgt_aliases_from_catalog)
    if config.aliases:
        combined_aliases.update(config.aliases)
    if combined_aliases:
        final_bank = final_bank.with_aliases(combined_aliases)

    report: dict[str, Any] = {
        "recipient_model": config.recipient_model,
        "recipient_num_layers": recip_num_layers,
        "recipient_layer": recip_layer,
        "recipient_hidden_size": final_bank.hidden_size,
        "recipient_chat_mode": config.recipient_chat_mode,
        "calibration_subjects": len(cal_subjs),
        "target_subjects": len(final_bank),
        "aliases_count": len(final_bank.aliases),
        "storage": final_bank.storage,
        "bytes_per_entry": final_bank.bytes_per_entry,
        "memory_bytes": final_bank.memory_bytes,
        "alpha": final_bank.alpha,
        "confidence_threshold": final_bank.confidence_threshold,
        "clip_quantile": config.clip_quantile,
        "clip_norm_cap": round(clip_norm_cap, 4) if clip_norm_cap is not None else None,
        "donors": donor_reports,
        "merged": len(per_donor_banks) > 1,
        "merge_mode": config.merge_mode if len(per_donor_banks) > 1 else None,
        "min_agreement": config.min_agreement,
        "consensus_pruning": final_bank.metadata.get("consensus_pruning"),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    return final_bank, report
