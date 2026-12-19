"""Staged, resumable, Local / Hugging Face adaptive distillation pipeline.

Produces clearly named, mutually verifiable ``.npz`` artifacts so recipients and
donors are easy to match, reuse across experiments, and merge incrementally:

  - ``recipients/R_<Recip>_L<Lr>_<catalog>.npz`` — recipient states + confidence scores
  - ``donors/D_<Donor>_L<Ld>_<catalog>.npz`` — reusable raw donor states
  - ``bridges/B_D_<Donor>_L<Ld>-to-R_<Recip>_L<Lr>_<method>.npz`` — fitted/refined Bridge
  - ``banks/D_<Donor>_L<Ld>-to-R_<Recip>_L<Lr>_<method>_<storage>.npz`` — standalone single-donor bank
  - ``banks/R_<Recip>_L<Lr>_<method>_<storage>_<mix6>.npz`` + ``.md`` — final merged bank + Markdown sidecar
"""

from __future__ import annotations

from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import shutil
import string
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Collection, Literal, Mapping, Sequence, TextIO

import numpy as np
import torch
from numpy.typing import NDArray

from platos_key.bridge import Bridge
from platos_key.datasets import DEFAULT_COMPLETION_PREFIX
from platos_key.distill import (
    SubjectCatalog,
    default_recipient_layer,
    fit_subject_space_map,
    load_aliases_file,
    load_jepa_calibration_specs,
    load_subject_catalog,
    parse_donor_spec,
    proportional_layer,
)
from platos_key.hf_jobs import (
    DEFAULT_HF_CUDA_IMAGE,
    DEFAULT_HF_PACKAGE_SPEC,
    DEFAULT_HF_PY312_IMAGE as DEFAULT_HF_PY312_IMAGE,
    PipelineProgress,
    _wrap_hf_shell_command,
)
from platos_key.maps import ScaleMode
from platos_key.matcher import TIERED_COMMON_WORDS
from platos_key.model import HFModelAdapter, guard_injection_layer, hc_geometry
from platos_key.runtime import (
    ArtifactStore,
    ResourceEstimate,
    RuntimeMode,
    RuntimeProfile,
    bridge_filename,
    cal_deltas_filename,
    catalog_slug,
    donor_key,
    donor_mix_hash,
    donor_state_filename,
    download_early_exit_shards,
    estimate_params_billions,
    estimate_resource_requirements,
    evict_hf_model_cache,
    gate_filename,
    merged_bank_filename,
    merged_bank_markdown_filename,
    meta_sidecar_filename,
    model_slug,
    normalize_method_tag,
    parse_bank_filename,
    probe_early_exit_shard_fraction,
    probe_model_metadata,
    recipient_confidence_filename,
    recipient_key,
    recipient_state_filename,
    single_donor_bank_filename,
)
from platos_key.subject_bank import (
    InHookUncertaintyGate,
    MergeMode,
    StorageFormat,
    SubjectDeltaBank,
    extract_subject_states,
    fit_inhook_uncertainty_gate,
    normalize_subject,
)

AdapterFactory = Callable[..., HFModelAdapter]
ConfidenceScorer = Callable[[HFModelAdapter, list[str]], NDArray[np.float32]]


# ---------------------------------------------------------------------------
# Stage-0 Lexical Curation & Deterministic Fingerprinting
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def catalog_fingerprint(subjects: Sequence[str]) -> str:
    """Return a deterministic SHA-256 hex digest for an ordered normalized subject list."""
    h = hashlib.sha256()
    for s in subjects:
        h.update(normalize_subject(str(s)).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def donor_fit_fingerprint(
    cfg: PipelineConfig,
    *,
    cal_subjects: Sequence[str],
    jepa_pairs: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Return a deterministic 16-hex digest covering all fit/refinement inputs for a donor bank."""
    jepa_sha: str | None = None
    if jepa_pairs:
        jh = hashlib.sha256()
        for spec in jepa_pairs:
            jh.update(normalize_subject(str(spec.get("subject", ""))).encode("utf-8"))
            jh.update(b"\t")
            jh.update(str(spec.get("student_prompt", "")).encode("utf-8"))
            jh.update(b"\t")
            jh.update(str(spec.get("teacher_prompt", "")).encode("utf-8"))
            jh.update(b"\n")
        jepa_sha = jh.hexdigest()
    payload: dict[str, Any] = {
        "cal_subjects_sha256": catalog_fingerprint(cal_subjects),
        "donor_prompt_prefix": cfg.donor_prompt_prefix,
        "scale_mode": cfg.scale_mode,
        "channel_standardize": cfg.channel_standardize,
        "donor_channel_standardize": cfg.donor_channel_standardize,
        "alpha": float(cfg.alpha),
        "confidence_threshold": None if cfg.confidence_threshold is None else float(cfg.confidence_threshold),
        "seed": int(cfg.seed),
        "jepa_pairs_sha256": jepa_sha,
    }
    if jepa_sha is not None:
        payload.update(
            {
                "jepa_objective": cfg.jepa_objective,
                "jepa_epochs": int(cfg.jepa_epochs),
                "jepa_lr": float(cfg.jepa_lr),
                "jepa_alpha": float(cfg.jepa_alpha),
            }
        )
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def curate_longtail_catalog(
    raw_subjects: Sequence[str],
    *,
    min_words: int = 2,
    require_title_case: bool = True,
    exclude_subjects: Collection[str] | None = None,
) -> list[str]:
    """Stage-1 lexical anti-degradation filter for multi-domain long-tail entity catalogs.

    Removes single-word dictionary nouns, lowercase common phrases, duplicate entries,
    and explicitly excluded head entities.
    """
    excluded = {normalize_subject(s).lower() for s in (exclude_subjects or ())}
    punct = string.punctuation + "“”‘’—–"
    seen: set[str] = set()
    kept: list[str] = []
    for raw in raw_subjects:
        norm = normalize_subject(str(raw))
        if not norm:
            continue
        low = norm.lower()
        if low in excluded or low in seen:
            continue
        words = norm.split()
        if len(words) < int(min_words):
            continue
        cleaned_words = [w.strip(punct) for w in words]
        if low.strip(punct) in TIERED_COMMON_WORDS:
            continue
        if require_title_case:
            # At least one non-stopword content token must start with an uppercase letter
            # (allows particles like "van Beethoven" while rejecting "The aardvark" or "the box")
            has_upper_content = any(
                cw and cw[0].isupper() and cw.lower() not in TIERED_COMMON_WORDS
                for cw in cleaned_words
            )
            if not has_upper_content:
                continue
        seen.add(low)
        kept.append(norm)
    return kept


# ---------------------------------------------------------------------------
# Built-In Stage-3 Recipient Confidence Scorer (Fast Single-Prefill p1)
# ---------------------------------------------------------------------------


@torch.no_grad()
def default_recipient_confidence_scorer(
    adapter: HFModelAdapter,
    subjects: list[str],
    *,
    batch_size: int = 32,
    progress: PipelineProgress | None = None,
) -> NDArray[np.float32]:
    """Compute a fast, label-free baseline completion confidence score ``p1 in [0, 1]`` per entity.

    Intentionally bypasses chat-template wrapping even when ``adapter.chat_mode=True`` so the
    next-token distribution immediately follows ``"{s} is a"`` rather than an assistant opening
    turn token (e.g. ``"Sure"``, ``"I"``, or ``<think>``).
    """
    if not subjects:
        return np.zeros((0,), dtype=np.float32)

    tok = adapter.tokenizer
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tok, "eos_token_id", 0) or 0
    if isinstance(pad_id, (list, tuple)):
        pad_id = int(pad_id[0])

    # Raw completion probe (never chat-templated) with neutral prefix to avoid BOS attention-sink artifacts
    prefix = DEFAULT_COMPLETION_PREFIX
    total = len(subjects)
    scores = np.zeros((total,), dtype=np.float32)
    step = min(max(1, int(batch_size)), 64)
    report_every = max(step * 32, 2048)
    next_report = report_every
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if progress is not None and total > step:
        progress.reset_substep_timer()

    use_logits_to_keep = True
    use_position_ids = True
    start = 0
    while start < total:
        batch_subjs = subjects[start : start + step]
        prompts = [f"{prefix}{s} is a" for s in batch_subjs]
        encoded = [tok(p, add_special_tokens=True)["input_ids"] for p in prompts]
        max_len = max(len(ids) for ids in encoded)
        bsz = len(encoded)
        try:
            input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=adapter.device)
            attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=adapter.device)
            for i, ids in enumerate(encoded):
                n = len(ids)
                input_ids[i, max_len - n :] = torch.tensor(ids, dtype=torch.long, device=adapter.device)
                attn_mask[i, max_len - n :] = 1
            pos_ids = (attn_mask.long().cumsum(dim=-1) - 1).clamp(min=0)

            def _call_model() -> Any:
                kw: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attn_mask,
                    "use_cache": False,
                }
                if use_position_ids:
                    kw["position_ids"] = pos_ids
                if use_logits_to_keep:
                    kw["logits_to_keep"] = 1
                return adapter.model(**kw)

            try:
                out = _call_model()
            except TypeError:
                if use_logits_to_keep:
                    use_logits_to_keep = False
                    try:
                        out = _call_model()
                    except TypeError:
                        use_position_ids = False
                        out = _call_model()
                elif use_position_ids:
                    use_position_ids = False
                    out = _call_model()
                else:
                    raise
            last_logits = out.logits[:, -1, :].to(torch.float32)
            p1 = torch.softmax(last_logits, dim=-1).max(dim=-1).values
            done = start + bsz
            scores[start:done] = p1.detach().cpu().numpy().astype(np.float32)
            del input_ids, attn_mask, pos_ids, out, last_logits, p1
            start = done
            if progress is not None and total > step and (done >= next_report or done >= total):
                progress.update_substep(
                    done=done,
                    total=total,
                    label="confidence",
                    detail=f"{done}/{total} entities (bs={step})",
                )
                next_report = done + report_every
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and step > 1:
                step = max(1, step // 2)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            raise
    return scores


# ---------------------------------------------------------------------------
# Resumable StateArchive (R_...npz & D_...npz)
# ---------------------------------------------------------------------------


@dataclass
class StateArchive:
    """Self-describing, pickle-free ``.npz`` archive of extracted calibration + catalog states."""

    kind: Literal["recipient", "donor"]
    model_id: str
    layer: int
    subjects: list[str]
    states: NDArray[np.float32]
    cal_subjects: list[str]
    cal_states: NDArray[np.float32]
    catalog_sha256: str
    confidence_scores: NDArray[np.float32] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def uncertainty_scores(self) -> NDArray[np.float32] | None:
        """Backward-compatible alias for ``confidence_scores``."""
        return self.confidence_scores

    def save(
        self,
        path: str | Path,
        *,
        states_dtype: Literal["auto", "float16", "float32"] = "auto",
        compress: bool | Literal["auto"] = "auto",
    ) -> Path:
        """Persist this archive to ``path`` so ``push_to_hub(archive, ...)`` works seamlessly."""
        return save_state_archive(
            path,
            kind=self.kind,
            model_id=self.model_id,
            layer=self.layer,
            subjects=self.subjects,
            states=self.states,
            cal_subjects=self.cal_subjects,
            cal_states=self.cal_states,
            catalog_sha256=self.catalog_sha256,
            confidence_scores=self.confidence_scores,
            metadata=self.metadata,
            states_dtype=states_dtype,
            compress=compress,
        )


_STATE_ARCHIVE_UNCOMPRESSED_THRESHOLD_BYTES = 16 * 1024 * 1024  # 16 MiB
_STATE_ARCHIVE_FP16_SAFE_MAX_ABS = 60_000.0


def _select_archive_states_array(
    states: NDArray[Any],
    states_dtype: Literal["auto", "float16", "float32"],
) -> NDArray[Any]:
    """Cast catalog ``states`` for compact archive storage without overflowing fp16."""
    arr = np.asarray(states)
    if states_dtype == "float32":
        return np.asarray(arr, dtype=np.float32)
    if states_dtype == "float16":
        return np.asarray(arr, dtype=np.float16)
    if states_dtype != "auto":
        raise ValueError(f"Unsupported states_dtype={states_dtype!r}; expected 'auto', 'float16', or 'float32'.")
    if arr.dtype == np.float16:
        return arr
    if arr.size == 0:
        return np.asarray(arr, dtype=np.float16)
    min_v = float(arr.min())
    max_v = float(arr.max())
    if math.isfinite(min_v) and math.isfinite(max_v) and max(abs(min_v), abs(max_v)) <= _STATE_ARCHIVE_FP16_SAFE_MAX_ABS:
        return arr.astype(np.float16, copy=False)
    return np.asarray(arr, dtype=np.float32)


def save_state_archive(
    path: str | Path,
    *,
    kind: Literal["recipient", "donor"],
    model_id: str,
    layer: int,
    subjects: Sequence[str],
    states: NDArray[np.float32],
    cal_subjects: Sequence[str],
    cal_states: NDArray[np.float32],
    catalog_sha256: str,
    confidence_scores: NDArray[np.float32] | None = None,
    uncertainty_scores: NDArray[np.float32] | None = None,
    metadata: Mapping[str, Any] | None = None,
    states_dtype: Literal["auto", "float16", "float32"] = "auto",
    compress: bool | Literal["auto"] = "auto",
) -> Path:
    """Persist a ``R_...npz`` or ``D_...npz`` state archive with ``allow_pickle=False``.

    By default (``states_dtype="auto"``, ``compress="auto"``):
    - ``cal_states`` is always stored in ``float32`` to preserve full SVD/Procrustes fit precision.
    - ``states`` is stored in ``float16`` whenever all values are finite and ``<= 60,000`` in
      magnitude (2x smaller archives with automatic ``float32`` fallback on extreme outlier channels).
    - Archives with ``states.nbytes >= 16 MiB`` are written uncompressed via ``np.savez`` to avoid
      multi-minute single-threaded zlib stalls on multi-GB float matrices.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    scores = confidence_scores if confidence_scores is not None else uncertainty_scores
    stored_states = _select_archive_states_array(states, states_dtype)
    if compress == "auto":
        use_compress = int(stored_states.nbytes) < _STATE_ARCHIVE_UNCOMPRESSED_THRESHOLD_BYTES
    elif isinstance(compress, bool):
        use_compress = compress
    else:
        raise ValueError(f"Unsupported compress={compress!r}; expected 'auto', True, or False.")
    meta = {
        "schema": 1,
        "archive_kind": kind,
        "model_id": str(model_id),
        "layer": int(layer),
        "catalog_sha256": str(catalog_sha256),
        "n_subjects": len(subjects),
        "n_cal_subjects": len(cal_subjects),
        "hidden_size": int(stored_states.shape[1]),
        "states_dtype": str(stored_states.dtype),
        "compressed": bool(use_compress),
        **dict(metadata or {}),
    }
    payload: dict[str, Any] = {
        "archive_kind": np.array(kind),
        "meta_json": np.array(json.dumps(meta, sort_keys=True)),
        "subjects_json": np.array(json.dumps(list(subjects))),
        "cal_subjects_json": np.array(json.dumps(list(cal_subjects))),
        "states": stored_states,
        "cal_states": np.asarray(cal_states, dtype=np.float32),
    }
    if scores is not None:
        arr_c = np.asarray(scores, dtype=np.float32)
        if arr_c.shape != (len(subjects),):
            raise ValueError(
                f"confidence_scores shape {arr_c.shape} does not match len(subjects)={len(subjects)}"
            )
        payload["confidence_scores"] = arr_c
    if use_compress:
        np.savez_compressed(out, **payload)
    else:
        np.savez(out, **payload)
    return out


def load_state_archive(path: str | Path, *, load_states: bool = True) -> StateArchive:
    """Load a ``R_...npz`` or ``D_...npz`` archive safely (``allow_pickle=False``).

    Pass ``load_states=False`` when only metadata, ``cal_states``, or ``confidence_scores``
    are needed, avoiding multi-GB RAM spikes from reading the full catalog ``states`` matrix.
    """
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["meta_json"]))
        subjects = list(json.loads(str(d["subjects_json"])))
        cal_subjects = list(json.loads(str(d["cal_subjects_json"])))
        cal_states = np.asarray(d["cal_states"], dtype=np.float32)
        if load_states:
            states = np.asarray(d["states"], dtype=np.float32)
        else:
            hdim = int(meta.get("hidden_size") or (cal_states.shape[1] if cal_states.ndim == 2 else 0))
            states = np.zeros((0, hdim), dtype=np.float32)
        if "confidence_scores" in d.files:
            conf = np.asarray(d["confidence_scores"], dtype=np.float32)
        elif "uncertainty_scores" in d.files:
            conf = np.asarray(d["uncertainty_scores"], dtype=np.float32)
        else:
            conf = None
    kind = str(meta["archive_kind"])
    if kind not in ("recipient", "donor"):
        raise ValueError(f"Invalid archive_kind in {path}: {kind!r}")
    return StateArchive(
        kind=kind,  # type: ignore[arg-type]
        model_id=str(meta["model_id"]),
        layer=int(meta["layer"]),
        subjects=subjects,
        states=states,
        cal_subjects=cal_subjects,
        cal_states=cal_states,
        catalog_sha256=str(meta["catalog_sha256"]),
        confidence_scores=conf,
        metadata=meta,
    )


def _save_confidence_sidecar(
    path: Path,
    *,
    subjects: Sequence[str],
    confidence_scores: NDArray[np.float32],
    catalog_sha256: str,
    prompt_fingerprint: str,
) -> Path:
    meta = {
        "schema": 1,
        "kind": "recipient_confidence_sidecar",
        "catalog_sha256": str(catalog_sha256),
        "prompt_fingerprint": str(prompt_fingerprint),
        "n_subjects": len(subjects),
    }
    np.savez_compressed(
        path,
        meta_json=np.array(json.dumps(meta, sort_keys=True)),
        subjects_json=np.array(json.dumps(list(subjects))),
        confidence_scores=np.asarray(confidence_scores, dtype=np.float32),
    )
    return path


def _load_confidence_sidecar(path: str | Path) -> tuple[dict[str, float], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["meta_json"]))
        subjects = list(json.loads(str(d["subjects_json"])))
        scores = np.asarray(d["confidence_scores"], dtype=np.float32)
    return {s: float(u) for s, u in zip(subjects, scores)}, meta


def _save_cal_deltas_sidecar(
    path: Path,
    *,
    cal_subjects: Sequence[str],
    cal_deltas: NDArray[np.float32],
    catalog_sha256: str,
    prompt_fingerprint: str,
) -> Path:
    arr = np.asarray(cal_deltas, dtype=np.float32)
    max_abs = np.max(np.abs(arr), axis=1) if arr.shape[0] > 0 else np.zeros((0,), dtype=np.float32)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(arr / scales[:, None]), -127.0, 127.0).astype(np.int8) if arr.shape[0] > 0 else np.zeros(arr.shape, dtype=np.int8)
    meta = {
        "schema": 1,
        "kind": "cal_deltas_sidecar_int8",
        "catalog_sha256": str(catalog_sha256),
        "prompt_fingerprint": str(prompt_fingerprint),
        "cal_subjects_sha256": catalog_fingerprint(cal_subjects),
        "n_cal_subjects": len(cal_subjects),
    }
    np.savez_compressed(
        path,
        meta_json=np.array(json.dumps(meta, sort_keys=True)),
        q_deltas=q,
        scales=scales,
    )
    return path


def _load_cal_deltas_sidecar(path: str | Path) -> tuple[NDArray[np.float32], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["meta_json"]))
        q = np.asarray(d["q_deltas"], dtype=np.float32)
        scales = np.asarray(d["scales"], dtype=np.float32)
    return (q * scales[:, None]).astype(np.float32), meta


def _checkpoint_dir_for(store: ArtifactStore, tag: str) -> Path:
    """Return a deterministic persistent checkpoint directory so crashes resume cleanly."""
    base = getattr(store, "root", None) or getattr(store, "cache_dir", None)
    if base is None:
        return Path(tempfile.gettempdir()) / "platos_key_checkpoints" / tag
    return Path(base) / ".checkpoints" / tag


def _extract_states_chunked(
    adapter: HFModelAdapter,
    subjects: Sequence[str],
    layer: int,
    *,
    batch_size: int,
    chunk_size: int,
    checkpoint_dir: Path | None = None,
    checkpoint_tag: str = "states",
    progress: PipelineProgress | None = None,
    substep_label: str = "chunks",
) -> NDArray[np.float32]:
    """Extract subject states in persistent resumable chunks so large catalogs survive crashes."""
    total = len(subjects)
    if total == 0:
        return np.zeros((0, adapter.hidden_size), dtype=np.float32)
    step = max(1, int(chunk_size))
    n_chunks = (total + step - 1) // step
    chunks: list[NDArray[np.float32]] = []
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if progress is not None and n_chunks > 1:
        progress.reset_substep_timer()
    for chunk_idx, start in enumerate(range(0, total, step), start=1):
        end = min(total, start + step)
        ckpt_path = (
            checkpoint_dir / f"{checkpoint_tag}_{start:07d}_{end:07d}.npy"
            if checkpoint_dir is not None
            else None
        )
        reused_chunk = False
        if ckpt_path is not None and ckpt_path.is_file():
            arr = np.asarray(np.load(ckpt_path, allow_pickle=False), dtype=np.float32)
            if arr.shape == (end - start, adapter.hidden_size):
                chunks.append(arr)
                reused_chunk = True
        if not reused_chunk:
            arr = extract_subject_states(
                adapter,
                list(subjects[start:end]),
                layers=[int(layer)],
                batch_size=int(batch_size),
                show_progress=False,
            )[int(layer)]
            if ckpt_path is not None:
                tmp_npy = ckpt_path.with_suffix(".tmp.npy")
                np.save(tmp_npy, arr)
                tmp_npy.replace(ckpt_path)
            chunks.append(arr)
        if progress is not None and n_chunks > 1:
            progress.update_substep(
                done=chunk_idx,
                total=n_chunks,
                label=substep_label,
                detail=f"{end}/{total} entities" + (" cached" if reused_chunk else ""),
            )
    return np.concatenate(chunks, axis=0)


def _extract_cat_and_cal_dedup(
    adapter: HFModelAdapter,
    cat_subjects: Sequence[str],
    cal_subjects: Sequence[str],
    layer: int,
    *,
    batch_size: int,
    chunk_size: int,
    ckpt_dir: Path,
    cat_tag: str,
    cal_tag: str,
    progress: PipelineProgress | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Extract catalog and calibration states without running duplicate passes on shared subjects."""
    cat_states = _extract_states_chunked(
        adapter,
        cat_subjects,
        layer,
        batch_size=batch_size,
        chunk_size=chunk_size,
        checkpoint_dir=ckpt_dir / "cat",
        checkpoint_tag=cat_tag,
        progress=progress,
        substep_label="chunks",
    )
    cat_idx = {s: i for i, s in enumerate(cat_subjects)}
    extra_cal: list[str] = []
    extra_idx: dict[str, int] = {}
    for s in cal_subjects:
        if s not in cat_idx and s not in extra_idx:
            extra_idx[s] = len(extra_cal)
            extra_cal.append(s)

    extra_states = (
        _extract_states_chunked(
            adapter,
            extra_cal,
            layer,
            batch_size=batch_size,
            chunk_size=chunk_size,
            checkpoint_dir=ckpt_dir / "cal",
            checkpoint_tag=cal_tag,
            progress=progress,
            substep_label="cal_chunks",
        )
        if extra_cal
        else np.zeros((0, adapter.hidden_size), dtype=np.float32)
    )
    if not cal_subjects:
        cal_states = np.zeros((0, adapter.hidden_size), dtype=np.float32)
    elif not extra_cal:
        indices = np.array([cat_idx[s] for s in cal_subjects], dtype=np.intp)
        cal_states = cat_states[indices].copy()
    else:
        cal_states = np.empty((len(cal_subjects), adapter.hidden_size), dtype=np.float32)
        for i, s in enumerate(cal_subjects):
            if s in cat_idx:
                cal_states[i] = cat_states[cat_idx[s]]
            else:
                cal_states[i] = extra_states[extra_idx[s]]
    return cat_states, cal_states


# ---------------------------------------------------------------------------
# Pipeline Configuration & Helpers
# ---------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    """Configuration for the adaptive Local / Hugging Face distillation pipeline."""

    recipient_model: str
    recipient_layer: int | None = None
    donors: list[tuple[str, int | None]] = field(default_factory=list)
    catalog_path: Path | None = None
    catalog_name: str = "catalog"
    calibration_path: Path | None = None
    aliases_path: Path | None = None
    exclude_subjects_path: Path | None = None
    gate_prompts_path: Path | None = None
    gate_ridge_lambda: float = 1000.0
    curate_catalog: bool = False
    mode: RuntimeMode = "auto"
    staging_repo: str | None = None
    staging_repo_type: Literal["dataset", "space"] = "dataset"
    chat_mode: bool = False
    system_prompt: str | None = None
    recipient_prompt_prefix: str | None = None
    donor_prompt_prefix: str = DEFAULT_COMPLETION_PREFIX
    scale_mode: ScaleMode = "projected_frobenius"
    channel_standardize: bool | Literal["auto"] = "auto"
    donor_channel_standardize: bool | Literal["auto"] = "auto"
    jepa_refine_path: Path | None = None
    jepa_refine_pairs: list[dict[str, str]] | None = None
    jepa_objective: Literal["jepa", "teacher_kl"] = "teacher_kl"
    jepa_epochs: int = 4
    jepa_lr: float = 3e-4
    jepa_alpha: float = 0.80
    single_donor_storage: StorageFormat = "int8"
    merged_storage: StorageFormat = "int4"
    merge_mode: MergeMode = "norm_matched"
    min_agreement: float | None = 0.50
    max_recipient_confidence: float | None = None
    clip_quantile: float | None = 0.95
    alpha: float = 0.80
    confidence_threshold: float | None = 0.70
    chunk_size: int | None = None
    batch_size: int | None = None
    local_files_only: bool = False
    force_4bit: bool = False
    skip_preflight: bool = False
    max_auto_calibration_subjects: int = 15_000
    seed: int = 0

    def method_tag(self) -> str:
        if self.jepa_refine_pairs or self.jepa_refine_path is not None:
            return normalize_method_tag(self.jepa_objective)
        return "procrustes"

    def effective_recipient_prefix(self) -> str:
        if self.recipient_prompt_prefix is not None:
            return self.recipient_prompt_prefix
        return "" if self.chat_mode else DEFAULT_COMPLETION_PREFIX

    def prompt_fingerprint(self) -> str:
        raw = json.dumps(
            {
                "chat_mode": bool(self.chat_mode),
                "system_prompt": self.system_prompt or "",
                "recipient_prompt_prefix": self.effective_recipient_prefix(),
            },
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _resolve_input_file(path: Path, store: ArtifactStore | None, subdir: str) -> Path:
    """Resolve a local input file, or pull it from ``store`` (e.g., ``catalogs/<name>``) inside HF Jobs."""
    if path.is_file():
        return path
    if store is not None:
        rel = f"{subdir}/{path.name}"
        if store.exists(rel):
            return store.get(rel)
    raise FileNotFoundError(f"Input file not found locally ({path}) or in store ({subdir}/{path.name})")


def _write_meta_sidecar(store: ArtifactStore, rel_path: str, payload: Mapping[str, Any], *, tmp_dir: Path) -> None:
    """Persist a tiny JSON provenance sidecar under ``manifests/`` for fast remote reuse checks."""
    sidecar_rel = meta_sidecar_filename(rel_path)
    local_meta = tmp_dir / (Path(rel_path).name + ".meta.json")
    local_meta.write_text(json.dumps(dict(payload), sort_keys=True), encoding="utf-8")
    store.put(local_meta, sidecar_rel, message=f"Add provenance manifest {sidecar_rel}")


def stage_pipeline_inputs(cfg: PipelineConfig, store: ArtifactStore) -> list[str]:
    """Upload local catalog, calibration, aliases, exclusion, gate-prompt, and JEPA files into ``store`` under ``catalogs/``.

    Run this once before launching remote Hugging Face Jobs so every worker container can fetch
    the exact same input files via ``HFStagingStore``.
    """
    staged: list[str] = []
    for path in (
        cfg.catalog_path,
        cfg.calibration_path,
        cfg.aliases_path,
        cfg.exclude_subjects_path,
        cfg.gate_prompts_path,
        cfg.jepa_refine_path,
    ):
        if path is None or not path.is_file():
            continue
        rel = f"catalogs/{path.name}"
        store.put(path, rel, message=f"Stage input file {rel}")
        staged.append(rel)
    if cfg.jepa_refine_path is None and cfg.jepa_refine_pairs:
        rel = "catalogs/jepa_notes.jsonl"
        with tempfile.TemporaryDirectory(prefix="pk_stage_jepa_") as tmp_dir:
            tmp_jepa = Path(tmp_dir) / "jepa_notes.jsonl"
            lines = [json.dumps(dict(row), ensure_ascii=False) for row in cfg.jepa_refine_pairs]
            tmp_jepa.write_text("\n".join(lines) + "\n", encoding="utf-8")
            store.put(tmp_jepa, rel, message=f"Stage in-memory JEPA notes {rel}")
        staged.append(rel)
    return staged


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _stage_input_file_if_hf(path: Path | None, store: ArtifactStore, subdir: str) -> None:
    """Upload local catalog/calibration/jepa inputs into remote staging store whenever missing or modified."""
    if path is None or not path.is_file():
        return
    if hasattr(store, "repo_id"):
        rel = f"{subdir}/{path.name}"
        if store.exists(rel):
            try:
                remote_local = store.get(rel)
                if _file_sha256(path) == _file_sha256(remote_local):
                    return
            except Exception:
                pass
        store.put(path, rel, message=f"Stage input file {rel}")


def _resolved_jepa_pairs(
    cfg: PipelineConfig,
    store: ArtifactStore | None = None,
) -> list[dict[str, str]] | None:
    """Resolve JEPA/Teacher-KL pairs from ``cfg.jepa_refine_pairs`` or ``cfg.jepa_refine_path``."""
    if cfg.jepa_refine_pairs:
        return list(cfg.jepa_refine_pairs)
    if cfg.jepa_refine_path is not None:
        jp = _resolve_input_file(cfg.jepa_refine_path, store, "catalogs")
        return load_jepa_calibration_specs(jp)
    return None


def _load_gate_prompts(
    cfg: PipelineConfig,
    store: ArtifactStore | None = None,
) -> tuple[list[str], list[str], str]:
    """Load ``(prompts, subjects, sha256)`` for 1-pass ``InHookUncertaintyGate`` calibration.

    Uses ``cfg.gate_prompts_path`` if supplied (JSON/JSONL with ``prompt``/``student_prompt``/``question``
    and ``subject``/``sub_label``), otherwise automatically reuses ``student_prompt`` + ``subject``
    from ``_resolved_jepa_pairs()``.
    """
    prompts: list[str] = []
    subjects: list[str] = []
    if cfg.gate_prompts_path is not None:
        gp = _resolve_input_file(cfg.gate_prompts_path, store, "catalogs")
        if gp.suffix.lower() == ".jsonl":
            rows = [json.loads(ln) for ln in gp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        else:
            obj = json.loads(gp.read_text(encoding="utf-8"))
            rows = obj if isinstance(obj, list) else obj.get("items", obj.get("pairs", []))
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            p = row.get("prompt") or row.get("student_prompt") or row.get("question")
            s = row.get("subject") or row.get("sub_label") or row.get("entity")
            if p and s:
                prompts.append(str(p))
                subjects.append(normalize_subject(str(s)))
    else:
        jepa_pairs = _resolved_jepa_pairs(cfg, store)
        if jepa_pairs:
            for spec in jepa_pairs:
                prompts.append(str(spec["student_prompt"]))
                subjects.append(normalize_subject(str(spec["subject"])))

    if len(prompts) < 4:
        raise ValueError(
            "Gate stage requires at least 4 (prompt, subject) pairs via --gate-prompts or --jepa-refine."
        )
    h = hashlib.sha256()
    for p, s in zip(prompts, subjects):
        h.update(s.encode("utf-8"))
        h.update(b"\t")
        h.update(p.encode("utf-8"))
        h.update(b"\n")
    return prompts, subjects, h.hexdigest()


def _load_catalog_and_calibration(
    cfg: PipelineConfig,
    store: ArtifactStore | None = None,
) -> tuple[SubjectCatalog, list[str], str]:
    if cfg.catalog_path is None:
        raise ValueError("PipelineConfig.catalog_path is required")
    cat_p = _resolve_input_file(cfg.catalog_path, store, "catalogs")
    cat = load_subject_catalog(cat_p)

    excluded_low: set[str] = set()
    if cfg.exclude_subjects_path is not None:
        ex_p = _resolve_input_file(cfg.exclude_subjects_path, store, "catalogs")
        excluded_low = {s.lower() for s in load_subject_catalog(ex_p).subjects}

    if cfg.curate_catalog:
        curated = curate_longtail_catalog(cat.subjects, exclude_subjects=excluded_low)
        curated_set = set(curated)
        cat = SubjectCatalog(
            subjects=curated,
            aliases={k: v for k, v in cat.aliases.items() if v in curated_set},
        )
    elif excluded_low:
        kept = [s for s in cat.subjects if s.lower() not in excluded_low]
        kept_set = set(kept)
        cat = SubjectCatalog(
            subjects=kept,
            aliases={k: v for k, v in cat.aliases.items() if v in kept_set},
        )
    if cfg.aliases_path is not None:
        al_p = _resolve_input_file(cfg.aliases_path, store, "catalogs")
        cat = cat.merged_with(load_aliases_file(al_p))
    if cfg.calibration_path is not None:
        cal_p = _resolve_input_file(cfg.calibration_path, store, "catalogs")
        cal_subjects = list(load_subject_catalog(cal_p).subjects)
    else:
        cap = max(4, int(cfg.max_auto_calibration_subjects))
        if len(cat.subjects) > cap:
            # Deterministic evenly spaced subsample across the catalog (avoids domain/alphabetical bias and SVD OOM)
            pick = np.linspace(0, len(cat.subjects) - 1, num=cap, dtype=int)
            cal_subjects = [cat.subjects[int(i)] for i in pick]
        else:
            cal_subjects = list(cat.subjects)

    # Always union JEPA calibration subjects into cal_subjects so R_ and D_ archives contain them
    jepa_pairs = _resolved_jepa_pairs(cfg, store)
    if jepa_pairs:
        seen_cal = set(cal_subjects)
        for spec in jepa_pairs:
            subj = normalize_subject(str(spec.get("subject", "")))
            if subj and subj not in seen_cal:
                seen_cal.add(subj)
                cal_subjects.append(subj)

    return cat, cal_subjects, catalog_fingerprint(cat.subjects)


def preflight_pipeline(
    cfg: PipelineConfig,
    profile: RuntimeProfile | None = None,
    *,
    n_subjects: int | None = None,
) -> dict[str, Any]:
    """Estimate GPU VRAM and peak disk requirements for recipient + every donor before running."""
    prof = profile or RuntimeProfile.detect(mode=cfg.mode, staging_repo=cfg.staging_repo)
    if n_subjects is None:
        if cfg.catalog_path is not None and cfg.catalog_path.is_file():
            n_sub = len(load_subject_catalog(cfg.catalog_path).subjects)
        else:
            n_sub = 10_000
    else:
        n_sub = int(n_subjects)
    if cfg.calibration_path is not None and cfg.calibration_path.is_file():
        n_extract = n_sub + len(load_subject_catalog(cfg.calibration_path).subjects)
    else:
        n_extract = n_sub

    r_meta = probe_model_metadata(cfg.recipient_model, local_files_only=cfg.local_files_only)
    r_orig = r_meta.get("orig_num_layers")
    r_no_trunc = bool(r_meta.get("hidden_size_per_layer_input", 0) > 0 or r_meta.get("loop_num_passes", 1) > 1)
    r_resolved_layer = cfg.recipient_layer
    if r_resolved_layer is None and r_orig:
        r_resolved_layer = default_recipient_layer(int(r_orig))
        r_min_rec = int(r_meta.get("min_recommended_layer") or 1)
        if r_min_rec > r_resolved_layer:
            r_resolved_layer = min(int(r_orig), r_min_rec)
    r_need_full = bool(
        cfg.max_recipient_confidence is not None or r_resolved_layer is None or r_no_trunc
    )
    r_exact_frac = (
        probe_early_exit_shard_fraction(cfg.recipient_model, int(r_resolved_layer), local_files_only=True)
        if (not r_need_full and r_resolved_layer is not None)
        else None
    )
    r_frac = (
        1.0
        if r_need_full
        else (min(1.0, float(r_resolved_layer) / float(r_orig)) if (r_resolved_layer and r_orig) else 0.35)
    )
    has_jepa = bool(cfg.jepa_refine_pairs or cfg.jepa_refine_path)
    r_est = estimate_resource_requirements(
        model_id=cfg.recipient_model,
        profile=prof,
        n_subjects=n_extract,
        hidden_size=int(r_meta.get("unfolded_hidden_size") or 4096),
        layer_frac=r_frac,
        exact_shard_frac=r_exact_frac,
        include_full_model=r_need_full,
        include_jepa_backward=has_jepa,
        total_weight_bytes=r_meta.get("total_weight_bytes"),
        local_weights_cached=bool(cfg.local_files_only or Path(cfg.recipient_model).exists()),
        force_4bit=cfg.force_4bit,
        is_prequantized=bool(r_meta.get("is_prequantized", False)),
        min_gpu_arch=r_meta.get("min_gpu_arch", "any"),
    )

    donor_ests: list[dict[str, Any]] = []
    all_ok = r_est.vram_ok and r_est.disk_ok
    all_est_objs: list[ResourceEstimate] = [r_est]
    for d_model, d_layer in cfg.donors:
        d_meta = probe_model_metadata(d_model, local_files_only=cfg.local_files_only)
        d_orig = d_meta.get("orig_num_layers")
        d_no_trunc = bool(d_meta.get("hidden_size_per_layer_input", 0) > 0 or d_meta.get("loop_num_passes", 1) > 1)
        d_resolved_layer = d_layer
        if d_resolved_layer is None and r_resolved_layer is not None and r_orig and d_orig:
            d_resolved_layer = proportional_layer(r_resolved_layer, int(r_orig), int(d_orig))
            d_min_rec = int(d_meta.get("min_recommended_layer") or 1)
            if d_min_rec > d_resolved_layer:
                d_resolved_layer = min(int(d_orig), d_min_rec)
        d_need_full = bool(d_resolved_layer is None or d_no_trunc)
        d_exact_frac = (
            probe_early_exit_shard_fraction(d_model, int(d_resolved_layer), local_files_only=True)
            if (not d_need_full and d_resolved_layer is not None)
            else None
        )
        d_frac = (
            1.0
            if d_need_full
            else (min(1.0, float(d_resolved_layer) / float(d_orig)) if (d_resolved_layer and d_orig) else 0.35)
        )
        d_est = estimate_resource_requirements(
            model_id=d_model,
            profile=prof,
            n_subjects=n_extract,
            hidden_size=int(d_meta.get("unfolded_hidden_size") or 4096),
            layer_frac=d_frac,
            exact_shard_frac=d_exact_frac,
            include_full_model=d_need_full,
            include_jepa_backward=False,
            total_weight_bytes=d_meta.get("total_weight_bytes"),
            local_weights_cached=bool(cfg.local_files_only or Path(d_model).exists()),
            force_4bit=cfg.force_4bit,
            is_prequantized=bool(d_meta.get("is_prequantized", False)),
            min_gpu_arch=d_meta.get("min_gpu_arch", "any"),
        )
        all_ok = all_ok and d_est.vram_ok and d_est.disk_ok
        all_est_objs.append(d_est)
        donor_ests.append(d_est.to_dict())

    # Local mode NEVER deletes the local HF cache, so cumulative disk sums uncached shards + all state archives;
    # remote HF mode evicts finished models between stages so peak disk is max(stage peak).
    if prof.mode == "local":
        cumulative_disk_gb = round(
            sum(e.shards_disk_gb for e in all_est_objs)
            + sum(e.states_and_checkpoints_disk_gb for e in all_est_objs)
            + 4.0,
            2,
        )
    else:
        cumulative_disk_gb = round(max((e.peak_disk_gb for e in all_est_objs), default=0.0), 2)
    cumulative_disk_ok = prof.free_disk_gb >= cumulative_disk_gb
    all_ok = all_ok and cumulative_disk_ok

    return {
        "runtime_profile": prof.to_dict(),
        "n_subjects": n_sub,
        "all_ok": all_ok,
        "cumulative_disk_gb": cumulative_disk_gb,
        "cumulative_disk_ok": cumulative_disk_ok,
        "recipient": r_est.to_dict(),
        "donors": donor_ests,
    }


def _check_preflight_or_raise(est: ResourceEstimate, *, skip_preflight: bool) -> None:
    if skip_preflight:
        return
    problems: list[str] = []
    if not est.vram_ok:
        problems.append(
            f"VRAM insufficient for {est.model_id}: needs ~{est.required_vram_gb:.1f} GB "
            f"({est.selected_precision}), available {est.available_vram_gb:.1f} GB "
            f"(recommended HF flavor: --flavor {est.recommended_hf_flavor})"
        )
    if not est.disk_ok:
        problems.append(
            f"Disk insufficient for {est.model_id}: peak ~{est.peak_disk_gb:.1f} GB "
            f"(shards {est.shards_disk_gb:.1f} GB + states/checkpoints {est.states_and_checkpoints_disk_gb:.1f} GB), "
            f"available {est.available_disk_gb:.1f} GB"
        )
    if problems:
        raise RuntimeError("Pre-flight resource check failed:\n  - " + "\n  - ".join(problems))


def _open_adapter(
    model_id: str,
    *,
    profile: RuntimeProfile,
    max_loaded_layers: int | None,
    orig_total_layers: int | None = None,
    n_subjects_for_preflight: int = 10_000,
    include_jepa_backward: bool = False,
    skip_preflight: bool = False,
    shard_parent_dir: Path | None = None,
    chat_mode: bool = False,
    system_prompt: str | None = None,
    prompt_prefix: str = "",
    local_files_only: bool = False,
    force_4bit: bool = False,
    include_full_model: bool = False,
    adapter_factory: AdapterFactory | None = None,
) -> tuple[HFModelAdapter, Path | None]:
    """Load an ``HFModelAdapter`` adapted to ``RuntimeProfile`` (with metadata probing & pre-flight checks)."""
    probed: dict[str, Any] = {}
    if adapter_factory is None or Path(model_id).is_dir():
        probed = probe_model_metadata(
            model_id,
            local_files_only=local_files_only,
            max_loaded_layers=None if include_full_model else max_loaded_layers,
        )
    eff_orig_layers = orig_total_layers or probed.get("orig_num_layers")
    is_prequant = bool(probed.get("is_prequantized", False))
    min_gpu_arch = probed.get("min_gpu_arch", "any")
    no_trunc = bool(probed.get("hidden_size_per_layer_input", 0) > 0 or probed.get("loop_num_passes", 1) > 1)
    eff_full = bool(include_full_model or max_loaded_layers is None or no_trunc)
    exact_shard_frac = None if eff_full else probed.get("early_exit_shard_frac")
    params_b = estimate_params_billions(model_id, total_weight_bytes=probed.get("total_weight_bytes"))

    if eff_full:
        layer_frac = 1.0
    elif eff_orig_layers and eff_orig_layers > 0:
        assert max_loaded_layers is not None
        layer_frac = min(1.0, float(max_loaded_layers) / float(eff_orig_layers))
    else:
        layer_frac = 0.35

    if adapter_factory is None:
        est = estimate_resource_requirements(
            model_id=model_id,
            profile=profile,
            n_subjects=n_subjects_for_preflight,
            hidden_size=int(probed.get("unfolded_hidden_size") or 4096),
            layer_frac=layer_frac,
            exact_shard_frac=exact_shard_frac,
            include_full_model=eff_full,
            include_jepa_backward=include_jepa_backward,
            total_weight_bytes=probed.get("total_weight_bytes"),
            local_weights_cached=bool(local_files_only or Path(model_id).exists()),
            force_4bit=force_4bit,
            is_prequantized=is_prequant,
            min_gpu_arch=min_gpu_arch,
        )
        _check_preflight_or_raise(est, skip_preflight=skip_preflight)

    load_kw = profile.model_load_kwargs(
        estimated_params_b=params_b,
        layer_frac=layer_frac,
        exact_shard_frac=exact_shard_frac,
        include_full_model=eff_full,
        include_jepa_backward=include_jepa_backward,
        force_4bit=force_4bit,
        is_prequantized=is_prequant,
    )
    temp_shard_dir: Path | None = None
    resolved_model_id = model_id
    try:
        if (
            adapter_factory is None
            and profile.use_partial_shard_download
            and max_loaded_layers is not None
            and not eff_full
            and not local_files_only
            and not Path(model_id).exists()
        ):
            parent = shard_parent_dir
            if parent is not None:
                parent.mkdir(parents=True, exist_ok=True)
            temp_shard_dir = Path(tempfile.mkdtemp(prefix="pk_shards_", dir=str(parent) if parent else None))
            resolved_model_id_p, _ = download_early_exit_shards(
                model_id,
                max_loaded_layers=max_loaded_layers,
                local_dir=temp_shard_dir,
                include_lm_head=False,
            )
            resolved_model_id = str(resolved_model_id_p)

        kwargs: dict[str, Any] = {
            **load_kw,
            "local_files_only": local_files_only,
            "max_loaded_layers": None if eff_full else max_loaded_layers,
            "chat_mode": chat_mode,
            "system_prompt": system_prompt,
            "prompt_prefix": prompt_prefix,
        }
        factory = adapter_factory or HFModelAdapter
        adapter = factory(resolved_model_id, **kwargs)
        return adapter, temp_shard_dir
    except Exception:
        if temp_shard_dir is not None and temp_shard_dir.exists():
            shutil.rmtree(temp_shard_dir, ignore_errors=True)
        raise


def _cleanup_adapter_and_cache(
    adapter: HFModelAdapter | None,
    *,
    temp_shard_dir: Path | None,
    profile: RuntimeProfile | None = None,
    model_id: str | None = None,
    hub_cache_dir: Path | None = None,
) -> None:
    """Unload model, remove ephemeral shard directories, and evict HF Hub cache ONLY on remote HF runs."""
    if adapter is not None:
        try:
            adapter.unload()
        except Exception:
            pass
    if temp_shard_dir is not None and temp_shard_dir.exists():
        shutil.rmtree(temp_shard_dir, ignore_errors=True)
    # Local HF cache is NEVER deleted; only remote HF server containers evict finished models
    if (
        profile is not None
        and profile.mode == "hf"
        and profile.evict_cache_after_donor
        and model_id
    ):
        evict_hf_model_cache(model_id, hub_cache_dir=hub_cache_dir)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _recipient_archive_matches(
    cached: StateArchive,
    *,
    cat_subjects: list[str],
    cal_subjects: list[str],
    cat_sha: str,
    prompt_fp: str,
    require_confidence: bool,
) -> bool:
    if cached.catalog_sha256 != cat_sha:
        return False
    if cached.subjects != cat_subjects or cached.cal_subjects != cal_subjects:
        return False
    if cached.metadata.get("prompt_fingerprint") != prompt_fp:
        return False
    if require_confidence and cached.confidence_scores is None:
        return False
    return True


def _donor_archive_matches(
    cached: StateArchive,
    *,
    cat_subjects: list[str],
    cal_subjects: list[str],
    cat_sha: str,
    donor_prompt_prefix: str,
) -> bool:
    if cached.catalog_sha256 != cat_sha:
        return False
    if cached.subjects != cat_subjects or cached.cal_subjects != cal_subjects:
        return False
    if cached.metadata.get("donor_prompt_prefix", "") != donor_prompt_prefix:
        return False
    return True


# ---------------------------------------------------------------------------
# Stage 1: Recipient Extraction (R_<Recip>_L<Lr>_<catalog>.npz)
# ---------------------------------------------------------------------------


def run_recipient_stage(
    cfg: PipelineConfig,
    store: ArtifactStore,
    *,
    profile: RuntimeProfile | None = None,
    adapter_factory: AdapterFactory | None = None,
    confidence_scorer: ConfidenceScorer | None = None,
    progress: PipelineProgress | None = None,
) -> dict[str, Any]:
    """Extract (or reuse) ``R_<Recip>_L<Lr>_<catalog>.npz`` with optional recipient confidence scores."""
    t0 = time.perf_counter()
    started_at = _utc_now_iso()
    prof = profile or RuntimeProfile.detect(mode=cfg.mode, staging_repo=cfg.staging_repo)
    _stage_input_file_if_hf(cfg.catalog_path, store, "catalogs")
    _stage_input_file_if_hf(cfg.calibration_path, store, "catalogs")
    _stage_input_file_if_hf(cfg.aliases_path, store, "catalogs")
    _stage_input_file_if_hf(cfg.exclude_subjects_path, store, "catalogs")
    _stage_input_file_if_hf(cfg.gate_prompts_path, store, "catalogs")
    _stage_input_file_if_hf(cfg.jepa_refine_path, store, "catalogs")

    cat, cal_subjects, cat_sha = _load_catalog_and_calibration(cfg, store)
    prompt_fp = cfg.prompt_fingerprint()
    need_conf = (confidence_scorer is not None) or (cfg.max_recipient_confidence is not None)
    scorer = confidence_scorer or (default_recipient_confidence_scorer if need_conf else None)

    layer_r = cfg.recipient_layer
    r_probe: dict[str, Any] | None = None
    # Pre-resolve default recipient layer from config.json when @LAYER was omitted so early-exit
    # shard pruning, pre-load PLE guards, and R_ cache reuse work without loading 100% of the model.
    if layer_r is None and (adapter_factory is None or Path(cfg.recipient_model).is_dir()):
        r_probe = probe_model_metadata(cfg.recipient_model, local_files_only=cfg.local_files_only)
        r_probe_layers = r_probe.get("orig_num_layers")
        if r_probe_layers is not None and int(r_probe_layers) >= 1:
            layer_r = default_recipient_layer(int(r_probe_layers))
            r_min_rec = int(r_probe.get("min_recommended_layer") or 1)
            if r_min_rec > layer_r:
                layer_r = min(int(r_probe_layers), r_min_rec)

    if layer_r is not None:
        rel_path = recipient_state_filename(cfg.recipient_model, layer_r, cfg.catalog_name)
        if store.exists(rel_path):
            cached = load_state_archive(store.get(rel_path))
            if _recipient_archive_matches(
                cached,
                cat_subjects=cat.subjects,
                cal_subjects=cal_subjects,
                cat_sha=cat_sha,
                prompt_fp=prompt_fp,
                require_confidence=need_conf,
            ):
                return {
                    "stage": "recipient",
                    "reused": True,
                    "rel_path": rel_path,
                    "recipient_key": recipient_key(cfg.recipient_model, layer_r),
                    "layer": layer_r,
                    "catalog_sha256": cat_sha,
                    "has_confidence_scores": cached.confidence_scores is not None,
                    "started_at": started_at,
                    "ended_at": _utc_now_iso(),
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                }

    # Pre-load PLE guard before downloading/loading a 35B+ model
    if adapter_factory is None and layer_r is not None:
        if r_probe is None:
            r_probe = probe_model_metadata(cfg.recipient_model, local_files_only=cfg.local_files_only)
        ple_ids = list(r_probe.get("ple_layer_ids") or [])
        if ple_ids:
            guard_injection_layer(
                int(layer_r),
                {
                    "ple_layer_ids": ple_ids,
                    "first_layer_after_ple": max(ple_ids) + 2,
                    "num_hidden_layers": int(r_probe.get("orig_num_layers") or 0),
                },
            )

    shard_base = _checkpoint_dir_for(store, "_shards")
    n_unique_extract = len(set(cat.subjects) | set(cal_subjects))
    adapter, tmp_shards = _open_adapter(
        cfg.recipient_model,
        profile=prof,
        max_loaded_layers=layer_r,
        n_subjects_for_preflight=n_unique_extract,
        skip_preflight=cfg.skip_preflight,
        shard_parent_dir=shard_base,
        chat_mode=cfg.chat_mode,
        system_prompt=cfg.system_prompt,
        prompt_prefix=cfg.effective_recipient_prefix(),
        local_files_only=cfg.local_files_only,
        force_4bit=cfg.force_4bit,
        include_full_model=need_conf,
        adapter_factory=adapter_factory,
    )
    try:
        orig_layers = int(getattr(adapter, "orig_num_layers", adapter.num_layers))
        resolved_layer = int(layer_r) if layer_r is not None else default_recipient_layer(orig_layers)
        # Validate PLE guard on architectures like Qwen4-35B-A3B
        if hasattr(adapter, "model") and hasattr(adapter.model, "config"):
            geo = hc_geometry(adapter.model)
            if geo.get("ple_layer_ids"):
                guard_injection_layer(resolved_layer, geo)

        rel_path = recipient_state_filename(cfg.recipient_model, resolved_layer, cfg.catalog_name)
        # Re-check cache after resolving default layer when recipient_layer was None
        if layer_r is None and store.exists(rel_path):
            cached = load_state_archive(store.get(rel_path))
            if _recipient_archive_matches(
                cached,
                cat_subjects=cat.subjects,
                cal_subjects=cal_subjects,
                cat_sha=cat_sha,
                prompt_fp=prompt_fp,
                require_confidence=need_conf,
            ):
                return {
                    "stage": "recipient",
                    "reused": True,
                    "rel_path": rel_path,
                    "recipient_key": recipient_key(cfg.recipient_model, resolved_layer),
                    "layer": resolved_layer,
                    "catalog_sha256": cat_sha,
                    "has_confidence_scores": cached.confidence_scores is not None,
                    "started_at": started_at,
                    "ended_at": _utc_now_iso(),
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                }

        bs = int(cfg.batch_size or prof.extraction_batch_size)
        chunk = int(cfg.chunk_size or prof.chunk_size)
        cal_sha = catalog_fingerprint(cal_subjects)[:8]
        prec_tag = "q4" if bool(getattr(adapter, "quantized", False) or cfg.force_4bit) else "fp"
        ckpt_tag = f"R_{model_slug(cfg.recipient_model)}_L{resolved_layer}_{cat_sha[:12]}_{cal_sha}_{prompt_fp[:8]}_{prec_tag}"
        ckpt_dir = _checkpoint_dir_for(store, ckpt_tag)

        cat_states, cal_states = _extract_cat_and_cal_dedup(
            adapter,
            cat.subjects,
            cal_subjects,
            resolved_layer,
            batch_size=bs,
            chunk_size=chunk,
            ckpt_dir=ckpt_dir,
            cat_tag="rcat",
            cal_tag="rcal",
            progress=progress,
        )
        if scorer is default_recipient_confidence_scorer:
            conf_scores = default_recipient_confidence_scorer(
                adapter, list(cat.subjects), batch_size=bs, progress=progress
            )
        elif scorer is not None:
            conf_scores = scorer(adapter, list(cat.subjects))
        else:
            conf_scores = None

        tmp_parent = _checkpoint_dir_for(store, "_tmp")
        tmp_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="pk_recip_out_", dir=str(tmp_parent)) as tmp_out:
            local_npz = Path(tmp_out) / Path(rel_path).name
            save_state_archive(
                local_npz,
                kind="recipient",
                model_id=cfg.recipient_model,
                layer=resolved_layer,
                subjects=cat.subjects,
                states=cat_states,
                cal_subjects=cal_subjects,
                cal_states=cal_states,
                catalog_sha256=cat_sha,
                confidence_scores=conf_scores,
                metadata={
                    "recipient_key": recipient_key(cfg.recipient_model, resolved_layer),
                    "catalog_name": cfg.catalog_name,
                    "num_layers": adapter.num_layers,
                    "orig_num_layers": orig_layers,
                    "chat_mode": bool(cfg.chat_mode),
                    "system_prompt": cfg.system_prompt or "",
                    "recipient_prompt_prefix": cfg.effective_recipient_prefix(),
                    "prompt_fingerprint": prompt_fp,
                    "aliases": dict(cat.aliases),
                },
            )
            store.put(local_npz, rel_path, message=f"Add recipient extraction {rel_path}")
            _write_meta_sidecar(
                store,
                rel_path,
                {
                    "kind": "recipient",
                    "model_id": cfg.recipient_model,
                    "layer": resolved_layer,
                    "catalog_sha256": cat_sha,
                    "cal_subjects_sha256": catalog_fingerprint(cal_subjects),
                    "prompt_fingerprint": prompt_fp,
                    "has_confidence_scores": conf_scores is not None,
                },
                tmp_dir=Path(tmp_out),
            )
            if conf_scores is not None:
                c_rel = recipient_confidence_filename(cfg.recipient_model, resolved_layer, cfg.catalog_name)
                c_local = _save_confidence_sidecar(
                    Path(tmp_out) / Path(c_rel).name,
                    subjects=cat.subjects,
                    confidence_scores=conf_scores,
                    catalog_sha256=cat_sha,
                    prompt_fingerprint=prompt_fp,
                )
                store.put(c_local, c_rel, message=f"Add recipient confidence sidecar {c_rel}")
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    finally:
        _cleanup_adapter_and_cache(
            adapter, temp_shard_dir=tmp_shards, profile=prof, model_id=cfg.recipient_model
        )

    return {
        "stage": "recipient",
        "reused": False,
        "rel_path": rel_path,
        "recipient_key": recipient_key(cfg.recipient_model, resolved_layer),
        "layer": resolved_layer,
        "orig_num_layers": orig_layers,
        "catalog_sha256": cat_sha,
        "n_subjects": len(cat.subjects),
        "n_cal_subjects": len(cal_subjects),
        "has_confidence_scores": conf_scores is not None,
        "started_at": started_at,
        "ended_at": _utc_now_iso(),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Stage 2 + 3: Per-Donor Extraction, Fitting, Optional Cayley-Stiefel & Single-Donor Bank
# ---------------------------------------------------------------------------


def run_donor_stage(
    cfg: PipelineConfig,
    donor_spec: tuple[str, int | None] | str,
    store: ArtifactStore,
    *,
    profile: RuntimeProfile | None = None,
    adapter_factory: AdapterFactory | None = None,
    progress: PipelineProgress | None = None,
) -> dict[str, Any]:
    """Extract/reuse ``D_<Donor>_L<Ld>_<catalog>.npz``, fit/refine map, and emit ``D_...-to-R_...npz``."""
    t0 = time.perf_counter()
    started_at = _utc_now_iso()
    prof = profile or RuntimeProfile.detect(mode=cfg.mode, staging_repo=cfg.staging_repo)
    donor_model, donor_layer_opt = parse_donor_spec(donor_spec) if isinstance(donor_spec, str) else donor_spec
    cat, cal_subjects, cat_sha = _load_catalog_and_calibration(cfg, store)

    if cfg.recipient_layer is None:
        raise ValueError("cfg.recipient_layer must be resolved before run_donor_stage (run recipient stage first)")
    r_rel = recipient_state_filename(cfg.recipient_model, cfg.recipient_layer, cfg.catalog_name)
    r_local_path = store.get(r_rel)
    # Defer loading full recipient catalog states until after donor + JEPA models are unloaded to avoid multi-GB RAM spikes
    recip_arch = load_state_archive(r_local_path, load_states=False)
    if recip_arch.catalog_sha256 != cat_sha or recip_arch.subjects != cat.subjects:
        raise ValueError(
            f"Recipient archive catalog mismatch: {recip_arch.catalog_sha256} != {cat_sha}"
        )
    if recip_arch.cal_subjects != cal_subjects:
        raise ValueError(
            "Recipient archive cal_subjects do not match current calibration subjects; re-run recipient stage."
        )
    expected_fp = cfg.prompt_fingerprint()
    if recip_arch.metadata.get("prompt_fingerprint") != expected_fp:
        raise ValueError(
            f"Recipient archive prompt_fingerprint mismatch: archive has "
            f"{recip_arch.metadata.get('prompt_fingerprint')!r}, current config has {expected_fp!r}. "
            "Match --chat / --system-prompt / --recipient-prompt-prefix or re-run the recipient stage."
        )

    r_orig_layers = int(
        recip_arch.metadata.get(
            "orig_num_layers",
            recip_arch.metadata.get("num_layers", max(cfg.recipient_layer, 1)),
        )
    )
    # Pre-resolve donor proportional layer from config.json when @LAYER was omitted so early-exit
    # shard pruning and donor cache reuse both work without loading 100% of a 70B+ donor!
    if donor_layer_opt is None and (adapter_factory is None or Path(donor_model).is_dir()):
        d_probe = probe_model_metadata(donor_model, local_files_only=cfg.local_files_only)
        d_probe_layers = d_probe.get("orig_num_layers")
        if d_probe_layers is not None and int(d_probe_layers) >= 1:
            donor_layer_opt = proportional_layer(cfg.recipient_layer, r_orig_layers, int(d_probe_layers))
            d_min_rec = int(d_probe.get("min_recommended_layer") or 1)
            if d_min_rec > donor_layer_opt:
                donor_layer_opt = min(int(d_probe_layers), d_min_rec)

    # 1. Reuse or extract raw donor archive D_<Donor>_L<Ld>_<catalog>.npz
    reused_donor = False
    donor_arch: StateArchive | None = None
    if donor_layer_opt is not None:
        d_rel = donor_state_filename(donor_model, donor_layer_opt, cfg.catalog_name)
        if store.exists(d_rel):
            cand = load_state_archive(store.get(d_rel))
            if _donor_archive_matches(
                cand,
                cat_subjects=cat.subjects,
                cal_subjects=cal_subjects,
                cat_sha=cat_sha,
                donor_prompt_prefix=cfg.donor_prompt_prefix,
            ):
                donor_arch = cand
                reused_donor = True

    if donor_arch is None:
        shard_base = _checkpoint_dir_for(store, "_shards")
        n_unique_extract = len(set(cat.subjects) | set(cal_subjects))
        adapter, tmp_shards = _open_adapter(
            donor_model,
            profile=prof,
            max_loaded_layers=donor_layer_opt,
            n_subjects_for_preflight=n_unique_extract,
            skip_preflight=cfg.skip_preflight,
            shard_parent_dir=shard_base,
            chat_mode=False,
            prompt_prefix=cfg.donor_prompt_prefix,
            local_files_only=cfg.local_files_only,
            force_4bit=cfg.force_4bit,
            include_full_model=False,
            adapter_factory=adapter_factory,
        )
        try:
            d_orig_layers = int(getattr(adapter, "orig_num_layers", adapter.num_layers))
            resolved_d_layer = (
                int(donor_layer_opt)
                if donor_layer_opt is not None
                else proportional_layer(cfg.recipient_layer, r_orig_layers, d_orig_layers)
            )
            d_rel = donor_state_filename(donor_model, resolved_d_layer, cfg.catalog_name)
            # Re-check cache after resolving proportional donor layer
            if donor_layer_opt is None and store.exists(d_rel):
                cand = load_state_archive(store.get(d_rel))
                if _donor_archive_matches(
                    cand,
                    cat_subjects=cat.subjects,
                    cal_subjects=cal_subjects,
                    cat_sha=cat_sha,
                    donor_prompt_prefix=cfg.donor_prompt_prefix,
                ):
                    donor_arch = cand
                    reused_donor = True

            if donor_arch is None:
                bs = int(cfg.batch_size or prof.extraction_batch_size)
                chunk = int(cfg.chunk_size or prof.chunk_size)
                d_pref_hash = hashlib.sha256(cfg.donor_prompt_prefix.encode("utf-8")).hexdigest()[:8]
                cal_sha = catalog_fingerprint(cal_subjects)[:8]
                d_prec_tag = "q4" if bool(getattr(adapter, "quantized", False) or cfg.force_4bit) else "fp"
                ckpt_tag = f"D_{model_slug(donor_model)}_L{resolved_d_layer}_{cat_sha[:12]}_{cal_sha}_{d_pref_hash}_{d_prec_tag}"
                ckpt_dir = _checkpoint_dir_for(store, ckpt_tag)
                d_cat, d_cal = _extract_cat_and_cal_dedup(
                    adapter,
                    cat.subjects,
                    cal_subjects,
                    resolved_d_layer,
                    batch_size=bs,
                    chunk_size=chunk,
                    ckpt_dir=ckpt_dir,
                    cat_tag="dcat",
                    cal_tag="dcal",
                    progress=progress,
                )
                d_extra_meta = {
                    "donor_key": donor_key(donor_model, resolved_d_layer),
                    "catalog_name": cfg.catalog_name,
                    "orig_num_layers": d_orig_layers,
                    "donor_prompt_prefix": cfg.donor_prompt_prefix,
                }
                tmp_parent = _checkpoint_dir_for(store, "_tmp")
                tmp_parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix="pk_donor_out_", dir=str(tmp_parent)) as tmp_out:
                    local_d_npz = Path(tmp_out) / Path(d_rel).name
                    save_state_archive(
                        local_d_npz,
                        kind="donor",
                        model_id=donor_model,
                        layer=resolved_d_layer,
                        subjects=cat.subjects,
                        states=d_cat,
                        cal_subjects=cal_subjects,
                        cal_states=d_cal,
                        catalog_sha256=cat_sha,
                        metadata=d_extra_meta,
                    )
                    store.put(local_d_npz, d_rel, message=f"Add reusable donor extraction {d_rel}")
                    _write_meta_sidecar(
                        store,
                        d_rel,
                        {
                            "kind": "donor",
                            "model_id": donor_model,
                            "layer": resolved_d_layer,
                            "catalog_sha256": cat_sha,
                            "cal_subjects_sha256": catalog_fingerprint(cal_subjects),
                            "donor_prompt_prefix": cfg.donor_prompt_prefix,
                        },
                        tmp_dir=Path(tmp_out),
                    )
                shutil.rmtree(ckpt_dir, ignore_errors=True)
                # Construct StateArchive directly from in-memory arrays rather than re-downloading/doubling RAM
                donor_arch = StateArchive(
                    kind="donor",
                    model_id=str(donor_model),
                    layer=int(resolved_d_layer),
                    subjects=list(cat.subjects),
                    states=d_cat,
                    cal_subjects=list(cal_subjects),
                    cal_states=d_cal,
                    catalog_sha256=str(cat_sha),
                    metadata={
                        "schema": 1,
                        "archive_kind": "donor",
                        "model_id": str(donor_model),
                        "layer": int(resolved_d_layer),
                        "catalog_sha256": str(cat_sha),
                        "n_subjects": len(cat.subjects),
                        "n_cal_subjects": len(cal_subjects),
                        "hidden_size": int(np.asarray(d_cat).shape[1]),
                        **d_extra_meta,
                    },
                )
                del d_cat, d_cal
        finally:
            _cleanup_adapter_and_cache(
                adapter, temp_shard_dir=tmp_shards, profile=prof, model_id=donor_model
            )

    assert donor_arch is not None
    if donor_arch.cal_subjects != recip_arch.cal_subjects:
        raise ValueError("Donor and recipient archives have misaligned cal_subjects order/content.")

    d_layer = donor_arch.layer
    r_layer = cfg.recipient_layer
    method = cfg.method_tag()

    # 2. Hold out a deterministic out-of-sample calibration slice (disjoint from both Procrustes SVD
    # and optional JEPA/teacher_kl pairs) so cal_norm_q95 reflects true OOS delta norms rather than
    # shrunk in-sample residuals (critical when N_cal / d_in < 3 on 8192-D frontier models).
    jepa_specs = _resolved_jepa_pairs(cfg, store)
    jepa_excl = {normalize_subject(str(spec["subject"])) for spec in (jepa_specs or [])}
    cal_fit_idx, cal_oos_idx = _select_oos_calibration_indices(
        recip_arch.cal_subjects,
        excluded_subjects=jepa_excl,
        seed=cfg.seed,
    )
    cal_oos_is_heldout = bool(len(cal_oos_idx) < len(recip_arch.cal_subjects))
    cal_oos_subjects = [recip_arch.cal_subjects[int(i)] for i in cal_oos_idx]

    # Fit closed-form ProcrustesMap on cal_fit_idx (using GPU SVD when available for 8192-D speed)
    svd_device = "cuda" if torch.cuda.is_available() else "cpu"
    km, fit_metrics = fit_subject_space_map(
        donor_arch.cal_states[cal_fit_idx],
        recip_arch.cal_states[cal_fit_idx],
        scale_mode=cfg.scale_mode,
        channel_standardize=cfg.channel_standardize,
        donor_channel_standardize=cfg.donor_channel_standardize,
        seed=cfg.seed,
        device=svd_device,
        metadata={
            "donor_model": donor_model,
            "donor_layer": d_layer,
            "recipient_model": cfg.recipient_model,
            "recipient_layer": r_layer,
            "catalog_sha256": cat_sha,
        },
    )

    cal_deltas = np.asarray(km.transform(donor_arch.cal_states[cal_oos_idx]), dtype=np.float32) - np.asarray(
        recip_arch.cal_states[cal_oos_idx], dtype=np.float32
    )
    cal_norms = np.linalg.norm(cal_deltas, axis=1)
    cal_norm_q95 = float(np.quantile(cal_norms, 0.95)) if len(cal_norms) >= 4 else None
    cal_q95_split = "heldout_oos" if cal_oos_is_heldout else "in_sample_small_cal"

    # 4. Save Bridge (B_D_...-to-R_...npz) and single-donor bank (banks/D_...-to-R_...npz)
    fit_fp = donor_fit_fingerprint(cfg, cal_subjects=cal_subjects, jepa_pairs=jepa_specs)
    b_rel = bridge_filename(donor_model, d_layer, cfg.recipient_model, r_layer, method)
    s_rel = single_donor_bank_filename(
        donor_model, d_layer, cfg.recipient_model, r_layer, method, cfg.single_donor_storage
    )
    bridge = Bridge(
        donor_model,
        cfg.recipient_model,
        d_layer,
        r_layer,
        km,
        metadata={
            "donor_key": donor_key(donor_model, d_layer),
            "recipient_key": recipient_key(cfg.recipient_model, r_layer),
            "method": method,
            "catalog_sha256": cat_sha,
            "chat_mode": bool(cfg.chat_mode),
            "system_prompt": cfg.system_prompt or "",
            "recipient_prompt_prefix": cfg.effective_recipient_prefix(),
            "prompt_fingerprint": cfg.prompt_fingerprint(),
            "donor_fit_fingerprint": fit_fp,
            "fit_metrics": fit_metrics,
            **({"cal_norm_q95": round(cal_norm_q95, 6), "cal_norm_q95_split": cal_q95_split} if cal_norm_q95 is not None else {}),
        },
    )
    with np.load(r_local_path, allow_pickle=False) as _r_npz:
        recip_states = np.asarray(_r_npz["states"], dtype=np.float32)
    bank = SubjectDeltaBank.build(
        cat.subjects,
        donor_arch.states,
        recip_states,
        km,
        recipient_layer=r_layer,
        storage=cfg.single_donor_storage,
        alpha=cfg.alpha,
        confidence_threshold=cfg.confidence_threshold,
        donor_model=donor_model,
        recipient_model=cfg.recipient_model,
        donor_layer=d_layer,
        metadata={
            "donor_key": donor_key(donor_model, d_layer),
            "recipient_key": recipient_key(cfg.recipient_model, r_layer),
            "method": method,
            "catalog_name": cfg.catalog_name,
            "catalog_sha256": cat_sha,
            "chat_mode": bool(cfg.chat_mode),
            "system_prompt": cfg.system_prompt or "",
            "recipient_prompt_prefix": cfg.effective_recipient_prefix(),
            "prompt_fingerprint": cfg.prompt_fingerprint(),
            "donor_fit_fingerprint": fit_fp,
            "fit_metrics": fit_metrics,
            **({"cal_norm_q95": round(cal_norm_q95, 6), "cal_norm_q95_split": cal_q95_split} if cal_norm_q95 is not None else {}),
        },
    )
    del recip_states
    if cat.aliases:
        bank = bank.with_aliases(cat.aliases)

    tmp_parent = _checkpoint_dir_for(store, "_tmp")
    tmp_parent.mkdir(parents=True, exist_ok=True)
    cd_rel = cal_deltas_filename(donor_model, d_layer, cfg.recipient_model, r_layer, method)
    with tempfile.TemporaryDirectory(prefix="pk_export_", dir=str(tmp_parent)) as tmp_dir:
        tmp_p = Path(tmp_dir)
        b_local = bridge.save(tmp_p / Path(b_rel).name)
        s_local = bank.save(tmp_p / Path(s_rel).name)
        store.put(b_local, b_rel, message=f"Add bridge {b_rel}")
        store.put(s_local, s_rel, message=f"Add single-donor bank {s_rel}")
        _write_meta_sidecar(
            store,
            s_rel,
            {
                "kind": "single_donor_bank",
                "donor_model": donor_model,
                "donor_layer": d_layer,
                "recipient_model": cfg.recipient_model,
                "recipient_layer": r_layer,
                "method": method,
                "catalog_sha256": cat_sha,
                "prompt_fingerprint": cfg.prompt_fingerprint(),
                "donor_fit_fingerprint": fit_fp,
            },
            tmp_dir=tmp_p,
        )
        if len(cal_deltas) >= 4:
            cd_local = _save_cal_deltas_sidecar(
                tmp_p / Path(cd_rel).name,
                cal_subjects=cal_oos_subjects,
                cal_deltas=cal_deltas,
                catalog_sha256=cat_sha,
                prompt_fingerprint=cfg.prompt_fingerprint(),
            )
            store.put(cd_local, cd_rel, message=f"Add compact calibration deltas {cd_rel}")

    return {
        "stage": "donor",
        "donor_model": donor_model,
        "donor_layer": d_layer,
        "donor_key": donor_key(donor_model, d_layer),
        "recipient_key": recipient_key(cfg.recipient_model, r_layer),
        "reused_donor_states": reused_donor,
        "donor_archive_rel_path": donor_state_filename(donor_model, d_layer, cfg.catalog_name),
        "bridge_rel_path": b_rel,
        "bank_rel_path": s_rel,
        "method": method,
        "fit_metrics": fit_metrics,
        "started_at": started_at,
        "ended_at": _utc_now_iso(),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Stage 4: Auto-Discovery, Strict Provenance Validation, Merge & Recipient-Gap Pruning
# ---------------------------------------------------------------------------


def discover_matching_banks(
    store: ArtifactStore,
    recipient_model: str,
    recipient_layer: int,
    *,
    catalog_sha256: str | None = None,
    method: str | None = None,
    prompt_fingerprint: str | None = None,
    verify_metadata: bool = True,
) -> list[dict[str, Any]]:
    """Auto-discover all single-donor ``D_*-to-R_<Recip>_L<Lr>_*.npz`` banks compatible with this recipient.

    Set ``verify_metadata=False`` for fast filename-only listing on remote HF staging repos
    without downloading large ``.npz`` files.
    """
    target_rkey = recipient_key(recipient_model, recipient_layer)
    norm_method = normalize_method_tag(method) if method is not None else None
    matches: list[dict[str, Any]] = []
    for rel in store.list("banks/"):
        parsed = parse_bank_filename(rel)
        if parsed is None or parsed["kind"] != "single_donor":
            continue
        if parsed["recipient_key"] != target_rkey:
            continue
        if norm_method is not None and normalize_method_tag(parsed["method"]) != norm_method:
            continue
        if not verify_metadata:
            matches.append(
                {
                    "rel_path": rel,
                    "donor_key": parsed["donor_key"],
                    "recipient_key": target_rkey,
                    "method": parsed["method"],
                    "storage": parsed["storage"],
                    "verified": False,
                }
            )
            continue
        bank = SubjectDeltaBank.load(store.get(rel))
        meta = bank.metadata
        if bank.recipient_model != recipient_model or int(bank.recipient_layer) != int(recipient_layer):
            continue
        if catalog_sha256 is not None and meta.get("catalog_sha256") != catalog_sha256:
            continue
        if prompt_fingerprint is not None and meta.get("prompt_fingerprint") != prompt_fingerprint:
            continue
        matches.append(
            {
                "rel_path": rel,
                "donor_key": meta.get("donor_key", parsed["donor_key"]),
                "donor_model": bank.donor_model,
                "donor_layer": bank.donor_layer,
                "recipient_key": target_rkey,
                "method": normalize_method_tag(str(meta.get("method", parsed["method"]))),
                "storage": bank.storage,
                "n_entities": len(bank.subjects),
                "catalog_sha256": meta.get("catalog_sha256"),
                "prompt_fingerprint": meta.get("prompt_fingerprint"),
                "verified": True,
            }
        )
    return matches


def _select_oos_calibration_indices(
    cal_subjects: Sequence[str],
    *,
    excluded_subjects: set[str] | None = None,
    seed: int = 42,
    oos_frac: float = 0.10,
    max_oos: int = 1000,
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Deterministically split calibration indices into ``(fit_idx, oos_idx)``.

    Guarantees:
      - Identical split across all donors sharing ``cal_subjects`` and ``seed``.
      - ``oos_idx`` never overlaps ``fit_idx`` or ``excluded_subjects`` (e.g. JEPA/teacher_kl pairs),
        preventing in-sample residual shrinkage when estimating ``cal_norm_q95`` in high-D models.
      - For very small synthetic calibration sets (``< 12`` subjects or ``< 4`` eligible OOS rows),
        falls back gracefully to returning all indices as both ``fit_idx`` and ``oos_idx``.
    """
    n = len(cal_subjects)
    all_idx = np.arange(n, dtype=np.intp)
    if n < 12:
        return all_idx, all_idx
    excl = {normalize_subject(s) for s in (excluded_subjects or set())}
    eligible = np.array(
        [i for i, s in enumerate(cal_subjects) if normalize_subject(s) not in excl],
        dtype=np.intp,
    )
    if len(eligible) < 4:
        return all_idx, all_idx
    target_oos = min(int(max_oos), max(4, int(round(oos_frac * n))))
    n_oos = min(target_oos, len(eligible), max(0, n - 8))
    if n_oos < 4:
        return all_idx, all_idx
    rng = np.random.default_rng(int(seed) + 104729)
    perm_elig = rng.permutation(eligible)
    oos_idx = np.sort(perm_elig[:n_oos])
    oos_mask = np.zeros(n, dtype=bool)
    oos_mask[oos_idx] = True
    fit_idx = np.flatnonzero(~oos_mask).astype(np.intp)
    return fit_idx, oos_idx


def _compute_merged_calibration_q95(
    banks: Sequence[SubjectDeltaBank],
    selected_rels: Sequence[str],
    store: ArtifactStore,
    r_arch: StateArchive | None,
    *,
    catalog_name: str,
    merge_mode: MergeMode,
    quantile: float = 0.95,
    ref_cat_sha: str | None = None,
    ref_prompt_fp: str | None = None,
    r_rel: str | None = None,
) -> tuple[float | None, str | None]:
    """Compute exact R12 quantile norm cap on merged calibration delta vectors (matching distill.py).

    Prefers lightweight ``bridges/CD_...npz`` sidecars so CPU merge never downloads multi-GB
    raw ``D_...npz`` / ``R_...npz`` state archives. Falls back to ``D_`` + ``B_`` (with
    ``load_states=False``) only when sidecars are absent, and finally to scalar ``cal_norm_q95``.
    """
    q = float(quantile)

    def _merge_cal_deltas_and_quantile(cal_delta_list: list[NDArray[np.float32]]) -> float:
        if merge_mode == "norm_matched":
            rms_list = [float(np.sqrt(np.mean(np.sum(cd.astype(np.float64) ** 2, axis=1)))) for cd in cal_delta_list]
            target_rms = float(np.mean(rms_list))
            scaled = [cd * (target_rms / max(r, 1e-8)) for cd, r in zip(cal_delta_list, rms_list)]
            merged_cal = np.mean(np.stack(scaled, axis=0), axis=0)
        else:
            stacked = np.stack([cd.astype(np.float64) for cd in cal_delta_list], axis=0)  # (K, N, D)
            merged_cal = np.mean(stacked, axis=0)
            if merge_mode == "agreement":
                k_donors = stacked.shape[0]
                norms = np.linalg.norm(stacked, axis=2, keepdims=True)
                unit = stacked / np.maximum(norms, 1e-12)
                sum_sq = np.sum(np.sum(unit, axis=0) ** 2, axis=1)
                mean_cos = (sum_sq - k_donors) / float(k_donors * (k_donors - 1))
                agree = np.clip(0.5 * (mean_cos + 1.0), 0.0, 1.0)
                merged_cal = merged_cal * agree[:, None]
        return float(np.quantile(np.linalg.norm(merged_cal, axis=1), q))

    if len(banks) >= 2:
        # Fast path: compact int8 cal_deltas sidecars (avoids downloading multi-GB D_ & R_ archives!)
        sidecar_deltas: list[NDArray[np.float32]] = []
        sidecar_ok = True
        cal_sha_ref: str | None = None
        for rel, b in zip(selected_rels, banks):
            if b.donor_layer is None or not b.donor_model:
                sidecar_ok = False
                break
            parsed = parse_bank_filename(rel)
            b_method = normalize_method_tag(str(b.metadata.get("method") or (parsed["method"] if parsed else "procrustes")))
            cd_rel = cal_deltas_filename(b.donor_model, int(b.donor_layer), b.recipient_model, int(b.recipient_layer), b_method)
            if not store.exists(cd_rel):
                sidecar_ok = False
                break
            cd_arr, cd_meta = _load_cal_deltas_sidecar(store.get(cd_rel))
            if cd_arr.shape[0] < 4:
                sidecar_ok = False
                break
            if ref_cat_sha is not None and cd_meta.get("catalog_sha256") != ref_cat_sha:
                sidecar_ok = False
                break
            if ref_prompt_fp is not None and cd_meta.get("prompt_fingerprint") != ref_prompt_fp:
                sidecar_ok = False
                break
            this_cal_sha = cd_meta.get("cal_subjects_sha256")
            if cal_sha_ref is None:
                cal_sha_ref = this_cal_sha
            elif this_cal_sha != cal_sha_ref:
                sidecar_ok = False
                break
            sidecar_deltas.append(cd_arr)
        if sidecar_ok and len(sidecar_deltas) == len(banks):
            src_tag = "merged_calibration_q95" if abs(q - 0.95) < 1e-6 else "merged_calibration_quantile"
            return _merge_cal_deltas_and_quantile(sidecar_deltas), src_tag

        # Legacy fallback when compact CD_ sidecars do not exist: load cal_states ONLY (load_states=False)
        eff_r_arch = r_arch
        if eff_r_arch is None and r_rel is not None and store.exists(r_rel):
            cand_r = load_state_archive(store.get(r_rel), load_states=False)
            cat_ok = (ref_cat_sha is None) or (cand_r.catalog_sha256 == ref_cat_sha)
            fp_ok = (ref_prompt_fp is None) or (cand_r.metadata.get("prompt_fingerprint") == ref_prompt_fp)
            if cat_ok and fp_ok:
                eff_r_arch = cand_r
        if eff_r_arch is not None:
            cal_delta_list: list[NDArray[np.float32]] = []
            ok = True
            for rel, b in zip(selected_rels, banks):
                if b.donor_layer is None or not b.donor_model:
                    ok = False
                    break
                parsed = parse_bank_filename(rel)
                b_method = normalize_method_tag(str(b.metadata.get("method") or (parsed["method"] if parsed else "procrustes")))
                d_rel = donor_state_filename(b.donor_model, int(b.donor_layer), catalog_name)
                b_rel = bridge_filename(b.donor_model, int(b.donor_layer), b.recipient_model, int(b.recipient_layer), b_method)
                if not (store.exists(d_rel) and store.exists(b_rel)):
                    ok = False
                    break
                d_arch = load_state_archive(store.get(d_rel), load_states=False)
                if d_arch.cal_subjects != eff_r_arch.cal_subjects or d_arch.cal_states.shape[0] < 4:
                    ok = False
                    break
                br = Bridge.load(store.get(b_rel))
                cd = np.asarray(br.key_map.transform(d_arch.cal_states), dtype=np.float32) - np.asarray(
                    eff_r_arch.cal_states, dtype=np.float32
                )
                cal_delta_list.append(cd)
            if ok and len(cal_delta_list) == len(banks):
                src_tag = "merged_calibration_q95" if abs(q - 0.95) < 1e-6 else "merged_calibration_quantile"
                return _merge_cal_deltas_and_quantile(cal_delta_list), src_tag

    if abs(q - 0.95) < 1e-6:
        cal_caps = [float(b.metadata["cal_norm_q95"]) for b in banks if b.metadata.get("cal_norm_q95") is not None]
        if len(cal_caps) == len(banks) and cal_caps:
            return float(np.mean(cal_caps)), "calibration_q95"
    return None, None


def _apply_recipient_gap_and_clip(
    bank: SubjectDeltaBank,
    *,
    confidence_by_subject: Mapping[str, float] | None,
    max_recipient_confidence: float | None,
    clip_quantile: float | None,
    cal_norm_cap: float | None,
    cal_norm_source: str | None = None,
    storage: StorageFormat,
) -> tuple[SubjectDeltaBank, dict[str, Any]]:
    """Apply Stage-3 recipient-gap pruning (drop confidently known entities) and R12 norm clipping."""
    deltas = np.asarray(bank.all_deltas(), dtype=np.float32).copy()
    subjects = list(bank.subjects)
    pruned_confident = 0

    if max_recipient_confidence is not None:
        if confidence_by_subject is None:
            raise ValueError(
                "max_recipient_confidence was requested, but recipient archive has no confidence_scores. "
                "Re-run the recipient stage with --max-recipient-confidence (or a confidence_scorer) first."
            )
        keep_idx = []
        for idx, subj in enumerate(subjects):
            conf = confidence_by_subject.get(subj)
            if conf is not None and float(conf) >= float(max_recipient_confidence):
                pruned_confident += 1
                continue
            keep_idx.append(idx)
        if not keep_idx:
            raise ValueError(
                f"Recipient-gap filter (max_recipient_confidence={max_recipient_confidence}) pruned all entities."
            )
        subjects = [subjects[i] for i in keep_idx]
        deltas = deltas[keep_idx]

    clip_info: dict[str, Any] = {"clip_quantile": clip_quantile, "clipped_count": 0, "source": None}
    if clip_quantile is not None and len(subjects) >= 4:
        norms = np.linalg.norm(deltas, axis=1)
        if cal_norm_cap is not None and cal_norm_cap > 0.0 and (
            cal_norm_source in ("merged_calibration_q95", "merged_calibration_quantile")
            or abs(float(clip_quantile) - 0.95) < 1e-6
        ):
            cap = float(cal_norm_cap)
            clip_info["source"] = cal_norm_source or "calibration_q95"
        else:
            cap = float(np.quantile(norms, float(clip_quantile)))
            clip_info["source"] = "target_quantile"
        over = norms > cap
        clip_info["norm_cap"] = round(cap, 6)
        if cap > 0.0 and np.any(over):
            deltas[over] *= (cap / norms[over])[:, None]
            clip_info["clipped_count"] = int(over.sum())

    new_meta = dict(bank.metadata)
    gap_info = {
        "max_recipient_confidence": max_recipient_confidence,
        "input_entities": len(bank.subjects),
        "kept_entities": len(subjects),
        "pruned_confident_entities": pruned_confident,
    }
    new_meta["recipient_gap_pruning"] = gap_info
    new_meta["norm_clipping"] = clip_info

    rebuilt = SubjectDeltaBank.from_deltas(
        subjects,
        deltas,
        recipient_layer=bank.recipient_layer,
        storage=storage,
        alpha=bank.alpha,
        confidence_threshold=bank.confidence_threshold,
        donor_model=bank.donor_model,
        recipient_model=bank.recipient_model,
        donor_layer=bank.donor_layer,
        metadata=new_meta,
    )
    if bank.aliases:
        rebuilt = rebuilt.with_aliases(bank.aliases)
    return rebuilt, {"recipient_gap_pruning": gap_info, "norm_clipping": clip_info}


def format_merged_bank_markdown(
    *,
    merged_rel_path: str,
    merged_bank: SubjectDeltaBank,
    source_banks: Sequence[SubjectDeltaBank],
    source_rel_paths: Sequence[str],
    cfg: PipelineConfig,
    resolved_method: str,
    mix_hash: str,
    effective_cat_name: str,
    post_info: Mapping[str, Any],
    created_utc: str | None = None,
) -> str:
    """Render a clean, human-readable Markdown sidecar listing the donors, recipe, and provenance in a merged bank."""
    ts = created_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta = merged_bank.metadata
    bank_name = Path(merged_rel_path).name
    r_model = merged_bank.recipient_model or cfg.recipient_model
    r_layer = int(merged_bank.recipient_layer)
    chat_mode = bool(source_banks[0].metadata.get("chat_mode", cfg.chat_mode)) if source_banks else bool(cfg.chat_mode)
    prompt_fp = meta.get("prompt_fingerprint") or cfg.prompt_fingerprint()
    cat_sha = meta.get("catalog_sha256") or ""

    lines: list[str] = [
        f"# Plato's Key Bank — `{r_model}` (Layer {r_layer})",
        "",
        f"- **Bank file:** `{bank_name}`",
        f"- **Mix hash:** `{mix_hash}` ({len(source_banks)} donor{'s' if len(source_banks) != 1 else ''})",
        f"- **Recipient:** `{r_model}` @ `L{r_layer}`",
        f"- **Method:** `{resolved_method}` | **Storage:** `{merged_bank.storage}` | **Entities:** `{len(merged_bank.subjects):,}`",
        f"- **Injection defaults:** `alpha={merged_bank.alpha}`, `confidence_threshold={merged_bank.confidence_threshold}`",
        f"- **Prompt mode:** `chat_mode={chat_mode}`, `prompt_fingerprint={prompt_fp}`",
        f"- **Catalog:** `{effective_cat_name}` (`catalog_sha256={cat_sha}`)",
        f"- **Created (UTC):** `{ts}`",
        "",
        "## Donors in This Mix",
        "",
        "| # | Donor Model | Layer | Method | Source Bank | Fit R² | JEPA Drift |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for idx, (b, rel) in enumerate(zip(source_banks, source_rel_paths), start=1):
        fm = b.metadata.get("fit_metrics") if isinstance(b.metadata.get("fit_metrics"), Mapping) else {}
        r2_val = fm.get("r2") if isinstance(fm, Mapping) else None
        r2_str = f"{float(r2_val):.4f}" if isinstance(r2_val, (int, float)) else "-"
        jepa_m = b.metadata.get("jepa_refinement") if isinstance(b.metadata.get("jepa_refinement"), Mapping) else {}
        drift_val = jepa_m.get("drift") if isinstance(jepa_m, Mapping) else None
        drift_str = f"{float(drift_val):.4f}" if isinstance(drift_val, (int, float)) else "-"
        b_method = str(b.metadata.get("method") or resolved_method)
        d_layer_str = f"L{b.donor_layer}" if b.donor_layer is not None else "-"
        lines.append(
            f"| {idx} | `{b.donor_model}` | {d_layer_str} | `{b_method}` | `{Path(rel).name}` | {r2_str} | {drift_str} |"
        )

    lines.extend(["", "## Merge & Pruning Recipe", ""])
    lines.append(f"- **Merge mode:** `{cfg.merge_mode}`")
    cons = meta.get("consensus_pruning")
    if isinstance(cons, Mapping):
        lines.append(
            f"- **Consensus pruning:** `min_agreement={cons.get('min_agreement')}` "
            f"(kept `{cons.get('kept_entities')}` / `{cons.get('input_entities')}`, "
            f"pruned `{cons.get('pruned_entities')}`)"
        )
    else:
        lines.append(f"- **Consensus pruning:** `min_agreement={cfg.min_agreement}` (not applied)")
    gap = post_info.get("recipient_gap_pruning") if isinstance(post_info, Mapping) else None
    if isinstance(gap, Mapping):
        lines.append(
            f"- **Recipient-gap pruning:** `max_recipient_confidence={gap.get('max_recipient_confidence')}` "
            f"(kept `{gap.get('kept_entities')}` / `{gap.get('input_entities')}`, "
            f"pruned `{gap.get('pruned_confident_entities')}`)"
        )
    clip = post_info.get("norm_clipping") if isinstance(post_info, Mapping) else None
    if isinstance(clip, Mapping):
        lines.append(
            f"- **Norm clipping:** `clip_quantile={clip.get('clip_quantile')}`, "
            f"`source={clip.get('source')}`, `norm_cap={clip.get('norm_cap')}`, "
            f"`clipped_count={clip.get('clipped_count')}`"
        )

    gate_name = Path(gate_filename(r_model, r_layer)).name
    chat_flag = " --chat" if chat_mode else ""
    lines.extend(
        [
            "",
            "## Quick Serve Command",
            "",
            "```bash",
            f"platos-key serve --model {r_model} --bank {bank_name} --inhook-gate {gate_name}{chat_flag}",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def run_merge_stage(
    cfg: PipelineConfig,
    store: ArtifactStore,
    *,
    bank_paths: Sequence[str] | None = None,
    method: str | None = None,
    tag: str | None = None,
    prompt_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Merge verified single-donor ``D_*-to-R_<Recip>_L<Lr>`` banks into ``banks/R_<Recip>_L<Lr>_<method>_<storage>_<mix6>.npz`` + ``.md``."""
    t0 = time.perf_counter()
    started_at = _utc_now_iso()
    if cfg.recipient_layer is None:
        raise ValueError("cfg.recipient_layer is required for merge stage")
    r_layer = int(cfg.recipient_layer)
    cat_sha = None
    if cfg.catalog_path is not None:
        cat_subjects = _load_catalog_and_calibration(cfg, store)[0].subjects
        cat_sha = catalog_fingerprint(cat_subjects)

    norm_method_filter = normalize_method_tag(method) if method is not None else None
    if bank_paths is None:
        discovered = discover_matching_banks(
            store,
            cfg.recipient_model,
            r_layer,
            catalog_sha256=cat_sha,
            method=norm_method_filter,
            prompt_fingerprint=prompt_fingerprint,
        )
        selected_rels = [d["rel_path"] for d in discovered]
    else:
        selected_rels = list(bank_paths)

    if not selected_rels:
        raise ValueError(
            f"No matching single-donor banks found for {recipient_key(cfg.recipient_model, r_layer)}"
        )

    banks = [SubjectDeltaBank.load(store.get(rel)) for rel in selected_rels]

    # Strict cross-bank provenance check (catalog_sha256, prompt_fingerprint, recipient, duplicate donors)
    ref_cat_sha = cat_sha if cat_sha is not None else banks[0].metadata.get("catalog_sha256")
    ref_prompt_fp = prompt_fingerprint if prompt_fingerprint is not None else banks[0].metadata.get("prompt_fingerprint")
    seen_donors: dict[str, str] = {}
    methods_seen: set[str] = set()
    for rel, b in zip(selected_rels, banks):
        if b.recipient_model != cfg.recipient_model or int(b.recipient_layer) != r_layer:
            raise ValueError(
                f"Recipient mismatch in {rel}: expected {cfg.recipient_model}@L{r_layer}, "
                f"got {b.recipient_model}@L{b.recipient_layer}"
            )
        b_cat_sha = b.metadata.get("catalog_sha256")
        if ref_cat_sha is not None and b_cat_sha != ref_cat_sha:
            raise ValueError(
                f"catalog_sha256 mismatch in {rel}: expected {ref_cat_sha}, got {b_cat_sha}"
            )
        b_prompt_fp = b.metadata.get("prompt_fingerprint")
        if ref_prompt_fp != b_prompt_fp:
            raise ValueError(
                f"prompt_fingerprint mismatch in {rel}: expected {ref_prompt_fp}, got {b_prompt_fp}"
            )
        parsed = parse_bank_filename(rel)
        dkey = str(b.metadata.get("donor_key") or (parsed["donor_key"] if parsed else f"{b.donor_model}@L{b.donor_layer}"))
        if dkey in seen_donors:
            raise ValueError(
                f"Duplicate donor {dkey!r} found across {seen_donors[dkey]!r} and {rel!r}. "
                "Pass --method (e.g. teacher_kl / procrustes) or explicit --bank paths to avoid self-merging."
            )
        seen_donors[dkey] = rel
        b_method = normalize_method_tag(
            str(b.metadata.get("method") or (parsed["method"] if parsed else cfg.method_tag()))
        )
        methods_seen.add(b_method)

    if norm_method_filter is not None:
        resolved_method = norm_method_filter
    elif len(methods_seen) == 1:
        resolved_method = next(iter(methods_seen))
    else:
        resolved_method = "mixed"

    # Infer catalog_name from bank metadata when standalone merge omits --catalog / --catalog-name
    inferred_cat_name = banks[0].metadata.get("catalog_name")
    effective_cat_name = (
        str(inferred_cat_name)
        if (cfg.catalog_path is None and cfg.catalog_name == "catalog" and inferred_cat_name)
        else cfg.catalog_name
    )

    # Load recipient confidence scores lazily: prefer compact C_ sidecar, fall back to R_ with load_states=False
    conf_map: dict[str, float] | None = None
    r_arch: StateArchive | None = None
    r_rel = recipient_state_filename(cfg.recipient_model, r_layer, effective_cat_name)
    if cfg.max_recipient_confidence is not None:
        c_rel = recipient_confidence_filename(cfg.recipient_model, r_layer, effective_cat_name)
        if store.exists(c_rel):
            cand_c, c_meta = _load_confidence_sidecar(store.get(c_rel))
            cat_ok = (ref_cat_sha is None) or (c_meta.get("catalog_sha256") == ref_cat_sha)
            fp_ok = (ref_prompt_fp is None) or (c_meta.get("prompt_fingerprint") == ref_prompt_fp)
            if cat_ok and fp_ok:
                conf_map = cand_c
        if conf_map is None and store.exists(r_rel):
            cand_r = load_state_archive(store.get(r_rel), load_states=False)
            cat_ok = (ref_cat_sha is None) or (cand_r.catalog_sha256 == ref_cat_sha)
            fp_ok = (ref_prompt_fp is None) or (cand_r.metadata.get("prompt_fingerprint") == ref_prompt_fp)
            if cat_ok and fp_ok:
                r_arch = cand_r
                if cand_r.confidence_scores is not None:
                    conf_map = {s: float(u) for s, u in zip(cand_r.subjects, cand_r.confidence_scores)}

    source_donor_keys = [str(b.metadata.get("donor_key", b.donor_model)) for b in banks]
    merged_meta = {
        "recipient_key": recipient_key(cfg.recipient_model, r_layer),
        "source_banks": list(selected_rels),
        "source_donor_keys": source_donor_keys,
        "catalog_sha256": ref_cat_sha,
        "prompt_fingerprint": ref_prompt_fp,
        "method": resolved_method,
    }

    intermediate_storage: StorageFormat = (
        "fp32" if (cfg.max_recipient_confidence is not None or cfg.clip_quantile is not None) else cfg.merged_storage
    )
    if len(banks) == 1:
        single = banks[0]
        merged = SubjectDeltaBank.from_deltas(
            single.subjects,
            np.asarray(single.all_deltas(), dtype=np.float32),
            recipient_layer=single.recipient_layer,
            storage=intermediate_storage,
            alpha=single.alpha,
            confidence_threshold=single.confidence_threshold,
            donor_model=single.donor_model,
            recipient_model=single.recipient_model,
            donor_layer=single.donor_layer,
            metadata={**dict(single.metadata), **merged_meta},
        )
        if single.aliases:
            merged = merged.with_aliases(single.aliases)
    else:
        merged = SubjectDeltaBank.merge(
            banks,
            mode=cfg.merge_mode,
            min_agreement=cfg.min_agreement,
            storage=intermediate_storage,
            metadata=merged_meta,
        )

    merged_cal_cap, cal_cap_source = _compute_merged_calibration_q95(
        banks,
        selected_rels,
        store,
        r_arch,
        catalog_name=effective_cat_name,
        merge_mode=cfg.merge_mode,
        quantile=float(cfg.clip_quantile) if cfg.clip_quantile is not None else 0.95,
        ref_cat_sha=ref_cat_sha,
        ref_prompt_fp=ref_prompt_fp,
        r_rel=r_rel,
    )

    merged, post_info = _apply_recipient_gap_and_clip(
        merged,
        confidence_by_subject=conf_map,
        max_recipient_confidence=cfg.max_recipient_confidence,
        clip_quantile=cfg.clip_quantile,
        cal_norm_cap=merged_cal_cap,
        cal_norm_source=cal_cap_source,
        storage=cfg.merged_storage,
    )

    mix_hash = donor_mix_hash(source_donor_keys)
    m_rel = merged_bank_filename(
        cfg.recipient_model,
        r_layer,
        donor_keys=source_donor_keys,
        method=resolved_method,
        storage=cfg.merged_storage,
        tag=tag,
    )
    md_rel = merged_bank_markdown_filename(m_rel)
    merged.metadata["mix_hash"] = mix_hash
    merged.metadata["markdown_rel_path"] = md_rel
    md_content = format_merged_bank_markdown(
        merged_rel_path=m_rel,
        merged_bank=merged,
        source_banks=banks,
        source_rel_paths=selected_rels,
        cfg=cfg,
        resolved_method=resolved_method,
        mix_hash=mix_hash,
        effective_cat_name=effective_cat_name,
        post_info=post_info,
    )
    tmp_parent = _checkpoint_dir_for(store, "_tmp")
    tmp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pk_merge_", dir=str(tmp_parent)) as tmp_dir:
        tmp_p = Path(tmp_dir)
        m_local = merged.save(tmp_p / Path(m_rel).name)
        md_local = tmp_p / Path(md_rel).name
        md_local.write_text(md_content, encoding="utf-8")
        store.put(m_local, m_rel, message=f"Add merged bank {m_rel}")
        store.put(md_local, md_rel, message=f"Add merged bank sidecar {md_rel}")

    return {
        "stage": "merge",
        "merged_rel_path": m_rel,
        "markdown_rel_path": md_rel,
        "mix_hash": mix_hash,
        "recipient_key": recipient_key(cfg.recipient_model, r_layer),
        "method": resolved_method,
        "n_donors": len(banks),
        "source_banks": list(selected_rels),
        "final_entities": len(merged.subjects),
        "storage": merged.storage,
        **post_info,
        "started_at": started_at,
        "ended_at": _utc_now_iso(),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def run_gate_stage(
    cfg: PipelineConfig,
    store: ArtifactStore,
    *,
    profile: RuntimeProfile | None = None,
    adapter_factory: AdapterFactory | None = None,
) -> dict[str, Any]:
    """Fit (or reuse) the recipient's true 1-pass ``InHookUncertaintyGate`` at ``gates/G_R_<Recip>_L<L>_inhook.npz``."""
    t0 = time.perf_counter()
    started_at = _utc_now_iso()
    if cfg.recipient_layer is None:
        raise ValueError("cfg.recipient_layer is required for gate stage (e.g. --recipient MODEL@LAYER)")
    r_layer = int(cfg.recipient_layer)
    prof = profile or RuntimeProfile.detect(mode=cfg.mode, staging_repo=cfg.staging_repo)
    _stage_input_file_if_hf(cfg.gate_prompts_path, store, "catalogs")
    _stage_input_file_if_hf(cfg.jepa_refine_path, store, "catalogs")

    prompts, subjects, gate_sha = _load_gate_prompts(cfg, store)
    prompt_fp = cfg.prompt_fingerprint()
    g_rel = gate_filename(cfg.recipient_model, r_layer)

    if store.exists(g_rel):
        cached_gate = InHookUncertaintyGate.load(store.get(g_rel))
        cached_lam = cached_gate.metadata.get("ridge_lambda")
        expected_lam = max(float(cfg.gate_ridge_lambda), 1e-6)
        lam_ok = (cached_lam is not None) and abs(float(cached_lam) - expected_lam) < 1e-6
        if (
            cached_gate.layer == r_layer
            and cached_gate.metadata.get("prompt_fingerprint") == prompt_fp
            and cached_gate.metadata.get("gate_prompts_sha256") == gate_sha
            and lam_ok
        ):
            return {
                "stage": "gate",
                "reused": True,
                "gate_rel_path": g_rel,
                "recipient_key": recipient_key(cfg.recipient_model, r_layer),
                "layer": r_layer,
                "n_prompts": len(prompts),
                "started_at": started_at,
                "ended_at": _utc_now_iso(),
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }

    if adapter_factory is None:
        r_probe = probe_model_metadata(cfg.recipient_model, local_files_only=cfg.local_files_only)
        ple_ids = list(r_probe.get("ple_layer_ids") or [])
        if ple_ids:
            guard_injection_layer(
                r_layer,
                {
                    "ple_layer_ids": ple_ids,
                    "first_layer_after_ple": max(ple_ids) + 2,
                    "num_hidden_layers": int(r_probe.get("orig_num_layers") or 0),
                },
            )

    adapter, tmp_shards = _open_adapter(
        cfg.recipient_model,
        profile=prof,
        max_loaded_layers=None,
        n_subjects_for_preflight=len(prompts),
        skip_preflight=cfg.skip_preflight,
        shard_parent_dir=_checkpoint_dir_for(store, "_shards"),
        chat_mode=cfg.chat_mode,
        system_prompt=cfg.system_prompt,
        prompt_prefix=cfg.effective_recipient_prefix(),
        local_files_only=cfg.local_files_only,
        force_4bit=cfg.force_4bit,
        include_full_model=True,
        adapter_factory=adapter_factory,
    )
    try:
        if hasattr(adapter, "model") and hasattr(adapter.model, "config"):
            geo = hc_geometry(adapter.model)
            if geo.get("ple_layer_ids"):
                guard_injection_layer(r_layer, geo)
        bs = min(64, int(cfg.batch_size or prof.extraction_batch_size))
        gate = fit_inhook_uncertainty_gate(
            adapter,
            prompts,
            subjects,
            layer=r_layer,
            ridge_lambda=cfg.gate_ridge_lambda,
            batch_size=bs,
        )
        gate.metadata.update(
            {
                "recipient_model": cfg.recipient_model,
                "recipient_layer": r_layer,
                "recipient_key": recipient_key(cfg.recipient_model, r_layer),
                "chat_mode": bool(cfg.chat_mode),
                "system_prompt": cfg.system_prompt or "",
                "recipient_prompt_prefix": cfg.effective_recipient_prefix(),
                "prompt_fingerprint": prompt_fp,
                "gate_prompts_sha256": gate_sha,
                "n_prompts": len(prompts),
            }
        )
        tmp_parent = _checkpoint_dir_for(store, "_tmp")
        tmp_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="pk_gate_out_", dir=str(tmp_parent)) as tmp_out:
            g_local = gate.save(Path(tmp_out) / Path(g_rel).name)
            store.put(g_local, g_rel, message=f"Add 1-pass uncertainty gate {g_rel}")
            _write_meta_sidecar(
                store,
                g_rel,
                {
                    "kind": "gate",
                    "recipient_model": cfg.recipient_model,
                    "layer": r_layer,
                    "prompt_fingerprint": prompt_fp,
                    "gate_prompts_sha256": gate_sha,
                    "ridge_lambda": max(float(cfg.gate_ridge_lambda), 1e-6),
                },
                tmp_dir=Path(tmp_out),
            )
    finally:
        _cleanup_adapter_and_cache(
            adapter, temp_shard_dir=tmp_shards, profile=prof, model_id=cfg.recipient_model
        )

    return {
        "stage": "gate",
        "reused": False,
        "gate_rel_path": g_rel,
        "recipient_key": recipient_key(cfg.recipient_model, r_layer),
        "layer": r_layer,
        "n_prompts": len(prompts),
        "started_at": started_at,
        "ended_at": _utc_now_iso(),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def run_pipeline(
    cfg: PipelineConfig,
    store: ArtifactStore,
    *,
    stage: Literal["all", "recipient", "donor", "merge", "gate"] = "all",
    profile: RuntimeProfile | None = None,
    adapter_factory: AdapterFactory | None = None,
    confidence_scorer: ConfidenceScorer | None = None,
    progress: PipelineProgress | None = None,
    progress_stream: TextIO | None = None,
) -> dict[str, Any]:
    """Run the full adaptive pipeline or a single stage (``recipient`` / ``donor`` / ``merge`` / ``gate``)."""
    prof = profile or RuntimeProfile.detect(mode=cfg.mode, staging_repo=cfg.staging_repo)
    report: dict[str, Any] = {"runtime_profile": prof.to_dict(), "donors": []}

    has_gate_source = bool(
        cfg.gate_prompts_path is not None or cfg.jepa_refine_path is not None or cfg.jepa_refine_pairs
    )
    will_run_gate = stage == "gate"
    if stage == "all" and has_gate_source:
        try:
            _load_gate_prompts(cfg, store)
            will_run_gate = True
        except ValueError:
            will_run_gate = False

    n_steps = (
        (1 if stage in ("all", "recipient") else 0)
        + (len(cfg.donors) if stage in ("all", "donor") else 0)
        + (1 if stage in ("all", "merge") else 0)
        + (1 if will_run_gate else 0)
    )
    prog = progress or PipelineProgress(total_steps=max(1, n_steps), stream=progress_stream)

    if stage in ("all", "recipient"):
        r_lbl = f"{cfg.recipient_model}@L{cfg.recipient_layer}" if cfg.recipient_layer is not None else cfg.recipient_model
        prog.start_step("recipient", detail=r_lbl)
        r_out = run_recipient_stage(
            cfg,
            store,
            profile=prof,
            adapter_factory=adapter_factory,
            confidence_scorer=confidence_scorer,
            progress=prog,
        )
        cfg.recipient_layer = int(r_out["layer"])
        report["recipient"] = r_out
        prog.finish_step("recipient", note="reused" if r_out.get("reused") else f"L{r_out['layer']}")

    if stage in ("all", "donor"):
        total_d = len(cfg.donors)
        for d_idx, d_spec in enumerate(cfg.donors, start=1):
            d_label = (
                f"{d_spec[0]}@L{d_spec[1]}"
                if isinstance(d_spec, tuple) and d_spec[1] is not None
                else str(d_spec[0] if isinstance(d_spec, tuple) else d_spec)
            )
            prog.start_step(f"donor {d_idx}/{total_d}", detail=d_label)
            d_out = run_donor_stage(
                cfg, d_spec, store, profile=prof, adapter_factory=adapter_factory, progress=prog
            )
            report["donors"].append(d_out)
            prog.finish_step(
                f"donor {d_idx}/{total_d}",
                note="reused states" if d_out.get("reused_donor_states") else f"L{d_out['donor_layer']}",
            )

    if stage in ("all", "merge"):
        prog.start_step("merge", detail=f"{cfg.recipient_model}@L{cfg.recipient_layer}")
        merge_method = (
            cfg.method_tag()
            if ((stage == "all" and cfg.donors) or cfg.jepa_refine_pairs or cfg.jepa_refine_path is not None)
            else None
        )
        merge_pfp = (
            cfg.prompt_fingerprint()
            if (stage == "all" or cfg.chat_mode or cfg.system_prompt or cfg.recipient_prompt_prefix is not None)
            else None
        )
        report["merge"] = run_merge_stage(cfg, store, method=merge_method, prompt_fingerprint=merge_pfp)
        prog.finish_step("merge", note=f"{report['merge']['final_entities']} entities")

    if will_run_gate:
        prog.start_step("gate", detail=f"{cfg.recipient_model}@L{cfg.recipient_layer}")
        report["gate"] = run_gate_stage(cfg, store, profile=prof, adapter_factory=adapter_factory)
        prog.finish_step("gate", note="reused" if report["gate"].get("reused") else f"{report['gate']['n_prompts']} prompts")

    return report


# ---------------------------------------------------------------------------
# Hugging Face Jobs Fan-Out Command Generator
# ---------------------------------------------------------------------------


def _recommend_hf_flavor(model_id: str, *, include_full_model: bool = False) -> str:
    """Return a valid Hugging Face ``JobHardware`` flavor (``a100-large``, ``h200``, ``a100x4``)."""
    params_b = estimate_params_billions(model_id)
    eff = params_b if include_full_model else params_b * 0.35
    if eff <= 20.0:
        return "a100-large"
    if eff <= 55.0:
        return "h200"
    return "a100x4"


def build_hf_job_commands(
    cfg: PipelineConfig,
    *,
    image: str = DEFAULT_HF_CUDA_IMAGE,
    package_spec: str = DEFAULT_HF_PACKAGE_SPEC,
    catalog_repo_file: str | None = None,
) -> list[dict[str, Any]]:
    """Generate portable, valid ``hf jobs run`` commands to fan out large-model stages on Hugging Face.

    Uses Python 3.12+ container defaults, valid ``JobHardware`` flavors (``a100-large``, ``h200``,
    ``a100x4``, ``cpu-upgrade``), and staged catalog names fetched automatically via ``HFStagingStore``.
    Never embeds local filesystem paths or secret tokens.
    """
    if cfg.recipient_layer is None:
        raise ValueError(
            "cfg.recipient_layer must be set (e.g. --recipient MODEL@LAYER) before generating HF Jobs fan-out commands."
        )
    staging = cfg.staging_repo or "<your-hf-user>/platos-key-staging"
    cat_arg = catalog_repo_file or (cfg.catalog_path.name if cfg.catalog_path else f"{catalog_slug(cfg.catalog_name)}.tsv")
    recip_spec = f"{cfg.recipient_model}@{cfg.recipient_layer}"
    common = [
        "--mode", "hf",
        "--recipient", recip_spec,
        "--catalog", cat_arg,
        "--catalog-name", cfg.catalog_name,
        "--staging-repo", staging,
        "--scale-mode", cfg.scale_mode,
        "--alpha", str(cfg.alpha),
        "--single-storage", cfg.single_donor_storage,
        "--storage", cfg.merged_storage,
        "--merge-mode", cfg.merge_mode,
    ]
    if cfg.staging_repo_type != "dataset":
        common.extend(["--staging-repo-type", cfg.staging_repo_type])
    if cfg.confidence_threshold is not None:
        common.extend(["--confidence-threshold", str(cfg.confidence_threshold)])
    if cfg.calibration_path is not None:
        common.extend(["--calibration-subjects", cfg.calibration_path.name])
    if cfg.aliases_path is not None:
        common.extend(["--aliases", cfg.aliases_path.name])
    if cfg.exclude_subjects_path is not None:
        common.extend(["--exclude-subjects", cfg.exclude_subjects_path.name])
    if cfg.curate_catalog:
        common.append("--curate")
    if cfg.chat_mode:
        common.append("--chat")
    if cfg.system_prompt:
        common.extend(["--system-prompt", cfg.system_prompt])
    if cfg.recipient_prompt_prefix is not None:
        common.extend(["--recipient-prompt-prefix", cfg.recipient_prompt_prefix])
    if cfg.donor_prompt_prefix != DEFAULT_COMPLETION_PREFIX:
        common.extend(["--donor-prompt-prefix", cfg.donor_prompt_prefix])
    if cfg.clip_quantile is not None:
        common.extend(["--clip-quantile", str(cfg.clip_quantile)])
    if cfg.force_4bit:
        common.append("--load-in-4bit")
    if cfg.max_recipient_confidence is not None:
        common.extend(["--max-recipient-confidence", str(cfg.max_recipient_confidence)])
    if cfg.batch_size is not None:
        common.extend(["--batch-size", str(cfg.batch_size)])
    if cfg.chunk_size is not None:
        common.extend(["--chunk-size", str(cfg.chunk_size)])
    if cfg.seed != 0:
        common.extend(["--seed", str(cfg.seed)])
    if cfg.skip_preflight:
        common.append("--skip-preflight")
    if abs(float(cfg.jepa_alpha) - float(cfg.alpha)) > 1e-9 or bool(cfg.jepa_refine_pairs or cfg.jepa_refine_path):
        common.extend(["--jepa-alpha", str(cfg.jepa_alpha)])

    # Forward --jepa-refine & JEPA hyperparams to BOTH Stage 1 and Stage 2
    has_jepa = bool(cfg.jepa_refine_pairs or cfg.jepa_refine_path)
    jepa_arg_name = cfg.jepa_refine_path.name if cfg.jepa_refine_path is not None else ("jepa_notes.jsonl" if has_jepa else None)
    if jepa_arg_name is not None:
        common.extend(
            [
                "--jepa-refine", jepa_arg_name,
                "--jepa-objective", cfg.jepa_objective,
                "--jepa-epochs", str(cfg.jepa_epochs),
                "--jepa-lr", str(cfg.jepa_lr),
            ]
        )

    def _wrap(flavor: str, pk_args: list[str], *, include_bitsandbytes: bool = True) -> str:
        return _wrap_hf_shell_command(
            flavor,
            pk_args,
            image=image,
            include_bitsandbytes=include_bitsandbytes,
            package_spec=package_spec,
        )

    jobs: list[dict[str, Any]] = []
    # Stage 1: Recipient extraction (full model if confidence scoring or packed-PLE/looped;
    # probe local cache/dir only so hf-cmd stays instant and never blocks on gated/offline repos)
    r_meta = probe_model_metadata(cfg.recipient_model, local_files_only=True)
    r_no_trunc = bool(r_meta.get("hidden_size_per_layer_input", 0) > 0 or r_meta.get("loop_num_passes", 1) > 1)
    r_flavor = _recommend_hf_flavor(
        cfg.recipient_model, include_full_model=bool(cfg.max_recipient_confidence is not None or r_no_trunc)
    )
    jobs.append(
        {
            "stage": "recipient",
            "target": recip_spec,
            "flavor": r_flavor,
            "command": _wrap(r_flavor, ["pipeline", "run", "--stage", "recipient", *common]),
        }
    )

    # Stage 2: Independent per-donor jobs (JEPA refinement loads full recipient inside donor stage)
    flavor_rank = {"a100-large": 0, "h200": 1, "a100x4": 2}
    recip_full_flavor = _recommend_hf_flavor(cfg.recipient_model, include_full_model=True) if has_jepa else "a100-large"

    for d_model, d_layer in cfg.donors:
        d_spec = f"{d_model}@{d_layer}" if d_layer is not None else d_model
        d_meta = probe_model_metadata(d_model, local_files_only=True)
        d_no_trunc = bool(d_meta.get("hidden_size_per_layer_input", 0) > 0 or d_meta.get("loop_num_passes", 1) > 1)
        d_needs_full = bool(d_no_trunc or (d_layer is None and d_meta.get("orig_num_layers") is None))
        d_only_flavor = _recommend_hf_flavor(d_model, include_full_model=d_needs_full)
        d_flavor = (
            d_only_flavor
            if flavor_rank[d_only_flavor] >= flavor_rank[recip_full_flavor]
            else recip_full_flavor
        )
        d_args = ["pipeline", "run", "--stage", "donor", "--donor", d_spec, *common]
        jobs.append(
            {
                "stage": "donor",
                "target": d_spec,
                "flavor": d_flavor,
                "command": _wrap(d_flavor, d_args),
            }
        )

    # Stage 4: Lightweight CPU merge
    merge_method = normalize_method_tag(cfg.jepa_objective) if has_jepa else "procrustes"
    merge_args = [
        "pipeline", "merge",
        "--recipient", recip_spec,
        "--catalog", cat_arg,
        "--catalog-name", cfg.catalog_name,
        "--staging-repo", staging,
        "--method", merge_method,
        "--prompt-fingerprint", cfg.prompt_fingerprint(),
        "--merge-mode", cfg.merge_mode,
        "--storage", cfg.merged_storage,
    ]
    if cfg.staging_repo_type != "dataset":
        merge_args.extend(["--staging-repo-type", cfg.staging_repo_type])
    if cfg.curate_catalog:
        merge_args.append("--curate")
    if cfg.exclude_subjects_path is not None:
        merge_args.extend(["--exclude-subjects", cfg.exclude_subjects_path.name])
    if cfg.min_agreement is not None:
        merge_args.extend(["--min-agreement", str(cfg.min_agreement)])
    if cfg.max_recipient_confidence is not None:
        merge_args.extend(["--max-recipient-confidence", str(cfg.max_recipient_confidence)])
    if cfg.clip_quantile is not None:
        merge_args.extend(["--clip-quantile", str(cfg.clip_quantile)])
    jobs.append(
        {
            "stage": "merge",
            "target": recip_spec,
            "flavor": "cpu-upgrade",
            "command": _wrap("cpu-upgrade", merge_args, include_bitsandbytes=False),
        }
    )

    # Optional Stage 5: 1-pass InHookUncertaintyGate calibration (G_R_<Recip>_L<Lr>_inhook.npz)
    if cfg.gate_prompts_path is not None or has_jepa:
        g_flavor = _recommend_hf_flavor(cfg.recipient_model, include_full_model=True)
        g_args = ["pipeline", "run", "--stage", "gate", "--gate-ridge-lambda", str(cfg.gate_ridge_lambda), *common]
        if cfg.gate_prompts_path is not None:
            g_args.extend(["--gate-prompts", cfg.gate_prompts_path.name])
        jobs.append(
            {
                "stage": "gate",
                "target": recip_spec,
                "flavor": g_flavor,
                "command": _wrap(g_flavor, g_args),
            }
        )
    return jobs
