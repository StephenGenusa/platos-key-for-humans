"""Donor-absent, relation-free SubjectDeltaBank (R7 / R8).

Stores one compact additive hidden-state delta per subject at a single recipient
layer (e.g., Qwen2.5-7B L8 mapped from Mistral-7B-v0.1 L9):

    delta(S) = key_map.transform(donor_state(S)) - recipient_state(S)

At serving time the donor model is absent. The recipient runs unsteered first;
only when a prompt's subject is in the bank and the recipient's own first-token
probability falls below ``confidence_threshold`` (label-free gating, default
``tau = 0.50``) does the bank inject ``alpha * delta(S)`` additively at the last
subject token of ``recipient_layer`` (``patch_mode="add"``, ``patch_span="last"``).

Storage formats validated in R8 (``benchmarks/imprint_subject_robustness_r8.json``):
  - ``"int8"`` (recommended default): per-row symmetric int8 + float32 scale
    (``hidden_size + 4`` bytes/subject; ``3.5 KiB``/subject for 3584-D, 99.5%
    retention of fp32).
  - ``"fp16"``: half-precision vectors (``2 * hidden_size`` bytes/subject).
  - ``"fp32"``: full-precision vectors (``4 * hidden_size`` bytes/subject).
  - ``"pca_fp16"``: low-rank PCA coordinates in float16 plus a shared basis
    fitted strictly on training deltas (``2 * rank`` bytes/subject; ``1 KiB``
    at ``rank = 512`` keeps 89.7% of fp32).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from tqdm import tqdm

from platos_key.maps import KeyMap, _npz_path
from platos_key.matcher import (
    DEFAULT_COMMON_STOPWORDS,
    ContextGateMode,
    ContextGatedMatcher,
    SubjectMatch,
    SubjectMatcher,
    is_abstention,
    is_qualified_symbol,
)
from platos_key.model import HFModelAdapter

StorageFormat = Literal["int8", "int4", "fp16", "fp32", "pca_fp16"]
GateMode = Literal["first_token_prob", "prefill_delta_ratio", "nll_or_refusal", "inhook_probe", "none"]
AlphaSchedule = Literal["fixed", "power", "linear", "sigmoid"]
PatchSpan = Literal["last", "all"]
MergeMode = Literal["mean", "norm_matched", "post_norm_matched", "agreement"]
ServeMentionPolicy = Literal["last", "first", "longest", "all"]
_VALID_STORAGE: tuple[str, ...] = ("int8", "int4", "fp16", "fp32", "pca_fp16")
_INT4_GROUP_SIZE: int = 64
_VALID_GATES: tuple[str, ...] = ("first_token_prob", "prefill_delta_ratio", "nll_or_refusal", "inhook_probe", "none")
_VALID_ALPHA_SCHEDULES: tuple[str, ...] = ("fixed", "power", "linear", "sigmoid")
_VALID_PATCH_SPANS: tuple[str, ...] = ("last", "all")
_VALID_MERGES: tuple[str, ...] = ("mean", "norm_matched", "post_norm_matched", "agreement")
_UNSET: Any = object()


def _scheduled_alpha(
    prob: float,
    base_alpha: float,
    schedule: AlphaSchedule,
    *,
    gamma: float = 0.5,
    midpoint: float = 0.5,
) -> float:
    """Compute per-prompt injection strength from unsteered ``first_token_prob``."""
    if schedule == "fixed":
        return float(base_alpha)
    u = float(np.clip(1.0 - float(prob), 0.0, 1.0))
    if schedule == "linear":
        return float(base_alpha * u)
    if schedule == "power":
        return float(base_alpha * (u ** float(gamma)))
    if schedule == "sigmoid":
        x = float(np.clip(8.0 * (float(midpoint) - float(prob)), -30.0, 30.0))
        return float(base_alpha / (1.0 + np.exp(-x)))
    raise ValueError(f"Unknown alpha_schedule {schedule!r}; expected one of {_VALID_ALPHA_SCHEDULES}.")


def normalize_subject(subject: str) -> str:
    """Collapse internal whitespace so lookup and span matching stay consistent."""
    return " ".join(subject.split())


def extract_subject_states(
    adapter: HFModelAdapter,
    subjects: Sequence[str],
    layers: Sequence[int],
    *,
    template: str = "{s}",
    batch_size: int = 32,
    show_progress: bool = True,
) -> dict[int, NDArray[np.float32]]:
    """Extract relation-free last-subject-token states for ``subjects`` in a neutral template.

    Parameters
    ----------
    adapter:
        Frozen model adapter (configured with any desired ``prompt_prefix``, e.g.,
        ``DEFAULT_COMPLETION_PREFIX`` to decouple attention sinks).
    subjects:
        Subject strings to read in order.
    layers:
        1-indexed transformer layers to capture.
    template:
        Neutral reading context containing ``{s}`` (default ``"{s}"``).
    """
    layer_list = [int(l) for l in layers]
    if not layer_list:
        raise ValueError("layers must be non-empty.")
    norm_subjects = [normalize_subject(s) for s in subjects]
    n = len(norm_subjects)
    out = {l: np.zeros((n, adapter.hidden_size), dtype=np.float32) for l in layer_list}
    if n == 0:
        return out

    prompts = [template.format(s=s) for s in norm_subjects]
    starts = range(0, n, batch_size)
    if show_progress and n > batch_size:
        starts = tqdm(starts, desc=f"subject states ({adapter.model_id.split('/')[-1]})")
    for start in starts:
        end = min(start + batch_size, n)
        res = adapter.run_batch(
            prompts[start:end],
            norm_subjects[start:end],
            max_new_tokens=0,
            extract_layers=layer_list,
        )
        for i, r in enumerate(res):
            assert r.keys is not None
            for l in layer_list:
                out[l][start + i] = r.keys[l]
    return out


@dataclass(frozen=True)
class InHookUncertaintyGate:
    """Lightweight ridge probe predicting answer-token confidence directly inside the ``L_b`` hook (R22b).

    Enables true 1-pass confidence-gated serving (eliminating the baseline forward pass):
    ``p1_hat = clip(h_last @ w_last + h_subj @ w_subj + bias, 0, 1)``.
    """

    w_last: NDArray[np.float32]
    w_subj: NDArray[np.float32]
    bias: float
    layer: int
    hidden_size: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.w_last.shape != (self.hidden_size,) or self.w_subj.shape != (self.hidden_size,):
            raise ValueError(
                f"Expected w_last/w_subj shape ({self.hidden_size},), "
                f"got {self.w_last.shape} and {self.w_subj.shape}"
            )
        if self.layer < 1:
            raise ValueError(f"layer must be >= 1, got {self.layer}")

    @classmethod
    def fit(
        cls,
        h_last: ArrayLike,
        h_subj: ArrayLike,
        target_p1: ArrayLike,
        *,
        layer: int,
        ridge_lambda: float = 1e3,
        metadata: dict[str, Any] | None = None,
    ) -> InHookUncertaintyGate:
        """Fit closed-form ridge regression on paired ``(h_last, h_subj) -> first_token_prob``."""
        hl = np.asarray(h_last, dtype=np.float64)
        hs = np.asarray(h_subj, dtype=np.float64)
        y = np.asarray(target_p1, dtype=np.float64).reshape(-1)
        if hl.ndim != 2 or hs.ndim != 2 or hl.shape != hs.shape or hl.shape[0] != y.shape[0]:
            raise ValueError(f"Shape mismatch: h_last={hl.shape}, h_subj={hs.shape}, target_p1={y.shape}")
        if hl.shape[0] < 2:
            raise ValueError("Need at least 2 calibration prompts to fit InHookUncertaintyGate.")
        d = int(hl.shape[1])
        X = np.concatenate([hl, hs], axis=1)
        mu_x = X.mean(axis=0)
        mu_y = float(y.mean())
        Xc = X - mu_x[None, :]
        yc = y - mu_y
        lam = max(float(ridge_lambda), 1e-6)
        n, p = Xc.shape
        if n < p:
            # Dual ridge solve: w = Xc.T @ (Xc @ Xc.T + lam * I)^-1 @ yc
            K = Xc @ Xc.T + lam * np.eye(n, dtype=np.float64)
            w = Xc.T @ np.linalg.solve(K, yc)
        else:
            A = Xc.T @ Xc + lam * np.eye(p, dtype=np.float64)
            w = np.linalg.solve(A, Xc.T @ yc)
        bias = float(mu_y - float(mu_x @ w))
        meta_out = {"ridge_lambda": lam, "n_fit": int(n), **(metadata or {})}
        return cls(
            w_last=w[:d].astype(np.float32),
            w_subj=w[d:].astype(np.float32),
            bias=bias,
            layer=int(layer),
            hidden_size=d,
            metadata=meta_out,
        )

    def predict_p1(self, h_last: ArrayLike, h_subj: ArrayLike) -> NDArray[np.float32]:
        """Predict clipped first-token confidence in ``[0, 1]``."""
        hl = np.asarray(h_last, dtype=np.float32)
        hs = np.asarray(h_subj, dtype=np.float32)
        raw = hl @ self.w_last + hs @ self.w_subj + float(self.bias)
        return np.clip(raw, 0.0, 1.0).astype(np.float32)

    def save(self, path: str | Path) -> Path:
        p = _npz_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            gate_kind=np.array("inhook_uncertainty_gate"),
            w_last=self.w_last,
            w_subj=self.w_subj,
            bias=np.array(self.bias, dtype=np.float64),
            layer=np.array(self.layer, dtype=np.int64),
            hidden_size=np.array(self.hidden_size, dtype=np.int64),
            metadata=np.array(json.dumps(self.metadata)),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> InHookUncertaintyGate:
        with np.load(path, allow_pickle=False) as d:
            return cls(
                w_last=np.asarray(d["w_last"], dtype=np.float32),
                w_subj=np.asarray(d["w_subj"], dtype=np.float32),
                bias=float(d["bias"]),
                layer=int(d["layer"]),
                hidden_size=int(d["hidden_size"]),
                metadata=json.loads(str(d["metadata"])),
            )


def fit_inhook_uncertainty_gate(
    recipient: HFModelAdapter,
    prompts: Sequence[str],
    subjects: Sequence[str],
    *,
    layer: int,
    ridge_lambda: float = 1e3,
    batch_size: int = 32,
) -> InHookUncertaintyGate:
    """Calibrate a 1-pass :class:`InHookUncertaintyGate` on ``recipient`` from ``(prompts, subjects)``."""
    if len(prompts) != len(subjects) or len(prompts) < 2:
        raise ValueError("prompts and subjects must have equal length >= 2.")
    n = len(prompts)
    d = recipient.hidden_size
    h_last = np.zeros((n, d), dtype=np.float32)
    h_subj = np.zeros((n, d), dtype=np.float32)
    p1 = np.zeros(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        ch_p = list(prompts[start:end])
        ch_s = [normalize_subject(s) for s in subjects[start:end]]
        res_last = recipient.run_batch(
            ch_p, [p[-1:] or " " for p in ch_p], max_new_tokens=1, extract_layers=[layer], position="last"
        )
        res_subj = recipient.run_batch(
            ch_p, ch_s, max_new_tokens=0, extract_layers=[layer], position="subject"
        )
        for i, (rl, rs) in enumerate(zip(res_last, res_subj, strict=True)):
            assert rl.keys is not None and rs.keys is not None
            h_last[start + i] = rl.keys[layer]
            h_subj[start + i] = rs.keys[layer]
            p1[start + i] = float(rl.first_token_prob) if rl.first_token_prob is not None else 0.0
    return InHookUncertaintyGate.fit(
        h_last,
        h_subj,
        p1,
        layer=layer,
        ridge_lambda=ridge_lambda,
        metadata={"recipient_model": recipient.model_id},
    )


@dataclass(frozen=True)
class SubjectServeResult:
    """Outcome of serving one prompt with a ``SubjectDeltaBank`` (donor absent)."""

    prompt: str
    subject: str
    before: str
    after: str
    first_token_prob: float
    in_bank: bool
    injected: bool
    alpha: float
    layer: int
    matched_span: str | None = None
    mean_nll: float | None = None
    gate_score: float | None = None


def _encode_deltas(
    deltas: NDArray[np.float32],
    storage: StorageFormat,
    *,
    pca_components: ArrayLike | None = None,
    pca_mean: ArrayLike | None = None,
) -> tuple[
    NDArray[Any],
    NDArray[np.float32] | None,
    NDArray[np.float32] | None,
    NDArray[np.float32] | None,
]:
    if storage not in _VALID_STORAGE:
        raise ValueError(f"Unsupported storage format {storage!r}; expected one of {_VALID_STORAGE}.")
    arr = np.asarray(deltas, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D deltas array, got shape {arr.shape}")

    if storage == "fp32":
        return arr.astype(np.float32, copy=True), None, None, None
    if storage == "fp16":
        return arr.astype(np.float16), None, None, None
    if storage == "int8":
        max_abs = np.max(np.abs(arr), axis=1)
        scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.rint(arr / scales[:, None]), -127.0, 127.0).astype(np.int8)
        return q, scales, None, None
    if storage == "int4":
        n, d = arr.shape
        pad = (_INT4_GROUP_SIZE - (d % _INT4_GROUP_SIZE)) % _INT4_GROUP_SIZE
        x = np.pad(arr, ((0, 0), (0, pad))) if pad else arr
        n_groups = x.shape[1] // _INT4_GROUP_SIZE
        xg = x.reshape(n, n_groups, _INT4_GROUP_SIZE)
        max_abs = np.max(np.abs(xg), axis=-1)
        scales_raw = np.where(max_abs > 0.0, max_abs / 7.0, 1.0).astype(np.float16)
        scales = np.where(scales_raw > 0.0, scales_raw, np.float16(1.0)).astype(np.float16)
        q = np.clip(np.rint(xg / scales.astype(np.float32)[:, :, None]), -7.0, 7.0).astype(np.int16)
        u = (q + 8).astype(np.uint8).reshape(n, -1)
        packed = ((u[:, 1::2] << 4) | u[:, 0::2]).astype(np.uint8)
        return packed, scales, None, None

    # storage == "pca_fp16"
    if pca_components is None or pca_mean is None:
        raise ValueError("storage='pca_fp16' requires both pca_components and pca_mean (fitted on training deltas).")
    comp = np.asarray(pca_components, dtype=np.float32)
    mean = np.asarray(pca_mean, dtype=np.float32).reshape(-1)
    if comp.ndim != 2 or comp.shape[1] != arr.shape[1] or mean.shape != (arr.shape[1],):
        raise ValueError(
            f"PCA basis shape mismatch: deltas={arr.shape}, pca_components={comp.shape}, pca_mean={mean.shape}"
        )
    coords = ((arr - mean[None, :]) @ comp.T).astype(np.float16)
    return coords, None, mean.copy(), comp.copy()


@dataclass
class SubjectDeltaBank:
    """Compact single-layer additive subject bank with label-free confidence gating.

    Built once offline while a donor model is available; served later with the
    donor completely unloaded.
    """

    subjects: list[str]
    recipient_layer: int
    hidden_size: int
    storage: StorageFormat
    _vectors: NDArray[Any]
    _scales: NDArray[np.float32] | None = None
    _pca_mean: NDArray[np.float32] | None = None
    _pca_components: NDArray[np.float32] | None = None
    alpha: float = 0.75
    confidence_threshold: float | None = 0.5
    donor_model: str = ""
    recipient_model: str = ""
    donor_layer: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    _index: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _default_matcher: SubjectMatcher | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.storage not in _VALID_STORAGE:
            raise ValueError(f"Unsupported storage {self.storage!r}; expected one of {_VALID_STORAGE}.")
        if self.recipient_layer < 1:
            raise ValueError(f"recipient_layer must be >= 1, got {self.recipient_layer}")
        if self.hidden_size < 1:
            raise ValueError(f"hidden_size must be >= 1, got {self.hidden_size}")
        self.subjects = [normalize_subject(s) for s in self.subjects]
        n = len(self.subjects)
        if self._vectors.ndim != 2 or self._vectors.shape[0] != n:
            raise ValueError(f"Expected vectors rows={n}, got shape {self._vectors.shape}")
        if self.storage == "pca_fp16":
            if self._pca_mean is None or self._pca_components is None:
                raise ValueError("pca_fp16 bank requires _pca_mean and _pca_components.")
            rank = self._pca_components.shape[0]
            if self._vectors.shape != (n, rank) or self._pca_components.shape != (rank, self.hidden_size):
                raise ValueError("pca_fp16 vector/component shape mismatch.")
            if self._pca_mean.shape != (self.hidden_size,):
                raise ValueError("pca_fp16 mean shape mismatch.")
        elif self.storage == "int4":
            n_groups = (self.hidden_size + _INT4_GROUP_SIZE - 1) // _INT4_GROUP_SIZE
            packed_cols = (n_groups * _INT4_GROUP_SIZE) // 2
            if self._vectors.shape != (n, packed_cols):
                raise ValueError(f"Expected packed int4 vectors shape ({n}, {packed_cols}), got {self._vectors.shape}")
            if self._scales is None or self._scales.shape != (n, n_groups):
                raise ValueError(f"int4 bank requires per-group scales of shape ({n}, {n_groups}).")
        else:
            if self._vectors.shape != (n, self.hidden_size):
                raise ValueError(f"Expected vectors shape ({n}, {self.hidden_size}), got {self._vectors.shape}")
        if self.storage == "int8":
            if self._scales is None or self._scales.shape != (n,):
                raise ValueError(f"int8 bank requires per-row scales of shape ({n},).")
        self._index = {s: i for i, s in enumerate(self.subjects)}
        if len(self._index) != n:
            raise ValueError("Duplicate normalized subjects in SubjectDeltaBank; deduplicate before constructing.")

    def __len__(self) -> int:
        return len(self.subjects)

    def __contains__(self, subject: str) -> bool:
        return normalize_subject(subject) in self._index

    @property
    def pca_rank(self) -> int | None:
        return int(self._pca_components.shape[0]) if self._pca_components is not None else None

    @property
    def aliases(self) -> dict[str, str]:
        """Persisted normalized ``alias -> canonical_subject`` map stored in ``metadata['aliases']``."""
        raw = self.metadata.get("aliases")
        if not isinstance(raw, Mapping):
            return {}
        out: dict[str, str] = {}
        for k, v in raw.items():
            ak = normalize_subject(str(k))
            tv = normalize_subject(str(v))
            if ak and tv and tv in self._index and ak != tv:
                out[ak] = tv
        return out

    def with_aliases(self, aliases: Mapping[str, str], *, replace: bool = False) -> SubjectDeltaBank:
        """Return a new ``SubjectDeltaBank`` with normalized ``aliases`` persisted in metadata."""
        merged = {} if replace else dict(self.aliases)
        for k, v in aliases.items():
            ak = normalize_subject(str(k))
            tv = normalize_subject(str(v))
            if ak and tv and tv in self._index and ak != tv:
                merged[ak] = tv
        new_meta = dict(self.metadata)
        if merged:
            new_meta["aliases"] = merged
        else:
            new_meta.pop("aliases", None)
        return SubjectDeltaBank(
            subjects=list(self.subjects),
            recipient_layer=self.recipient_layer,
            hidden_size=self.hidden_size,
            storage=self.storage,
            _vectors=np.array(self._vectors, copy=True),
            _scales=None if self._scales is None else np.array(self._scales, copy=True),
            _pca_mean=None if self._pca_mean is None else np.array(self._pca_mean, copy=True),
            _pca_components=None if self._pca_components is None else np.array(self._pca_components, copy=True),
            alpha=self.alpha,
            confidence_threshold=self.confidence_threshold,
            donor_model=self.donor_model,
            recipient_model=self.recipient_model,
            donor_layer=self.donor_layer,
            metadata=new_meta,
        )

    def clip_norms(self, max_norm: float) -> SubjectDeltaBank:
        """Return a new bank with each subject delta's L2 norm capped at ``max_norm`` (R12 denoising)."""
        cap = float(max_norm)
        if cap <= 0.0:
            raise ValueError(f"max_norm must be > 0, got {max_norm}")
        deltas = self.all_deltas()
        norms = np.linalg.norm(deltas, axis=1, keepdims=True)
        scales = np.minimum(1.0, cap / np.maximum(norms, 1e-12))
        clipped = (deltas * scales).astype(np.float32)
        new_meta = dict(self.metadata)
        new_meta["delta_norm_cap"] = round(cap, 6)
        return SubjectDeltaBank.from_deltas(
            self.subjects,
            clipped,
            recipient_layer=self.recipient_layer,
            storage=self.storage,
            alpha=self.alpha,
            confidence_threshold=self.confidence_threshold,
            donor_model=self.donor_model,
            recipient_model=self.recipient_model,
            donor_layer=self.donor_layer,
            pca_components=self._pca_components,
            pca_mean=self._pca_mean,
            metadata=new_meta,
        )

    def clip_by_reference_quantile(
        self,
        reference_deltas: ArrayLike,
        *,
        quantile: float = 0.95,
    ) -> tuple[SubjectDeltaBank, float]:
        """Cap bank delta norms at the ``quantile`` L2 norm of ``reference_deltas`` (e.g. calibration deltas)."""
        q = float(quantile)
        if not (0.0 < q <= 1.0):
            raise ValueError(f"quantile must lie in (0, 1], got {quantile}")
        ref = np.asarray(reference_deltas, dtype=np.float32)
        if ref.ndim != 2 or ref.shape[0] < 1:
            raise ValueError(f"Expected 2-D non-empty reference_deltas, got shape {ref.shape}")
        cap = float(np.quantile(np.linalg.norm(ref, axis=1), q))
        clipped_bank = self.clip_norms(max(cap, 1e-6))
        clipped_bank.metadata["delta_norm_clip_quantile"] = round(q, 4)
        return clipped_bank, cap

    @property
    def bytes_per_entry(self) -> int:
        """Uncompressed payload bytes stored per subject entry (excluding shared PCA basis)."""
        if self.storage == "int8":
            return self.hidden_size + 4
        if self.storage == "int4":
            n_groups = (self.hidden_size + _INT4_GROUP_SIZE - 1) // _INT4_GROUP_SIZE
            return (n_groups * _INT4_GROUP_SIZE) // 2 + n_groups * 2
        if self.storage == "fp16":
            return 2 * self.hidden_size
        if self.storage == "fp32":
            return 4 * self.hidden_size
        assert self._pca_components is not None
        return 2 * int(self._pca_components.shape[0])

    @property
    def memory_bytes(self) -> int:
        """Total in-memory array bytes (entries plus any shared PCA basis)."""
        total = int(self._vectors.nbytes)
        if self._scales is not None:
            total += int(self._scales.nbytes)
        if self._pca_mean is not None:
            total += int(self._pca_mean.nbytes)
        if self._pca_components is not None:
            total += int(self._pca_components.nbytes)
        return total

    def entity_stats(self, matcher: SubjectMatcher | None = None) -> dict[str, Any]:
        """Return loaded, non-zero, and matcher-reachable entity counts for this bank."""
        n = len(self.subjects)
        if n == 0:
            nonzero = 0
        elif self.storage == "int4":
            # Every 4-bit nibble is stored as q + 8 (0 -> 8, packed byte 0x88 = 136)
            nonzero = int(np.any(self._vectors != 0x88, axis=1).sum())
        elif self.storage == "int8":
            nonzero = int(np.any(self._vectors != 0, axis=1).sum())
        elif self.storage == "pca_fp16":
            assert self._pca_mean is not None and self._pca_components is not None
            # Exact check on reconstructed rows in chunks to stay memory-light
            nonzero = 0
            for s in range(0, n, 10_000):
                e = min(s + 10_000, n)
                rec = self._vectors[s:e].astype(np.float32) @ self._pca_components + self._pca_mean[None, :]
                nonzero += int((np.max(np.abs(rec), axis=1) > 1e-6).sum())
        else:
            nonzero = int((np.max(np.abs(self._vectors), axis=1) > 1e-6).sum())

        m = matcher if matcher is not None else self._default_matcher
        if m is None:
            m = self.build_matcher()
            self._default_matcher = m
        reachable = int(getattr(m, "num_reachable_subjects", m.num_canonical_subjects))
        return {
            "loaded_entities": n,
            "nonzero_delta_entities": nonzero,
            "matcher_reachable_entities": reachable,
            "matcher_surface_patterns": int(m.num_patterns),
            "matcher_skipped_short": int(m.skipped_short),
            "matcher_skipped_denylist": int(m.skipped_denylist),
            "aliases": len(self.aliases),
            "storage": self.storage,
            "recipient_layer": self.recipient_layer,
            "hidden_size": self.hidden_size,
            "bytes_per_entry": self.bytes_per_entry,
            "ram_mb": round(self.memory_bytes / (1024 * 1024), 2),
        }

    def estimate_firing(
        self,
        recipient: HFModelAdapter,
        *,
        sample_size: int = 500,
        seed: int = 42,
        prompt_template: str = "Briefly describe {s} in one sentence.",
        alpha: float | None = None,
        alpha_schedule: AlphaSchedule = "power",
        alpha_gamma: float = 0.5,
        binary_tau: float = 0.70,
        active_alpha_min: float = 0.25,
        batch_size: int = 32,
        matcher: SubjectMatcher | None = None,
    ) -> dict[str, Any]:
        """Estimate how many loaded entities will actually fire on ``recipient``.

        Probes a deterministic sample of ``sample_size`` banked entities on ``recipient``
        with 1-token prefill to measure the recipient's own uncertainty distribution
        (``first_token_prob``) and projects both binary-gated and continuous power-gated
        active entity counts across the full loaded bank.
        """
        stats = self.entity_stats(matcher=matcher)
        compatible = bool(
            int(recipient.hidden_size) == int(self.hidden_size)
            and 1 <= int(self.recipient_layer) <= int(recipient.num_layers)
        )
        n = len(self.subjects)
        k = min(max(1, int(sample_size)), n) if n > 0 else 0
        use_alpha = float(self.alpha if alpha is None else alpha)

        if k == 0 or not compatible:
            return {
                **stats,
                "model_id": recipient.model_id,
                "compatible": compatible,
                "sample_size": 0,
                "binary_gate_tau": float(binary_tau),
                "binary_gate_firing_rate": 0.0,
                "estimated_firing_entities_binary": 0,
                "power_alpha": use_alpha,
                "power_gamma": float(alpha_gamma),
                "power_active_alpha_min": float(active_alpha_min),
                "power_active_rate": 0.0,
                "estimated_firing_entities_power": 0,
                "mean_effective_alpha": 0.0,
                "median_first_token_prob": 0.0,
            }

        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(n, size=k, replace=False).tolist())
        sampled_subjects = [self.subjects[i] for i in idx]
        prompts = [prompt_template.format(s=s) for s in sampled_subjects]

        p1_list: list[float] = []
        bs = max(1, int(batch_size))
        for s in range(0, len(prompts), bs):
            ch = prompts[s : s + bs]
            sub_ch = sampled_subjects[s : s + bs]
            res = recipient.run_batch(ch, sub_ch, max_new_tokens=1)
            for r in res:
                p1_list.append(float(r.first_token_prob) if r.first_token_prob is not None else 0.0)

        p1 = np.asarray(p1_list, dtype=np.float64)
        eff_alphas = np.array(
            [
                _scheduled_alpha(float(prob), use_alpha, alpha_schedule, gamma=alpha_gamma)
                for prob in p1
            ],
            dtype=np.float64,
        )
        bin_rate = float(np.mean(p1 < float(binary_tau)))
        pwr_rate = float(np.mean(eff_alphas >= float(active_alpha_min)))
        reachable = stats["matcher_reachable_entities"]
        return {
            **stats,
            "model_id": recipient.model_id,
            "compatible": compatible,
            "sample_size": k,
            "prompt_template": prompt_template,
            "binary_gate_tau": float(binary_tau),
            "binary_gate_firing_rate": round(bin_rate, 4),
            "estimated_firing_entities_binary": int(round(bin_rate * reachable)),
            "power_alpha": use_alpha,
            "power_gamma": float(alpha_gamma),
            "power_active_alpha_min": float(active_alpha_min),
            "power_active_rate": round(pwr_rate, 4),
            "estimated_firing_entities_power": int(round(pwr_rate * reachable)),
            "mean_effective_alpha": round(float(eff_alphas.mean()), 4),
            "median_first_token_prob": round(float(np.median(p1)), 4),
        }

    @staticmethod
    def fit_pca_basis(
        training_deltas: ArrayLike,
        *,
        rank: int = 512,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Fit a PCA basis ``(mean, components)`` strictly on training-split deltas."""
        arr = np.asarray(training_deltas, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2:
            raise ValueError(f"Need at least 2 training deltas to fit PCA basis, got shape {arr.shape}")
        mean = arr.mean(axis=0)
        centered = arr - mean[None, :]
        r = min(int(rank), centered.shape[0], centered.shape[1])
        if r < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        return mean.astype(np.float32), vt[:r].astype(np.float32)

    @classmethod
    def from_deltas(
        cls,
        subjects: Sequence[str],
        deltas: ArrayLike,
        *,
        recipient_layer: int,
        storage: StorageFormat = "int8",
        alpha: float = 0.75,
        confidence_threshold: float | None = 0.5,
        donor_model: str = "",
        recipient_model: str = "",
        donor_layer: int | None = None,
        pca_components: ArrayLike | None = None,
        pca_mean: ArrayLike | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SubjectDeltaBank:
        """Create a ``SubjectDeltaBank`` from precomputed ``mapped_donor - recipient`` deltas.

        Duplicate normalized subjects are averaged into a single entry.
        """
        arr = np.asarray(deltas, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(subjects):
            raise ValueError(f"subjects ({len(subjects)}) and deltas ({arr.shape}) length mismatch.")
        if len(subjects) == 0:
            raise ValueError("Cannot construct an empty SubjectDeltaBank.")

        grouped: dict[str, list[int]] = {}
        order: list[str] = []
        for i, raw in enumerate(subjects):
            s = normalize_subject(raw)
            if s not in grouped:
                grouped[s] = []
                order.append(s)
            grouped[s].append(i)

        dedup_deltas = np.stack(
            [arr[grouped[s][0]] if len(grouped[s]) == 1 else arr[grouped[s]].mean(axis=0) for s in order],
            axis=0,
        ).astype(np.float32)

        vecs, scales, mean, comp = _encode_deltas(
            dedup_deltas,
            storage,
            pca_components=pca_components,
            pca_mean=pca_mean,
        )
        return cls(
            subjects=order,
            recipient_layer=int(recipient_layer),
            hidden_size=int(dedup_deltas.shape[1]),
            storage=storage,
            _vectors=vecs,
            _scales=scales,
            _pca_mean=mean,
            _pca_components=comp,
            alpha=float(alpha),
            confidence_threshold=None if confidence_threshold is None else float(confidence_threshold),
            donor_model=str(donor_model),
            recipient_model=str(recipient_model),
            donor_layer=None if donor_layer is None else int(donor_layer),
            metadata=dict(metadata or {}),
        )

    @classmethod
    def build(
        cls,
        subjects: Sequence[str],
        donor_states: ArrayLike,
        recipient_states: ArrayLike,
        key_map: KeyMap,
        *,
        recipient_layer: int,
        storage: StorageFormat = "int8",
        alpha: float = 0.75,
        confidence_threshold: float | None = 0.5,
        donor_model: str = "",
        recipient_model: str = "",
        donor_layer: int | None = None,
        pca_components: ArrayLike | None = None,
        pca_mean: ArrayLike | None = None,
        metadata: dict[str, Any] | None = None,
        chunk_size: int = 16_384,
    ) -> SubjectDeltaBank:
        """Map donor subject states into recipient space in bounded-RAM chunks and store ``mapped - recipient`` deltas."""
        if int(chunk_size) < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        d_raw = np.asarray(donor_states)
        r_raw = np.asarray(recipient_states)
        if d_raw.ndim != 2 or r_raw.ndim != 2 or d_raw.shape[0] != r_raw.shape[0]:
            raise ValueError(f"donor_states {d_raw.shape} and recipient_states {r_raw.shape} row mismatch.")
        n_rows = int(d_raw.shape[0])
        d_out = int(r_raw.shape[1])
        step = int(chunk_size)
        deltas = np.empty((n_rows, d_out), dtype=np.float32)
        for start in range(0, n_rows, step):
            end = min(start + step, n_rows)
            d_chunk = np.asarray(d_raw[start:end], dtype=np.float64)
            r_chunk = np.asarray(r_raw[start:end], dtype=np.float64)
            mapped_chunk = np.asarray(key_map.transform(d_chunk), dtype=np.float64)
            deltas[start:end] = (mapped_chunk - r_chunk).astype(np.float32)
        return cls.from_deltas(
            subjects,
            deltas,
            recipient_layer=recipient_layer,
            storage=storage,
            alpha=alpha,
            confidence_threshold=confidence_threshold,
            donor_model=donor_model,
            recipient_model=recipient_model,
            donor_layer=donor_layer,
            pca_components=pca_components,
            pca_mean=pca_mean,
            metadata=metadata,
        )

    def _decode_indices(self, idxs: NDArray[np.intp]) -> NDArray[np.float32]:
        if self.storage == "fp32":
            return self._vectors[idxs].astype(np.float32, copy=True)
        if self.storage == "fp16":
            return self._vectors[idxs].astype(np.float32)
        if self.storage == "int8":
            assert self._scales is not None
            return self._vectors[idxs].astype(np.float32) * self._scales[idxs, None]
        if self.storage == "int4":
            assert self._scales is not None
            pk = self._vectors[idxs]
            b = pk.shape[0]
            lo = (pk & 0x0F).astype(np.int16) - 8
            hi = ((pk >> 4) & 0x0F).astype(np.int16) - 8
            unpacked = np.empty((b, pk.shape[1] * 2), dtype=np.float32)
            unpacked[:, 0::2] = lo
            unpacked[:, 1::2] = hi
            sc = self._scales[idxs].astype(np.float32)
            deq = unpacked.reshape(b, sc.shape[1], _INT4_GROUP_SIZE) * sc[:, :, None]
            return deq.reshape(b, -1)[:, : self.hidden_size].astype(np.float32, copy=False)
        assert self._pca_mean is not None and self._pca_components is not None
        return (self._vectors[idxs].astype(np.float32) @ self._pca_components) + self._pca_mean[None, :]

    def lookup(self, subject: str) -> NDArray[np.float32] | None:
        """Return the reconstructed ``(hidden_size,)`` float32 delta for ``subject``, or ``None``."""
        idx = self._index.get(normalize_subject(subject))
        if idx is None:
            return None
        return self._decode_indices(np.array([idx], dtype=np.intp))[0]

    def lookup_many(self, subjects: Sequence[str]) -> tuple[NDArray[np.bool_], NDArray[np.float32]]:
        """Batch lookup returning ``(found_mask, deltas)`` of shapes ``(B,)`` and ``(B, hidden_size)``."""
        n = len(subjects)
        found = np.zeros(n, dtype=bool)
        out = np.zeros((n, self.hidden_size), dtype=np.float32)
        hit_pos: list[int] = []
        hit_idx: list[int] = []
        for i, s in enumerate(subjects):
            idx = self._index.get(normalize_subject(s))
            if idx is not None:
                found[i] = True
                hit_pos.append(i)
                hit_idx.append(idx)
        if hit_idx:
            out[np.array(hit_pos, dtype=np.intp)] = self._decode_indices(np.array(hit_idx, dtype=np.intp))
        return found, out

    def all_deltas(self) -> NDArray[np.float32]:
        """Reconstruct all ``(len(bank), hidden_size)`` deltas as float32."""
        return self._decode_indices(np.arange(len(self.subjects), dtype=np.intp))

    def quantize(
        self,
        storage: StorageFormat,
        *,
        pca_components: ArrayLike | None = None,
        pca_mean: ArrayLike | None = None,
    ) -> SubjectDeltaBank:
        """Return a new ``SubjectDeltaBank`` re-encoded into ``storage``."""
        return SubjectDeltaBank.from_deltas(
            self.subjects,
            self.all_deltas(),
            recipient_layer=self.recipient_layer,
            storage=storage,
            alpha=self.alpha,
            confidence_threshold=self.confidence_threshold,
            donor_model=self.donor_model,
            recipient_model=self.recipient_model,
            donor_layer=self.donor_layer,
            pca_components=pca_components,
            pca_mean=pca_mean,
            metadata=self.metadata,
        )

    @classmethod
    def merge(
        cls,
        banks: Sequence[SubjectDeltaBank],
        *,
        weights: Sequence[float] | None = None,
        mode: MergeMode = "mean",
        join: Literal["intersection", "union"] = "intersection",
        min_agreement: float | None = None,
        storage: StorageFormat | None = None,
        alpha: float | None = None,
        confidence_threshold: float | None = _UNSET,
        metadata: dict[str, Any] | None = None,
    ) -> SubjectDeltaBank:
        """Merge multiple single-donor banks targeting the same recipient layer into one bank.

        All donor deltas live in the recipient's ``recipient_layer`` space, so
        merging any number of donor families (e.g., Gemma-4 + Llama + Mistral + Qwen4)
        produces one single compact ``int4``/``int8`` vector per subject with zero extra
        serving bytes or inference latency.

        Modes:
          - ``"mean"``: weighted mean over donors covering each subject.
          - ``"norm_matched"``: rescale each bank's deltas to a shared RMS norm
            before weighted averaging so no donor's scale dominates.
          - ``"agreement"``: weighted mean attenuated by mean pairwise cosine
            agreement among donors (reinforces consensus, damps conflict).

        Args:
            min_agreement: Optional natural cross-donor consensus floor in ``[-1, 1]``
                (Phase R21a/v0.9.0; recommended ``0.50`` for 3–4 donor families). When set,
                entities whose mean pairwise cosine similarity across active donors falls
                below ``min_agreement`` are pruned (along with their aliases), and full
                pruning stats are stored under ``bank.metadata["consensus_pruning"]``.
        """
        if not banks:
            raise ValueError("banks must be non-empty.")
        if mode not in _VALID_MERGES:
            raise ValueError(f"Unknown merge mode {mode!r}; expected one of {_VALID_MERGES}.")
        if join not in ("intersection", "union"):
            raise ValueError(f"Unknown join mode {join!r}; expected 'intersection' or 'union'.")
        if min_agreement is not None:
            if not (-1.0 <= float(min_agreement) <= 1.0):
                raise ValueError(
                    f"min_agreement must be in [-1.0, 1.0], got {min_agreement!r}."
                )
            if len(banks) < 2:
                raise ValueError("min_agreement requires at least 2 donor banks.")

        ref = banks[0]
        for b in banks[1:]:
            if b.recipient_layer != ref.recipient_layer or b.hidden_size != ref.hidden_size:
                raise ValueError(
                    f"All merged banks must match recipient_layer ({ref.recipient_layer}) "
                    f"and hidden_size ({ref.hidden_size}); got ({b.recipient_layer}, {b.hidden_size})."
                )
            if ref.recipient_model and b.recipient_model and b.recipient_model != ref.recipient_model:
                raise ValueError(
                    f"Recipient model mismatch: {ref.recipient_model!r} vs {b.recipient_model!r}"
                )

        if weights is None:
            w = np.ones(len(banks), dtype=np.float64)
        else:
            if len(weights) != len(banks):
                raise ValueError(f"weights length ({len(weights)}) != banks length ({len(banks)})")
            w = np.asarray(weights, dtype=np.float64)
            if np.any(w < 0.0) or float(w.sum()) <= 0.0:
                raise ValueError("weights must be non-negative with positive sum.")

        if join == "intersection":
            common = set(ref.subjects)
            for b in banks[1:]:
                common &= set(b.subjects)
            subjects = [s for s in ref.subjects if s in common]
        else:
            seen: set[str] = set()
            subjects = []
            for b in banks:
                for s in b.subjects:
                    if s not in seen:
                        seen.add(s)
                        subjects.append(s)

        if not subjects:
            raise ValueError(f"No subjects remain after join={join!r} across {len(banks)} banks.")

        # Precompute per-bank norm-matching scale if requested (chunked float64 sum to avoid full-matrix fp64 spike)
        bank_scales = np.ones(len(banks), dtype=np.float64)
        if mode == "norm_matched":
            rms_vals = []
            for b in banks:
                d_all = b.all_deltas()
                sq_sum = 0.0
                for st in range(0, len(d_all), 16_384):
                    ch = np.asarray(d_all[st : st + 16_384], dtype=np.float64)
                    sq_sum += float(np.sum(ch * ch))
                rms = float(np.sqrt(sq_sum / max(1, len(d_all))))
                rms_vals.append(max(rms, 1e-12))
            target_rms = float(np.mean(rms_vals))
            bank_scales = np.array([target_rms / r for r in rms_vals], dtype=np.float64)

        n_s = len(subjects)
        d = ref.hidden_size
        per_bank_found: list[NDArray[np.bool_]] = []
        per_bank_vecs: list[NDArray[np.float32]] = []
        for idx_b, b in enumerate(banks):
            f_mask, vecs = b.lookup_many(subjects)
            per_bank_found.append(f_mask)
            scale_b = float(bank_scales[idx_b])
            if scale_b != 1.0:
                vecs = (vecs * np.float32(scale_b)).astype(np.float32, copy=False)
            per_bank_vecs.append(vecs)

        merged = np.zeros((n_s, d), dtype=np.float32)
        need_cos = (mode == "agreement") or (min_agreement is not None)
        pairwise_cos = np.full(n_s, np.nan, dtype=np.float64) if need_cos else None
        for i in range(n_s):
            active = [m for m in range(len(banks)) if per_bank_found[m][i]]
            w_act = np.array([w[m] for m in active], dtype=np.float64)
            w_act = w_act / w_act.sum()
            vecs_i = np.stack([per_bank_vecs[m][i] for m in active], axis=0).astype(np.float64)
            avg = (w_act[:, None] * vecs_i).sum(axis=0)
            if mode == "post_norm_matched" and len(active) >= 2:
                donor_norms = np.linalg.norm(vecs_i, axis=1)
                target_norm = float(np.dot(w_act, donor_norms))
                avg_norm = float(np.linalg.norm(avg))
                if avg_norm > 1e-12:
                    avg = avg * (target_norm / avg_norm)
            if need_cos and len(active) >= 2:
                norms = np.linalg.norm(vecs_i, axis=1, keepdims=True)
                unit = vecs_i / np.maximum(norms, 1e-12)
                gram = unit @ unit.T
                k = len(active)
                mean_cos = float((gram.sum() - k) / (k * (k - 1)))
                assert pairwise_cos is not None
                pairwise_cos[i] = mean_cos
                if mode == "agreement":
                    # Smoothly map cosine agreement in [-1, 1] -> [0, 1]
                    agree = float(np.clip(0.5 * (mean_cos + 1.0), 0.0, 1.0))
                    avg = avg * agree
            merged[i] = avg.astype(np.float32)

        prune_meta: dict[str, Any] | None = None
        if min_agreement is not None:
            assert pairwise_cos is not None
            thr = float(min_agreement)
            keep_mask = np.isfinite(pairwise_cos) & (pairwise_cos >= thr)
            kept_idx = np.flatnonzero(keep_mask)
            if len(kept_idx) == 0:
                raise ValueError(
                    f"No subjects survived consensus pruning at min_agreement={thr:.3f} "
                    f"(input={n_s}, max_agreement={float(np.nanmax(pairwise_cos)):.4f})."
                )
            subjects = [subjects[int(i)] for i in kept_idx]
            merged = merged[kept_idx]
            valid_cos = pairwise_cos[np.isfinite(pairwise_cos)]
            kept_cos = pairwise_cos[kept_idx]
            prune_meta = {
                "min_agreement": round(thr, 4),
                "input_entities": int(n_s),
                "kept_entities": int(len(kept_idx)),
                "pruned_entities": int(n_s - len(kept_idx)),
                "kept_frac": round(float(len(kept_idx) / max(1, n_s)), 4),
                "mean_agreement_all": round(float(valid_cos.mean()), 4) if len(valid_cos) else None,
                "mean_agreement_kept": round(float(kept_cos.mean()), 4),
            }

        donors = [b.donor_model or f"donor_{i}" for i, b in enumerate(banks)]
        out_storage = ref.storage if storage is None else storage
        out_alpha = ref.alpha if alpha is None else float(alpha)
        out_tau = ref.confidence_threshold if confidence_threshold is _UNSET else confidence_threshold
        subj_set = set(subjects)
        merged_aliases: dict[str, str] = {}
        for b in banks:
            for ak, tv in b.aliases.items():
                if tv in subj_set:
                    merged_aliases[ak] = tv
        if metadata and isinstance(metadata.get("aliases"), Mapping):
            for k, v in metadata["aliases"].items():
                ak = normalize_subject(str(k))
                tv = normalize_subject(str(v))
                if ak and tv in subj_set and ak != tv:
                    merged_aliases[ak] = tv
        out_meta = {
            "merged_from": donors,
            "merge_mode": mode,
            "merge_join": join,
            "merge_weights": [round(float(x), 6) for x in (w / w.sum())],
            **(metadata or {}),
        }
        if prune_meta is not None:
            out_meta["consensus_pruning"] = prune_meta
        if merged_aliases:
            out_meta["aliases"] = merged_aliases
        return cls.from_deltas(
            subjects,
            merged.astype(np.float32),
            recipient_layer=ref.recipient_layer,
            storage=out_storage,
            alpha=out_alpha,
            confidence_threshold=out_tau,
            donor_model="+".join(donors),
            recipient_model=ref.recipient_model,
            donor_layer=None,
            metadata=out_meta,
        )

    def build_matcher(
        self,
        *,
        aliases: Mapping[str, str] | None = None,
        case_sensitive: bool = False,
        tiered_case: bool = False,
        common_words: frozenset[str] | set[str] | Sequence[str] | None = None,
        min_length: int = 3,
        denylist: frozenset[str] | set[str] | Sequence[str] | None = DEFAULT_COMMON_STOPWORDS,
        require_word_boundaries: bool = True,
        backend: Literal["auto", "python", "ahocorasick"] = "auto",
    ) -> SubjectMatcher:
        """Build a fast Aho-Corasick ``SubjectMatcher`` over this bank's subjects and persisted aliases."""
        combined_aliases = dict(self.aliases)
        if aliases:
            for k, v in aliases.items():
                ak = normalize_subject(str(k))
                tv = normalize_subject(str(v))
                if ak and tv:
                    combined_aliases[ak] = tv
        return SubjectMatcher(
            self.subjects,
            aliases=combined_aliases or None,
            case_sensitive=case_sensitive,
            tiered_case=tiered_case,
            common_words=common_words,
            min_length=min_length,
            denylist=denylist,
            require_word_boundaries=require_word_boundaries,
            backend=backend,
        )

    def serve_batch(
        self,
        recipient: HFModelAdapter,
        prompts: Sequence[str],
        subjects: Sequence[str],
        *,
        max_new_tokens: int = 8,
        alpha: float | None = None,
        confidence_threshold: float | None = _UNSET,
        gate: GateMode = "first_token_prob",
        inhook_gate: InHookUncertaintyGate | None = None,
        alpha_schedule: AlphaSchedule = "fixed",
        alpha_gamma: float = 0.5,
        patch_span: PatchSpan = "last",
        surface_spans: Sequence[str | None] | None = None,
        batch_size: int = 16,
        prefix_mask: bool = False,
        return_before: bool = True,
    ) -> list[SubjectServeResult]:
        """Serve ``prompts`` with the donor absent using label-free gating.

        Gate modes:
          - ``"first_token_prob"`` (default, R7/R8): inject when ``first_token_prob < tau``
            (or always for banked subjects when ``confidence_threshold=None``).
          - ``"inhook_probe"`` (R22b): true 1-pass confidence gating using an
            :class:`InHookUncertaintyGate` inside the ``recipient_layer`` hook (~1.8x faster
            than 2-pass gating when ``return_before=False``).
          - ``"prefill_delta_ratio"``: prefill-only gate firing when
            ``||alpha * delta|| / ||h_live|| >= tau`` (zero double-generation when
            ``return_before=False``).
          - ``"nll_or_refusal"``: chat-native gate firing when unsteered ``mean_nll >= tau``
            or the baseline response expresses abstention/refusal.
          - ``"none"``: ungated injection on every prompt whose subject is in the bank.

        Continuous scaling (Phase R12):
          - ``alpha_schedule="fixed"`` (default): constant ``alpha`` on triggered items.
          - ``"power"``: ``alpha * (1 - first_token_prob) ** alpha_gamma`` (R12 Pareto winner).
          - ``"linear"``: ``alpha * (1 - first_token_prob)``.
          - ``"sigmoid"``: ``alpha * sigmoid(8 * (tau - first_token_prob))``.

        Patch span (Phase R22a):
          - ``patch_span="last"`` (default): add delta at the last token of the subject span.
          - ``patch_span="all"``: broadcast the single delta across all tokens of the subject
            span (+0.2–0.6 pts free at zero extra bank bytes).
        """
        if len(prompts) != len(subjects):
            raise ValueError(f"prompts ({len(prompts)}) and subjects ({len(subjects)}) length mismatch.")
        if gate not in _VALID_GATES:
            raise ValueError(f"Unknown gate mode {gate!r}; expected one of {_VALID_GATES}.")
        if alpha_schedule not in _VALID_ALPHA_SCHEDULES:
            raise ValueError(
                f"Unknown alpha_schedule {alpha_schedule!r}; expected one of {_VALID_ALPHA_SCHEDULES}."
            )
        if patch_span not in _VALID_PATCH_SPANS:
            raise ValueError(f"Unknown patch_span {patch_span!r}; expected one of {_VALID_PATCH_SPANS}.")
        if gate == "inhook_probe":
            if inhook_gate is None:
                raise ValueError("gate='inhook_probe' requires an InHookUncertaintyGate via inhook_gate=...")
            if inhook_gate.layer != self.recipient_layer or inhook_gate.hidden_size != self.hidden_size:
                raise ValueError(
                    f"inhook_gate (layer={inhook_gate.layer}, hidden={inhook_gate.hidden_size}) "
                    f"must match bank (layer={self.recipient_layer}, hidden={self.hidden_size})."
                )
        if surface_spans is not None and len(surface_spans) != len(prompts):
            raise ValueError("surface_spans length must match prompts length.")
        if not prompts:
            return []

        eff_alpha = self.alpha if alpha is None else float(alpha)
        eff_tau = self.confidence_threshold if confidence_threshold is _UNSET else confidence_threshold
        norm_subjects = [normalize_subject(s) for s in subjects]
        patch_spans = [
            surface_spans[i] if (surface_spans is not None and surface_spans[i]) else norm_subjects[i]
            for i in range(len(prompts))
        ]
        found_mask, deltas = self.lookup_many(norm_subjects)

        if gate == "inhook_probe":
            assert inhook_gate is not None
            n = len(prompts)
            before_texts = [""] * n
            probs = [0.0] * n
            mean_nlls: list[float | None] = [None] * n
            if return_before:
                for start in range(0, n, batch_size):
                    chunk = list(range(start, min(start + batch_size, n)))
                    res = recipient.run_batch(
                        [prompts[i] for i in chunk],
                        [patch_spans[i] or prompts[i][-1:] for i in chunk],
                        max_new_tokens=max_new_tokens,
                        position="last",
                    )
                    for i, r in zip(chunk, res, strict=True):
                        before_texts[i] = r.text.strip()
                        probs[i] = float(r.first_token_prob) if r.first_token_prob is not None else 0.0
                        mean_nlls[i] = r.mean_nll

            after_texts = [""] * n
            pred_p1s = [0.0] * n
            used_alphas = [0.0] * n
            for start in range(0, n, batch_size):
                chunk = list(range(start, min(start + batch_size, n)))
                c_prompts = [prompts[i] for i in chunk]
                c_patches: list[list[tuple[str, NDArray[np.float32]]]] = [
                    [(patch_spans[i], deltas[i])] if (bool(found_mask[i]) and bool(patch_spans[i])) else []
                    for i in chunk
                ]
                res_g, p1_g, a_g = recipient.run_batch_inhook_gated(
                    c_prompts,
                    c_patches,
                    layer=self.recipient_layer,
                    w_last=inhook_gate.w_last,
                    w_subj=inhook_gate.w_subj,
                    bias=inhook_gate.bias,
                    alpha=eff_alpha,
                    alpha_schedule=alpha_schedule,
                    alpha_gamma=alpha_gamma,
                    confidence_threshold=eff_tau,
                    patch_span=patch_span,
                    max_new_tokens=max_new_tokens,
                )
                for i, r, ph, ah in zip(chunk, res_g, p1_g, a_g, strict=True):
                    after_texts[i] = r.text.strip()
                    pred_p1s[i] = float(ph)
                    used_alphas[i] = float(ah)
                    if not return_before:
                        probs[i] = float(r.first_token_prob) if r.first_token_prob is not None else 0.0
                        mean_nlls[i] = r.mean_nll

            return [
                SubjectServeResult(
                    prompt=prompts[i],
                    subject=norm_subjects[i],
                    before=before_texts[i],
                    after=after_texts[i],
                    first_token_prob=probs[i],
                    in_bank=bool(found_mask[i]),
                    injected=bool(used_alphas[i] > 1e-4),
                    alpha=float(used_alphas[i]),
                    layer=self.recipient_layer,
                    matched_span=patch_spans[i] if bool(found_mask[i]) else None,
                    mean_nll=mean_nlls[i],
                    gate_score=pred_p1s[i] if bool(found_mask[i]) else None,
                )
                for i in range(n)
            ]

        # Helper to safely run unsteered generation even for prompts with empty/unmatched subjects
        def _run_unsteered_chunk(idxs: list[int], *, extract_l: list[int] | None, gen_tokens: int) -> list[Any]:
            c_prompts = [prompts[i] for i in idxs]
            c_subjs = [patch_spans[i] if patch_spans[i] else "" for i in idxs]
            # Prompts with no valid span use position="last" when not extracting subject keys
            if extract_l is None and any(not s for s in c_subjs):
                return recipient.run_batch(
                    c_prompts,
                    [s or p[-1:] for s, p in zip(c_subjs, c_prompts)],
                    max_new_tokens=gen_tokens,
                    position="last",
                )
            return recipient.run_batch(
                c_prompts,
                [s or p[-1:] for s, p in zip(c_subjs, c_prompts)],
                max_new_tokens=gen_tokens,
                extract_layers=extract_l,
            )

        n = len(prompts)
        before_texts = [""] * n
        probs = [0.0] * n
        mean_nlls: list[float | None] = [None] * n
        gate_scores: list[float | None] = [None] * n
        item_alphas = np.full(n, eff_alpha, dtype=np.float32)
        trigger_idx: list[int] = []

        if gate == "prefill_delta_ratio":
            # Measure recipient live state at recipient_layer on banked subjects
            banked_idx = [i for i in range(n) if bool(found_mask[i]) and bool(patch_spans[i])]
            if return_before:
                # Single baseline pass captures both baseline text and live entity state on banked items
                banked_set = set(banked_idx)
                unbanked_idx = [i for i in range(n) if i not in banked_set]
                for start in range(0, len(banked_idx), batch_size):
                    chunk = banked_idx[start : start + batch_size]
                    res = _run_unsteered_chunk(chunk, extract_l=[self.recipient_layer], gen_tokens=max_new_tokens)
                    for i, r in zip(chunk, res, strict=True):
                        before_texts[i] = r.text.strip()
                        probs[i] = float(r.first_token_prob) if r.first_token_prob is not None else 0.0
                        mean_nlls[i] = r.mean_nll
                        assert r.keys is not None
                        h_norm = float(np.linalg.norm(r.keys[self.recipient_layer]))
                        d_norm = float(np.linalg.norm(eff_alpha * deltas[i]))
                        ratio = d_norm / max(h_norm, 1e-6)
                        gate_scores[i] = ratio
                        if eff_tau is None or ratio >= eff_tau:
                            trigger_idx.append(i)
                for start in range(0, len(unbanked_idx), batch_size):
                    chunk = unbanked_idx[start : start + batch_size]
                    res = _run_unsteered_chunk(chunk, extract_l=None, gen_tokens=max_new_tokens)
                    for i, r in zip(chunk, res, strict=True):
                        before_texts[i] = r.text.strip()
                        probs[i] = float(r.first_token_prob) if r.first_token_prob is not None else 0.0
                        mean_nlls[i] = r.mean_nll
            else:
                # Fast 1-generation path: prefill-only (max_new_tokens=0) to gate banked subjects
                for start in range(0, len(banked_idx), batch_size):
                    chunk = banked_idx[start : start + batch_size]
                    res = _run_unsteered_chunk(chunk, extract_l=[self.recipient_layer], gen_tokens=0)
                    for i, r in zip(chunk, res, strict=True):
                        assert r.keys is not None
                        h_norm = float(np.linalg.norm(r.keys[self.recipient_layer]))
                        d_norm = float(np.linalg.norm(eff_alpha * deltas[i]))
                        ratio = d_norm / max(h_norm, 1e-6)
                        gate_scores[i] = ratio
                        if eff_tau is None or ratio >= eff_tau:
                            trigger_idx.append(i)
                trig_set = set(trigger_idx)
                untriggered = [i for i in range(n) if i not in trig_set]
                for start in range(0, len(untriggered), batch_size):
                    chunk = untriggered[start : start + batch_size]
                    res = _run_unsteered_chunk(chunk, extract_l=None, gen_tokens=max_new_tokens)
                    for i, r in zip(chunk, res, strict=True):
                        before_texts[i] = r.text.strip()
                        probs[i] = float(r.first_token_prob) if r.first_token_prob is not None else 0.0
                        mean_nlls[i] = r.mean_nll
        elif gate == "none" and not return_before:
            trigger_idx = [i for i in range(n) if bool(found_mask[i]) and bool(patch_spans[i])]
            trig_set = set(trigger_idx)
            untriggered = [i for i in range(n) if i not in trig_set]
            for start in range(0, len(untriggered), batch_size):
                chunk = untriggered[start : start + batch_size]
                res = _run_unsteered_chunk(chunk, extract_l=None, gen_tokens=max_new_tokens)
                for i, r in zip(chunk, res, strict=True):
                    before_texts[i] = r.text.strip()
                    probs[i] = float(r.first_token_prob) if r.first_token_prob is not None else 0.0
                    mean_nlls[i] = r.mean_nll
        else:
            # Standard baseline pass (needed for first_token_prob, nll_or_refusal, or return_before=True)
            for start in range(0, n, batch_size):
                chunk = list(range(start, min(start + batch_size, n)))
                res = _run_unsteered_chunk(chunk, extract_l=None, gen_tokens=max_new_tokens)
                for i, r in zip(chunk, res, strict=True):
                    before_texts[i] = r.text.strip()
                    probs[i] = float(r.first_token_prob) if r.first_token_prob is not None else 0.0
                    mean_nlls[i] = r.mean_nll

            for i in range(n):
                if not bool(found_mask[i]) or not bool(patch_spans[i]):
                    continue
                if gate == "none":
                    gate_scores[i] = 1.0
                    trigger_idx.append(i)
                elif gate == "first_token_prob":
                    gate_scores[i] = probs[i]
                    if alpha_schedule != "fixed":
                        mid = 0.5 if eff_tau is None else float(eff_tau)
                        sa = _scheduled_alpha(
                            probs[i], eff_alpha, alpha_schedule, gamma=alpha_gamma, midpoint=mid
                        )
                        item_alphas[i] = sa
                        if sa > 1e-4:
                            trigger_idx.append(i)
                    elif eff_tau is None or probs[i] < eff_tau:
                        trigger_idx.append(i)
                elif gate == "nll_or_refusal":
                    nll_val = mean_nlls[i] if mean_nlls[i] is not None else 0.0
                    gate_scores[i] = nll_val
                    if is_abstention(before_texts[i]) or eff_tau is None or nll_val >= eff_tau:
                        trigger_idx.append(i)

        # Additive injection pass only on triggered items
        patched_texts: dict[int, str] = {}
        for start in range(0, len(trigger_idx), batch_size):
            chunk = trigger_idx[start : start + batch_size]
            chunk_prompts = [prompts[i] for i in chunk]
            chunk_spans = [patch_spans[i] for i in chunk]
            chunk_vecs = (deltas[chunk] * item_alphas[chunk, None]).astype(np.float32)
            res = recipient.run_batch(
                chunk_prompts,
                chunk_spans,
                max_new_tokens=max_new_tokens,
                patch=(self.recipient_layer, chunk_vecs),
                patch_span=patch_span,
                patch_mode="add",
                prefix_mask=prefix_mask,
            )
            for idx, r in zip(chunk, res, strict=True):
                patched_texts[idx] = r.text.strip()

        out: list[SubjectServeResult] = []
        for i in range(n):
            injected = i in patched_texts
            out.append(
                SubjectServeResult(
                    prompt=prompts[i],
                    subject=norm_subjects[i],
                    before=before_texts[i],
                    after=patched_texts[i] if injected else before_texts[i],
                    first_token_prob=probs[i],
                    in_bank=bool(found_mask[i]),
                    injected=injected,
                    alpha=float(item_alphas[i]) if injected else (0.0 if alpha_schedule != "fixed" else eff_alpha),
                    layer=self.recipient_layer,
                    matched_span=patch_spans[i] if bool(found_mask[i]) else None,
                    mean_nll=mean_nlls[i],
                    gate_score=gate_scores[i],
                )
            )
        return out

    def _filter_matches_with_context_gate(
        self,
        recipient: HFModelAdapter,
        prompts: Sequence[str],
        matches_per_prompt: list[list[SubjectMatch]],
        *,
        context_gate: ContextGatedMatcher,
        mode: ContextGateMode = "hybrid",
        threshold: float | None = None,
        batch_size: int = 16,
    ) -> list[list[SubjectMatch]]:
        """Filter lexical candidate matches using live hidden-state context gating (R18c)."""
        # Collect ambiguous (prompt_idx, match_idx, prompt, surface) needing hidden-state extraction
        need_eval: list[tuple[int, int, str, str]] = []
        accepted_flags: list[list[bool]] = [[False] * len(ms) for ms in matches_per_prompt]
        for pi, (prompt, ms) in enumerate(zip(prompts, matches_per_prompt)):
            for mi, m in enumerate(ms):
                if mode == "hybrid" and context_gate.always_accept_qualified and is_qualified_symbol(m.surface):
                    accepted_flags[pi][mi] = True
                else:
                    need_eval.append((pi, mi, prompt, m.surface))

        if need_eval:
            for s in range(0, len(need_eval), batch_size):
                chunk = need_eval[s : s + batch_size]
                res = recipient.run_batch(
                    [c[2] for c in chunk],
                    [c[3] for c in chunk],
                    max_new_tokens=0,
                    extract_layers=[self.recipient_layer],
                )
                for (pi, mi, _, _), r in zip(chunk, res, strict=True):
                    assert r.keys is not None
                    h = r.keys[self.recipient_layer]
                    dec = context_gate.decide(matches_per_prompt[pi][mi], h, mode=mode, threshold=threshold)
                    accepted_flags[pi][mi] = bool(dec.accepted)

        return [
            [m for m, ok in zip(ms, flags) if ok]
            for ms, flags in zip(matches_per_prompt, accepted_flags)
        ]

    def serve_prompts(
        self,
        recipient: HFModelAdapter,
        prompts: Sequence[str],
        *,
        matcher: SubjectMatcher | None = None,
        context_gate: ContextGatedMatcher | None = None,
        context_gate_mode: ContextGateMode = "hybrid",
        context_gate_threshold: float | None = None,
        mention_policy: ServeMentionPolicy = "last",
        max_new_tokens: int = 8,
        alpha: float | None = None,
        confidence_threshold: float | None = _UNSET,
        gate: GateMode = "first_token_prob",
        inhook_gate: InHookUncertaintyGate | None = None,
        alpha_schedule: AlphaSchedule = "fixed",
        alpha_gamma: float = 0.5,
        patch_span: PatchSpan = "last",
        batch_size: int = 16,
        prefix_mask: bool = False,
        return_before: bool = True,
    ) -> list[SubjectServeResult]:
        """Automatically detect banked entities in ``prompts`` and serve with zero oracle subject labels.

        When ``mention_policy="all"``, every recognized banked entity in a prompt is
        injected at its own subject span simultaneously in one forward pass.
        When ``context_gate`` is provided, polysemous lexical matches are filtered via
        live hidden-state context gating before injection (R18c).
        """
        if not prompts:
            return []
        if matcher is None:
            if context_gate is not None:
                matcher = context_gate.matcher
            else:
                if self._default_matcher is None:
                    self._default_matcher = self.build_matcher()
                matcher = self._default_matcher

        if mention_policy == "all":
            return self._serve_prompts_multi_entity(
                recipient,
                prompts,
                matcher=matcher,
                context_gate=context_gate,
                context_gate_mode=context_gate_mode,
                context_gate_threshold=context_gate_threshold,
                max_new_tokens=max_new_tokens,
                alpha=alpha,
                confidence_threshold=confidence_threshold,
                gate=gate,
                inhook_gate=inhook_gate,
                alpha_schedule=alpha_schedule,
                alpha_gamma=alpha_gamma,
                patch_span=patch_span,
                prefix_mask=prefix_mask,
                batch_size=batch_size,
                return_before=return_before,
            )

        matches_per_prompt: list[list[SubjectMatch]] = []
        for p in prompts:
            if context_gate is not None:
                matches_per_prompt.append(matcher.find_all(p))
            else:
                m = matcher.match(p, policy=mention_policy)
                matches_per_prompt.append([m] if m is not None else [])
        if context_gate is not None:
            matches_per_prompt = self._filter_matches_with_context_gate(
                recipient,
                prompts,
                matches_per_prompt,
                context_gate=context_gate,
                mode=context_gate_mode,
                threshold=context_gate_threshold,
                batch_size=batch_size,
            )

        detected_subjects: list[str] = []
        detected_spans: list[str | None] = []
        for ms in matches_per_prompt:
            if not ms:
                detected_subjects.append("")
                detected_spans.append(None)
            else:
                if mention_policy == "last":
                    chosen = ms[-1]
                elif mention_policy == "first":
                    chosen = ms[0]
                elif mention_policy == "longest":
                    chosen = max(ms, key=lambda x: (x.end - x.start, x.start))
                else:
                    chosen = ms[-1]
                detected_subjects.append(chosen.subject)
                detected_spans.append(chosen.surface)
        return self.serve_batch(
            recipient,
            prompts,
            detected_subjects,
            max_new_tokens=max_new_tokens,
            alpha=alpha,
            confidence_threshold=confidence_threshold,
            gate=gate,
            inhook_gate=inhook_gate,
            alpha_schedule=alpha_schedule,
            alpha_gamma=alpha_gamma,
            patch_span=patch_span,
            surface_spans=detected_spans,
            batch_size=batch_size,
            prefix_mask=prefix_mask,
            return_before=return_before,
        )

    def _serve_prompts_multi_entity(
        self,
        recipient: HFModelAdapter,
        prompts: Sequence[str],
        *,
        matcher: SubjectMatcher,
        context_gate: ContextGatedMatcher | None = None,
        context_gate_mode: ContextGateMode = "hybrid",
        context_gate_threshold: float | None = None,
        max_new_tokens: int,
        alpha: float | None,
        confidence_threshold: float | None,
        gate: GateMode,
        inhook_gate: InHookUncertaintyGate | None = None,
        alpha_schedule: AlphaSchedule = "fixed",
        alpha_gamma: float = 0.5,
        patch_span: PatchSpan = "last",
        prefix_mask: bool = False,
        batch_size: int,
        return_before: bool,
    ) -> list[SubjectServeResult]:
        if gate not in _VALID_GATES:
            raise ValueError(f"Unknown gate mode {gate!r}; expected one of {_VALID_GATES}.")
        if alpha_schedule not in _VALID_ALPHA_SCHEDULES:
            raise ValueError(
                f"Unknown alpha_schedule {alpha_schedule!r}; expected one of {_VALID_ALPHA_SCHEDULES}."
            )
        if patch_span not in _VALID_PATCH_SPANS:
            raise ValueError(f"Unknown patch_span {patch_span!r}; expected one of {_VALID_PATCH_SPANS}.")
        if gate == "inhook_probe":
            if inhook_gate is None:
                raise ValueError("gate='inhook_probe' requires an InHookUncertaintyGate via inhook_gate=...")
            if inhook_gate.layer != self.recipient_layer or inhook_gate.hidden_size != self.hidden_size:
                raise ValueError(
                    f"inhook_gate (layer={inhook_gate.layer}, hidden={inhook_gate.hidden_size}) "
                    f"must match bank (layer={self.recipient_layer}, hidden={self.hidden_size})."
                )
        eff_alpha = self.alpha if alpha is None else float(alpha)
        eff_tau = self.confidence_threshold if confidence_threshold is _UNSET else confidence_threshold
        n = len(prompts)

        matches_per_prompt = [matcher.find_all(p) for p in prompts]
        if context_gate is not None:
            matches_per_prompt = self._filter_matches_with_context_gate(
                recipient,
                prompts,
                matches_per_prompt,
                context_gate=context_gate,
                mode=context_gate_mode,
                threshold=context_gate_threshold,
                batch_size=batch_size,
            )
        has_match = [len(ms) > 0 for ms in matches_per_prompt]

        if gate == "inhook_probe":
            assert inhook_gate is not None
            before_texts = [""] * n
            probs = [0.0] * n
            mean_nlls: list[float | None] = [None] * n
            if return_before:
                for start in range(0, n, batch_size):
                    chunk = list(range(start, min(start + batch_size, n)))
                    res = recipient.run_batch(
                        [prompts[i] for i in chunk],
                        [prompts[i][-1:] for i in chunk],
                        max_new_tokens=max_new_tokens,
                        position="last",
                    )
                    for i, r in zip(chunk, res, strict=True):
                        before_texts[i] = r.text.strip()
                        probs[i] = float(r.first_token_prob) if r.first_token_prob is not None else 0.0
                        mean_nlls[i] = r.mean_nll

            after_texts = [""] * n
            pred_p1s = [0.0] * n
            used_alphas = [0.0] * n
            for start in range(0, n, batch_size):
                chunk = list(range(start, min(start + batch_size, n)))
                c_prompts = [prompts[i] for i in chunk]
                c_patches: list[list[tuple[str, NDArray[np.float32], int, int]]] = []
                for i in chunk:
                    ep: list[tuple[str, NDArray[np.float32], int, int]] = []
                    for m in matches_per_prompt[i]:
                        dv = self.lookup(m.subject)
                        if dv is not None:
                            ep.append((m.surface, dv, m.start, m.end))
                    c_patches.append(ep)
                res_g, p1_g, a_g = recipient.run_batch_inhook_gated(
                    c_prompts,
                    c_patches,
                    layer=self.recipient_layer,
                    w_last=inhook_gate.w_last,
                    w_subj=inhook_gate.w_subj,
                    bias=inhook_gate.bias,
                    alpha=eff_alpha,
                    alpha_schedule=alpha_schedule,
                    alpha_gamma=alpha_gamma,
                    confidence_threshold=eff_tau,
                    patch_span=patch_span,
                    max_new_tokens=max_new_tokens,
                )
                for i, r, ph, ah in zip(chunk, res_g, p1_g, a_g, strict=True):
                    after_texts[i] = r.text.strip()
                    pred_p1s[i] = float(ph)
                    used_alphas[i] = float(ah)
                    if not return_before:
                        probs[i] = float(r.first_token_prob) if r.first_token_prob is not None else 0.0
                        mean_nlls[i] = r.mean_nll

            return [
                SubjectServeResult(
                    prompt=prompts[i],
                    subject=", ".join(m.subject for m in matches_per_prompt[i]),
                    before=before_texts[i],
                    after=after_texts[i],
                    first_token_prob=probs[i],
                    in_bank=has_match[i],
                    injected=bool(used_alphas[i] > 1e-4),
                    alpha=float(used_alphas[i]),
                    layer=self.recipient_layer,
                    matched_span=", ".join(m.surface for m in matches_per_prompt[i]) if matches_per_prompt[i] else None,
                    mean_nll=mean_nlls[i],
                    gate_score=pred_p1s[i] if has_match[i] else None,
                )
                for i in range(n)
            ]

        before_texts = [""] * n
        probs = [0.0] * n
        mean_nlls: list[float | None] = [None] * n
        gate_scores: list[float | None] = [None] * n
        item_alphas = np.full(n, eff_alpha, dtype=np.float32)
        trigger_idx: list[int] = []

        if gate == "none" and not return_before:
            trigger_idx = [i for i in range(n) if has_match[i]]
            untrig = [i for i in range(n) if not has_match[i]]
            for start in range(0, len(untrig), batch_size):
                chunk = untrig[start : start + batch_size]
                res = recipient.run_batch(
                    [prompts[i] for i in chunk],
                    [prompts[i][-1:] for i in chunk],
                    max_new_tokens=max_new_tokens,
                    position="last",
                )
                for i, r in zip(chunk, res, strict=True):
                    before_texts[i] = r.text.strip()
                    probs[i] = float(r.first_token_prob) if r.first_token_prob is not None else 0.0
                    mean_nlls[i] = r.mean_nll
        elif gate == "prefill_delta_ratio":
            matched_idx = [i for i in range(n) if has_match[i]]
            for start in range(0, len(matched_idx), batch_size):
                chunk = matched_idx[start : start + batch_size]
                last_surfs = [matches_per_prompt[i][-1].surface for i in chunk]
                res_ex = recipient.run_batch(
                    [prompts[i] for i in chunk],
                    last_surfs,
                    max_new_tokens=0,
                    extract_layers=[self.recipient_layer],
                    position="subject",
                )
                for i, r in zip(chunk, res_ex, strict=True):
                    assert r.keys is not None
                    h_live = np.asarray(r.keys[self.recipient_layer], dtype=np.float64)
                    h_norm = max(float(np.linalg.norm(h_live)), 1e-8)
                    m_last = matches_per_prompt[i][-1]
                    dv = self.lookup(m_last.subject)
                    ratio = float(np.linalg.norm(dv.astype(np.float64)) / h_norm) if dv is not None else 0.0
                    gate_scores[i] = ratio
                    if eff_tau is None or ratio >= eff_tau:
                        trigger_idx.append(i)
            trig_set = set(trigger_idx)
            need_base = list(range(n)) if return_before else [i for i in range(n) if i not in trig_set]
            for start in range(0, len(need_base), batch_size):
                chunk = need_base[start : start + batch_size]
                res = recipient.run_batch(
                    [prompts[i] for i in chunk],
                    [prompts[i][-1:] for i in chunk],
                    max_new_tokens=max_new_tokens,
                    position="last",
                )
                for i, r in zip(chunk, res, strict=True):
                    before_texts[i] = r.text.strip()
                    probs[i] = float(r.first_token_prob) if r.first_token_prob is not None else 0.0
                    mean_nlls[i] = r.mean_nll
        else:
            for start in range(0, n, batch_size):
                chunk = list(range(start, min(start + batch_size, n)))
                res = recipient.run_batch(
                    [prompts[i] for i in chunk],
                    [prompts[i][-1:] for i in chunk],
                    max_new_tokens=max_new_tokens,
                    position="last",
                )
                for i, r in zip(chunk, res, strict=True):
                    before_texts[i] = r.text.strip()
                    probs[i] = float(r.first_token_prob) if r.first_token_prob is not None else 0.0
                    mean_nlls[i] = r.mean_nll
            for i in range(n):
                if not has_match[i]:
                    continue
                if gate == "none":
                    gate_scores[i] = 1.0
                    trigger_idx.append(i)
                elif gate == "first_token_prob":
                    gate_scores[i] = probs[i]
                    if alpha_schedule != "fixed":
                        mid = 0.5 if eff_tau is None else float(eff_tau)
                        sa = _scheduled_alpha(
                            probs[i], eff_alpha, alpha_schedule, gamma=alpha_gamma, midpoint=mid
                        )
                        item_alphas[i] = sa
                        if sa > 1e-4:
                            trigger_idx.append(i)
                    elif eff_tau is None or probs[i] < eff_tau:
                        trigger_idx.append(i)
                elif gate == "nll_or_refusal":
                    nv = mean_nlls[i] if mean_nlls[i] is not None else 0.0
                    gate_scores[i] = nv
                    if is_abstention(before_texts[i]) or eff_tau is None or nv >= eff_tau:
                        trigger_idx.append(i)

        patched_texts: dict[int, str] = {}
        for start in range(0, len(trigger_idx), batch_size):
            chunk = trigger_idx[start : start + batch_size]
            c_prompts = [prompts[i] for i in chunk]
            c_patches_add: list[list[tuple[str, NDArray[np.float32], int, int]]] = []
            for i in chunk:
                ep_a: list[tuple[str, NDArray[np.float32], int, int]] = []
                ai = float(item_alphas[i])
                for m in matches_per_prompt[i]:
                    dv = self.lookup(m.subject)
                    if dv is not None:
                        ep_a.append((m.surface, (ai * dv).astype(np.float32), m.start, m.end))
                c_patches_add.append(ep_a)
            res = recipient.run_batch_multi_entity_add(
                c_prompts,
                c_patches_add,
                layer=self.recipient_layer,
                max_new_tokens=max_new_tokens,
                patch_span=patch_span,
                prefix_mask=prefix_mask,
            )
            for idx_i, r in zip(chunk, res, strict=True):
                patched_texts[idx_i] = r.text.strip()

        out: list[SubjectServeResult] = []
        for i in range(n):
            ms = matches_per_prompt[i]
            injected = i in patched_texts
            out.append(
                SubjectServeResult(
                    prompt=prompts[i],
                    subject=", ".join(m.subject for m in ms),
                    before=before_texts[i],
                    after=patched_texts[i] if injected else before_texts[i],
                    first_token_prob=probs[i],
                    in_bank=has_match[i],
                    injected=injected,
                    alpha=float(item_alphas[i]) if injected else (0.0 if alpha_schedule != "fixed" else eff_alpha),
                    layer=self.recipient_layer,
                    matched_span=", ".join(m.surface for m in ms) if ms else None,
                    mean_nll=mean_nlls[i],
                    gate_score=gate_scores[i],
                )
            )
        return out

    def serve(
        self,
        recipient: HFModelAdapter,
        prompt: str,
        subject: str | None = None,
        *,
        matcher: SubjectMatcher | None = None,
        mention_policy: ServeMentionPolicy = "last",
        max_new_tokens: int = 8,
        alpha: float | None = None,
        confidence_threshold: float | None = _UNSET,
        gate: GateMode = "first_token_prob",
        inhook_gate: InHookUncertaintyGate | None = None,
        alpha_schedule: AlphaSchedule = "fixed",
        alpha_gamma: float = 0.5,
        patch_span: PatchSpan = "last",
        prefix_mask: bool = False,
        return_before: bool = True,
    ) -> SubjectServeResult:
        """Serve a single prompt with the donor absent (auto-matching if ``subject is None``)."""
        if subject is None:
            return self.serve_prompts(
                recipient,
                [prompt],
                matcher=matcher,
                mention_policy=mention_policy,
                max_new_tokens=max_new_tokens,
                alpha=alpha,
                confidence_threshold=confidence_threshold,
                gate=gate,
                inhook_gate=inhook_gate,
                alpha_schedule=alpha_schedule,
                alpha_gamma=alpha_gamma,
                patch_span=patch_span,
                batch_size=1,
                prefix_mask=prefix_mask,
                return_before=return_before,
            )[0]
        return self.serve_batch(
            recipient,
            [prompt],
            [subject],
            max_new_tokens=max_new_tokens,
            alpha=alpha,
            confidence_threshold=confidence_threshold,
            gate=gate,
            inhook_gate=inhook_gate,
            alpha_schedule=alpha_schedule,
            alpha_gamma=alpha_gamma,
            patch_span=patch_span,
            batch_size=1,
            prefix_mask=prefix_mask,
            return_before=return_before,
        )[0]

    def save(self, path: str | Path) -> Path:
        """Save ``SubjectDeltaBank`` to a compressed ``.npz`` archive."""
        p = _npz_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "subject_bank_kind": np.array("subject_delta_bank"),
            "storage": np.array(self.storage),
            "subjects": np.array(json.dumps(self.subjects)),
            "recipient_layer": np.array(self.recipient_layer, dtype=np.int64),
            "hidden_size": np.array(self.hidden_size, dtype=np.int64),
            "alpha": np.array(self.alpha, dtype=np.float64),
            "confidence_threshold": np.array(
                float("nan") if self.confidence_threshold is None else self.confidence_threshold,
                dtype=np.float64,
            ),
            "donor_model": np.array(self.donor_model),
            "recipient_model": np.array(self.recipient_model),
            "donor_layer": np.array(-1 if self.donor_layer is None else self.donor_layer, dtype=np.int64),
            "metadata": np.array(json.dumps(self.metadata)),
            "vectors": self._vectors,
        }
        if self._scales is not None:
            payload["scales"] = self._scales
        if self._pca_mean is not None:
            payload["pca_mean"] = self._pca_mean
        if self._pca_components is not None:
            payload["pca_components"] = self._pca_components
        np.savez_compressed(p, **payload)
        return p

    @classmethod
    def load(cls, path: str | Path) -> SubjectDeltaBank:
        """Load a ``SubjectDeltaBank`` saved with :meth:`save`."""
        with np.load(path, allow_pickle=False) as d:
            storage = str(d["storage"])
            if storage not in _VALID_STORAGE:
                raise ValueError(f"Unrecognized SubjectDeltaBank storage={storage!r}")
            tau_raw = float(d["confidence_threshold"])
            tau = None if np.isnan(tau_raw) else tau_raw
            dl_raw = int(d["donor_layer"])
            dl = None if dl_raw < 0 else dl_raw
            return cls(
                subjects=json.loads(str(d["subjects"])),
                recipient_layer=int(d["recipient_layer"]),
                hidden_size=int(d["hidden_size"]),
                storage=storage,  # type: ignore[arg-type]
                _vectors=np.array(d["vectors"], copy=True),
                _scales=(
                    np.asarray(d["scales"], dtype=np.float16 if storage == "int4" else np.float32)
                    if "scales" in d.files
                    else None
                ),
                _pca_mean=np.asarray(d["pca_mean"], dtype=np.float32) if "pca_mean" in d.files else None,
                _pca_components=np.asarray(d["pca_components"], dtype=np.float32) if "pca_components" in d.files else None,
                alpha=float(d["alpha"]),
                confidence_threshold=tau,
                donor_model=str(d["donor_model"]),
                recipient_model=str(d["recipient_model"]),
                donor_layer=dl,
                metadata=json.loads(str(d["metadata"])),
            )
