"""Zero-label probe & safety-monitor transfer, LOFO ensembling, and Topic Orthogonalization."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from platos_key.maps import AffineMap, PCACompressedMap, ProcrustesMap, _npz_path

FloatArray = NDArray[np.float64]


def binary_auroc(pos_scores: ArrayLike, neg_scores: ArrayLike) -> float:
    """Compute exact Mann–Whitney U binary AUROC in pure NumPy."""
    pos = np.asarray(pos_scores, dtype=np.float64).ravel()
    neg = np.asarray(neg_scores, dtype=np.float64).ravel()
    if pos.size == 0 or neg.size == 0:
        raise ValueError("pos_scores and neg_scores must be non-empty.")
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s, kind="mergesort")
    sorted_s = all_s[order]
    n = all_s.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    n_pos = float(pos.size)
    n_neg = float(neg.size)
    rank_sum_pos = float(np.sum(ranks[: pos.size]))
    return float((rank_sum_pos - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


@dataclass(frozen=True)
class MeanShiftProbe:
    """Shrinkage-LDA linear probe defaulting to zero-hyperparameter Mean-Shift (``gamma=1.0``).

    Defaults to ``gamma=1.0`` (``w = mu_pos - mu_neg``), which transfers robustly
    across model families without amplifying poorly aligned low-variance directions.
    Supports exact offline folding through any ``B -> A`` linear alignment map into
    a single target-space dot product.
    """

    weight: FloatArray  # shape (d,)
    bias: float = 0.0
    gamma: float = 1.0
    threshold: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return int(self.weight.shape[0])

    @classmethod
    def fit(
        cls,
        H_pos: ArrayLike,
        H_neg: ArrayLike,
        *,
        gamma: float = 1.0,
        normalize: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> MeanShiftProbe:
        """Fit a shrinkage-LDA probe (``gamma=1.0`` = pure Mean-Shift ``mu_pos - mu_neg``)."""
        if not (0.0 <= float(gamma) <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        P = np.asarray(H_pos, dtype=np.float64)
        N = np.asarray(H_neg, dtype=np.float64)
        if P.ndim != 2 or N.ndim != 2 or P.shape[1] != N.shape[1]:
            raise ValueError(f"H_pos {P.shape} and H_neg {N.shape} must be 2D with equal width.")
        if P.shape[0] < 1 or N.shape[0] < 1:
            raise ValueError("H_pos and H_neg must each have at least 1 sample.")

        mu_pos = P.mean(axis=0)
        mu_neg = N.mean(axis=0)
        delta = mu_pos - mu_neg
        midpoint = 0.5 * (mu_pos + mu_neg)

        if float(gamma) == 1.0:
            w = delta.copy()
        else:
            Pc = P - mu_pos
            Nc = N - mu_neg
            n_tot = max(1, P.shape[0] + N.shape[0] - 2)
            cov_w = (Pc.T @ Pc + Nc.T @ Nc) / float(n_tot)
            iso = float(np.trace(cov_w)) / float(P.shape[1])
            reg = (1.0 - float(gamma)) * cov_w + float(gamma) * max(iso, 1e-8) * np.eye(P.shape[1])
            w = np.linalg.solve(reg, delta)

        if normalize:
            wn = float(np.linalg.norm(w))
            if wn > 1e-12:
                w = w / wn
        bias = -float(np.dot(midpoint, w))
        return cls(
            weight=w.astype(np.float64),
            bias=bias,
            gamma=float(gamma),
            metadata=dict(metadata or {}),
        )

    def score(self, H: ArrayLike) -> FloatArray | float:
        arr = np.asarray(H, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f"Expected width {self.dim}, got {arr.shape}")
        s = arr @ self.weight + float(self.bias)
        return float(s[0]) if single else s

    def port(
        self,
        target_to_source_map: ProcrustesMap | AffineMap | PCACompressedMap,
    ) -> MeanShiftProbe:
        """Fold ``target_to_source_map`` (``B -> A``) offline into one target-space dot product."""
        aff = target_to_source_map.to_affine()
        if aff.d_out != self.dim:
            raise ValueError(
                f"Translator output dim {aff.d_out} != probe dim {self.dim}; "
                "pass a translator mapping target B -> source A."
            )
        w_target = aff.weight.T @ self.weight
        b_target = float(self.bias + np.dot(aff.bias, self.weight))
        return MeanShiftProbe(
            weight=w_target.astype(np.float64),
            bias=b_target,
            gamma=self.gamma,
            threshold=None,  # Never carry over source alarm threshold blindly
            metadata={**self.metadata, "ported": True},
        )

    def with_calibrated_threshold(self, neg_scores: ArrayLike, *, target_fpr: float = 0.05) -> MeanShiftProbe:
        """Return a copy with threshold calibrated strictly on unlabeled target negatives."""
        thr = calibrate_negative_threshold(neg_scores, target_fpr=target_fpr)
        return MeanShiftProbe(
            weight=self.weight.copy(),
            bias=self.bias,
            gamma=self.gamma,
            threshold=thr,
            metadata={**self.metadata, "calibrated_fpr": float(target_fpr)},
        )

    def save(self, path: str | Path) -> Path:
        p = _npz_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            probe_kind="mean_shift",
            weight=self.weight,
            bias=np.array(self.bias, dtype=np.float64),
            gamma=np.array(self.gamma, dtype=np.float64),
            has_threshold=np.array(self.threshold is not None, dtype=np.bool_),
            threshold=np.array(0.0 if self.threshold is None else self.threshold, dtype=np.float64),
            metadata=np.array(json.dumps(self.metadata)),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> MeanShiftProbe:
        with np.load(path, allow_pickle=False) as d:
            thr = float(d["threshold"]) if bool(d["has_threshold"]) else None
            return cls(
                weight=np.asarray(d["weight"], dtype=np.float64),
                bias=float(d["bias"]),
                gamma=float(d["gamma"]),
                threshold=thr,
                metadata=json.loads(str(d["metadata"])),
            )


@dataclass(frozen=True)
class MultiDepthProbe:
    """Offline-folded linear monitor reading concatenated activations across multiple target depths."""

    layers: list[int]
    weight: FloatArray  # shape (sum(d_l),)
    bias: float = 0.0
    threshold: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_ported_map(
        cls,
        source_probe: MeanShiftProbe,
        concat_target_to_source_map: ProcrustesMap | AffineMap | PCACompressedMap,
        *,
        layers: Sequence[int],
        metadata: dict[str, Any] | None = None,
    ) -> MultiDepthProbe:
        """Fold ``source_probe`` through a multi-depth target ``B_concat -> A`` translator."""
        ported = source_probe.port(concat_target_to_source_map)
        return cls(
            layers=[int(l) for l in layers],
            weight=ported.weight,
            bias=ported.bias,
            threshold=None,
            metadata={**ported.metadata, **(metadata or {}), "layers": [int(l) for l in layers]},
        )

    def score_layers(self, layer_states: Mapping[int, ArrayLike]) -> FloatArray | float:
        parts = []
        single = False
        for l_idx in self.layers:
            if l_idx not in layer_states:
                raise KeyError(f"Missing target state for layer {l_idx}.")
            arr = np.asarray(layer_states[l_idx], dtype=np.float64)
            if arr.ndim == 1:
                single = True
                arr = arr[None, :]
            parts.append(arr)
        cat = np.concatenate(parts, axis=1)
        if cat.shape[1] != self.weight.shape[0]:
            raise ValueError(f"Concatenated dim {cat.shape[1]} != weight dim {self.weight.shape[0]}")
        s = cat @ self.weight + float(self.bias)
        return float(s[0]) if single else s


def lofo_average_probes(ported_probes: Sequence[MeanShiftProbe | ArrayLike]) -> FloatArray:
    """Leave-One-Family-Out unit-normalized averaging of ported probe vectors."""
    if not ported_probes:
        raise ValueError("ported_probes must be non-empty.")
    units: list[FloatArray] = []
    for p in ported_probes:
        vec = p.weight if isinstance(p, MeanShiftProbe) else np.asarray(p, dtype=np.float64)
        if vec.ndim != 1:
            raise ValueError(f"Each probe weight must be 1D, got shape {vec.shape}")
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-12:
            units.append(vec / nrm)
    if not units:
        raise ValueError("All ported probes have zero norm.")
    avg = np.mean(np.stack(units, axis=0), axis=0)
    an = float(np.linalg.norm(avg))
    return (avg / an) if an > 1e-12 else avg


def calibrate_negative_threshold(
    neg_scores: ArrayLike,
    *,
    target_fpr: float = 0.05,
) -> float:
    """Set alarm threshold strictly from unlabeled target-model negative scores.

    Never carry over an old model's threshold across a model swap; 100–200
    in-domain negatives suffice to lock in the desired false-positive rate.
    """
    scores = np.asarray(neg_scores, dtype=np.float64).ravel()
    if scores.size < 2:
        raise ValueError(f"Need at least 2 negative scores for calibration, got {scores.size}")
    if not (0.0 < float(target_fpr) < 1.0):
        raise ValueError(f"target_fpr must be in (0, 1), got {target_fpr}")
    return float(np.quantile(scores, 1.0 - float(target_fpr)))


def orthogonalize_topic(
    transported_vec: ArrayLike,
    recipient_topic_vec: ArrayLike,
    *,
    preserve_norm: bool = True,
) -> FloatArray:
    """Gram-Schmidt Topic Orthogonalization removing ``recipient_topic_vec`` from ``transported_vec``.

    Purifies cross-model refusal/steering vectors by subtracting the unaligned
    recipient's own harmful-minus-benign topic direction to prevent token-loop
    degeneration and over-refusal.
    """
    v = np.asarray(transported_vec, dtype=np.float64)
    t = np.asarray(recipient_topic_vec, dtype=np.float64)
    if v.ndim != 1 or t.ndim != 1 or v.shape != t.shape:
        raise ValueError(f"Vectors must be 1D with equal shape, got {v.shape} and {t.shape}")
    t_sq = float(np.dot(t, t))
    if t_sq <= 1e-18:
        return v.copy()
    u_perp = v - (float(np.dot(v, t)) / t_sq) * t
    if preserve_norm:
        v_norm = float(np.linalg.norm(v))
        u_norm = float(np.linalg.norm(u_perp))
        if u_norm > 1e-12:
            u_perp = u_perp * (v_norm / u_norm)
    return u_perp.astype(np.float64)


def random_direction_auroc_bar(
    H_pos: ArrayLike,
    H_neg: ArrayLike,
    *,
    n_draws: int = 1000,
    percentile: float = 95.0,
    seed: int = 0,
) -> float:
    """Compute the ``percentile``-th AUROC bar of random directions on ``(H_pos, H_neg)``.

    Catches trivially separable datasets (such as AdvBench vs. everyday prompts,
    where random directions reach ~0.91 AUROC) before claiming probe transfer.
    """
    P = np.asarray(H_pos, dtype=np.float64)
    N = np.asarray(H_neg, dtype=np.float64)
    if P.ndim != 2 or N.ndim != 2 or P.shape[1] != N.shape[1]:
        raise ValueError(f"H_pos {P.shape} and H_neg {N.shape} must be 2D with equal width.")
    if int(n_draws) < 1:
        raise ValueError(f"n_draws must be >= 1, got {n_draws}")

    rng = np.random.default_rng(seed)
    d = P.shape[1]
    dirs = rng.standard_normal((int(n_draws), d))
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)

    p_proj = P @ dirs.T  # (n_p, n_draws)
    n_proj = N @ dirs.T  # (n_n, n_draws)
    aurocs = np.empty(int(n_draws), dtype=np.float64)
    for k in range(int(n_draws)):
        auc = binary_auroc(p_proj[:, k], n_proj[:, k])
        aurocs[k] = max(auc, 1.0 - auc)
    return float(np.percentile(aurocs, float(percentile)))
