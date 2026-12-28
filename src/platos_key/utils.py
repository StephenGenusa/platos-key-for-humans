"""Shared utility helpers for activation hygiene and the sidecar pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


def filter_norm_outliers(
    keys: dict[int, NDArray[np.floating]],
    *,
    max_norm_ratio: float = 5.0,
) -> NDArray[np.bool_]:
    """Return boolean mask of non-outlier rows across all extracted layers.

    Models without an automatic BOS token (e.g., Qwen2.5) place a massive
    attention-sink activation (~10,000 norm vs. ~50 median) on token position 0.
    Prompts starting with a single-token subject hit this sink and would corrupt
    Procrustes SVD and Frobenius scale unless filtered.
    """
    mask: NDArray[np.bool_] | None = None
    for mat in keys.values():
        norms = np.linalg.norm(mat.astype(np.float64), axis=1)
        med = float(np.median(norms))
        cur = norms <= (max_norm_ratio * med) if med > 0.0 else np.ones(len(norms), dtype=bool)
        mask = cur if mask is None else (mask & cur)
    assert mask is not None
    return mask


def filter_position_mask(
    positions: ArrayLike,
    *,
    exclude_positions: Sequence[int] = (0, 1),
) -> NDArray[np.bool_]:
    """Return boolean mask keeping tokens whose sequence index is not in ``exclude_positions``.

    Excludes position 0 (and optionally position 1) where no-BOS transformers
    concentrate attention-sink activations.
    """
    pos = np.asarray(positions, dtype=np.int64)
    if pos.ndim != 1:
        raise ValueError(f"positions must be 1D, got shape {pos.shape}")
    excluded = {int(p) for p in exclude_positions}
    if not excluded:
        return np.ones(pos.shape[0], dtype=np.bool_)
    return np.asarray([int(p) not in excluded for p in pos], dtype=np.bool_)


@dataclass(frozen=True)
class CoordinateOutlierReport:
    """Audit summary for single-coordinate variance spikes and token-RMS outliers."""

    max_var_share: float
    outlier_dims: tuple[int, ...]
    tok_rms_outliers: NDArray[np.bool_]
    needs_clamping: bool
    var_shares: NDArray[np.float64]


def audit_coordinate_outliers(
    states: ArrayLike,
    *,
    max_var_share: float = 0.25,
    max_tok_rms: float = 40.0,
) -> CoordinateOutlierReport:
    """Detect single-coordinate variance dominance (Gemma-3 / Apertus) and RMS spikes.

    Args:
        states: Activation matrix of shape ``(N, d)``.
        max_var_share: Fraction of total variance above which a single coordinate is
            flagged as an outlier dimension.
        max_tok_rms: Per-token RMS threshold above which a row is flagged.
    """
    arr = np.asarray(states, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError(f"states must be 2D (N>=2, d), got shape {arr.shape}")
    if not (0.0 < max_var_share <= 1.0):
        raise ValueError(f"max_var_share must be in (0, 1], got {max_var_share}")
    if max_tok_rms <= 0.0:
        raise ValueError(f"max_tok_rms must be positive, got {max_tok_rms}")

    variances = np.var(arr, axis=0)
    total_var = float(np.sum(variances))
    if total_var > 0.0:
        var_shares = variances / total_var
    else:
        var_shares = np.zeros(arr.shape[1], dtype=np.float64)

    outlier_dims = tuple(int(i) for i in np.flatnonzero(var_shares > float(max_var_share)))
    max_share = float(np.max(var_shares)) if var_shares.size > 0 else 0.0
    tok_rms = np.sqrt(np.mean(arr ** 2, axis=1))
    tok_rms_outliers = (tok_rms > float(max_tok_rms)).astype(np.bool_)

    return CoordinateOutlierReport(
        max_var_share=max_share,
        outlier_dims=outlier_dims,
        tok_rms_outliers=tok_rms_outliers,
        needs_clamping=bool(len(outlier_dims) > 0),
        var_shares=var_shares,
    )


def clamp_coordinate_outliers(
    states: ArrayLike,
    *,
    percentile: float = 99.5,
    dims: Sequence[int] | None = None,
    max_var_share: float = 0.25,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Symmetrically clamp outlier coordinates by ``percentile`` of absolute magnitude.

    Clean dimensions are left bit-identical. When ``dims`` is ``None``, outlier
    dimensions are identified via ``audit_coordinate_outliers(states, max_var_share=...)``.
    """
    arr = np.asarray(states, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError(f"states must be 2D (N>=2, d), got shape {arr.shape}")
    if not (50.0 <= float(percentile) <= 100.0):
        raise ValueError(f"percentile must be in [50, 100], got {percentile}")

    if dims is None:
        report = audit_coordinate_outliers(arr, max_var_share=max_var_share)
        target_dims = list(report.outlier_dims)
    else:
        target_dims = sorted({int(d) for d in dims})
        for d_idx in target_dims:
            if not (0 <= d_idx < arr.shape[1]):
                raise ValueError(f"dim {d_idx} out of range [0, {arr.shape[1]})")

    out = arr.copy()
    thresholds: dict[int, float] = {}
    n_clamped_entries = 0
    for d_idx in target_dims:
        col = out[:, d_idx]
        cap = float(np.percentile(np.abs(col), float(percentile)))
        thresholds[d_idx] = cap
        clipped = np.clip(col, -cap, cap)
        n_clamped_entries += int(np.sum(clipped != col))
        out[:, d_idx] = clipped

    info: dict[str, Any] = {
        "clamped_dims": target_dims,
        "percentile": float(percentile),
        "thresholds": thresholds,
        "n_clamped_entries": n_clamped_entries,
    }
    return out, info
