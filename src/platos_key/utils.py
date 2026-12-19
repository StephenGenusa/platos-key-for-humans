"""Shared utility helpers for the sidecar pipeline."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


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
