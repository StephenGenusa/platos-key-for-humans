"""Unpaired cross-model alignment via FastICA + Co-Activation QAP + Mutual-NN Procrustes.

Zero-pair representation alignment workflow:
1. PCA whitening into a shared k-dimensional subspace.
2. Symmetric log-cosh FastICA to recover non-Gaussian concept axes up to permutation/sign.
3. Co-activation graph construction (``corr(S^2)`` with zeroed diagonal) and multi-start
   FAQ Quadratic Assignment (``scipy.optimize.quadratic_assignment``) to align axes.
4. Initial orthogonal Procrustes fit from matched mixing vectors in ambient space,
   followed by coarse-to-fine iterative mutual-nearest-neighbor Procrustes refinement.
5. Unsupervised mutual-NN confidence scoring calibrated against Haar random rotations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import quadratic_assignment

from platos_key.maps import FloatArray, KeyMap, ProcrustesMap, random_semi_orthogonal

IntArray = NDArray[np.int64]


@dataclass
class UnpairedAlignmentResult:
    """Result of unpaired cross-model Procrustes alignment."""

    key_map: ProcrustesMap
    confidence: float
    haar_p999: float
    axis_permutation: IntArray
    n_trusted_dirs: int
    metadata: dict[str, Any] = field(default_factory=dict)


def _pca_whiten(Z: FloatArray, k: int) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Center and whiten Z into its top-k principal subspace.

    Returns ``(Z_white, mean, V_k, std_k)`` where ``Z_c ≈ Z_white @ diag(std_k) @ V_k``.
    """
    Z = np.asarray(Z, dtype=np.float64)
    n, _d = Z.shape
    mean = Z.mean(axis=0)
    Zc = Z - mean
    _u, s, vt = np.linalg.svd(Zc, full_matrices=False)
    v_k = vt[:k]
    std_k = np.maximum(s[:k] / np.sqrt(max(1, n - 1)), 1e-8)
    z_white = (Zc @ v_k.T) / std_k[None, :]
    return z_white, mean, v_k, std_k


def _sym_decorrelate(W: FloatArray) -> FloatArray:
    """Closest orthogonal matrix to W via symmetric polar factor (SVD)."""
    u, _s, vt = np.linalg.svd(W, full_matrices=False)
    return u @ vt


def _fastica_symmetric(
    Z_white: FloatArray,
    *,
    max_iter: int = 300,
    tol: float = 1e-6,
    seed: int = 0,
) -> tuple[FloatArray, FloatArray]:
    """Symmetric log-cosh FastICA on whitened data ``(N, k)``.

    Returns ``(S, W)`` with ``S = Z_white @ W.T``, ``W`` orthogonal ``(k, k)``,
    and each component canonically oriented to non-negative skewness.
    """
    n, k = Z_white.shape
    rng = np.random.default_rng(seed)
    W = _sym_decorrelate(rng.standard_normal((k, k)))

    for _ in range(max_iter):
        wx = Z_white @ W.T
        g = np.tanh(wx)
        gp = 1.0 - g * g
        w_new = (g.T @ Z_white) / float(n) - np.mean(gp, axis=0)[:, None] * W
        w_new = _sym_decorrelate(w_new)
        lim = float(np.max(1.0 - np.abs(np.sum(w_new * W, axis=1))))
        W = w_new
        if lim < tol:
            break

    S = Z_white @ W.T
    skew = np.mean(S**3, axis=0)
    signs = np.where(skew < 0.0, -1.0, 1.0)
    S = S * signs[None, :]
    W = W * signs[:, None]
    return S, W


def _coactivation_graph(S: FloatArray) -> FloatArray:
    """Pearson correlation matrix of squared ICA activations ``S^2`` with zeroed diagonal."""
    s2 = S * S
    s2_c = s2 - s2.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(s2_c, axis=0, keepdims=True)
    s2_unit = s2_c / np.maximum(norms, 1e-12)
    corr = s2_unit.T @ s2_unit
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 0.0)
    return corr


def _solve_coactivation_qap(
    A: FloatArray,
    B: FloatArray,
    *,
    n_restarts: int = 10,
    seed: int = 0,
) -> IntArray:
    """Maximize ``trace(A @ P @ B.T @ P.T)`` via multi-start FAQ quadratic assignment."""
    rng = np.random.default_rng(seed)
    k = A.shape[0]
    best_perm = np.arange(k, dtype=np.int64)
    best_obj = -np.inf

    starts = max(1, int(n_restarts))
    for i in range(starts):
        p0 = "barycenter" if i == 0 else "randomized"
        res = quadratic_assignment(
            A,
            B,
            method="faq",
            options={"maximize": True, "P0": p0, "rng": rng},
        )
        perm = np.asarray(res.col_ind, dtype=np.int64)
        obj = float(np.sum(A * B[np.ix_(perm, perm)]))
        if obj > best_obj:
            best_obj = obj
            best_perm = perm

    return best_perm


def _mnn_pairs_and_scores(
    U_a: FloatArray,
    U_b: FloatArray,
    *,
    bg_k: int = 10,
) -> tuple[IntArray, IntArray, FloatArray, FloatArray]:
    """Compute mutual nearest neighbors and background-normalized MNN confidence scores.

    For each mutual-NN pair ``(i, j)`` with top-1 cosine ``c1``, we compute the local
    background cosine ``c_bg`` (mean of the next ``bg_k`` nearest neighbors of ``i``)
    and score ``clip((c1 - c_bg) / max(1 - c_bg, 1e-6), 0, 1)``. This is bounded in
    ``[0, 1]``, approaches ``1.0`` for exact alignments across any dimension, and stays
    near ``0.0`` under Haar random rotations even in low-dimensional spheres.
    """
    sim = U_a @ U_b.T  # (n_a, n_b)
    n_a, n_b = sim.shape
    nn_a_to_b = np.argmax(sim, axis=1)
    nn_b_to_a = np.argmax(sim, axis=0)
    idx_a_all = np.arange(n_a, dtype=np.int64)
    is_mnn = nn_b_to_a[nn_a_to_b] == idx_a_all
    idx_a = idx_a_all[is_mnn]
    idx_b = nn_a_to_b[is_mnn].astype(np.int64)
    mnn_cos = sim[idx_a, idx_b]

    per_row = np.zeros(n_a, dtype=np.float64)
    if len(idx_a) > 0:
        k_eff = min(bg_k, max(1, n_b - 1))
        if n_b > 1:
            # Top (k_eff + 1) cosines per MNN row; exclude top-1 to get local background
            sub = sim[idx_a]
            kth = n_b - (k_eff + 1)
            top_vals = np.partition(sub, kth, axis=1)[:, kth:]
            # Sum of top (k_eff + 1) minus the exact top-1 gives sum of ranks 2..(k_eff+1)
            bg_mean = (np.sum(top_vals, axis=1) - mnn_cos) / float(k_eff)
        else:
            bg_mean = np.zeros_like(mnn_cos)
        norm_margin = (mnn_cos - bg_mean) / np.maximum(1.0 - bg_mean, 1e-6)
        per_row[idx_a] = np.clip(norm_margin, 0.0, 1.0)
    return idx_a, idx_b, mnn_cos, per_row


def _center_unit_rows(X: FloatArray) -> FloatArray:
    xc = X - X.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(xc, axis=1, keepdims=True)
    return xc / np.maximum(norms, 1e-12)


def unpaired_confidence_score(
    Z_a_val: FloatArray,
    Z_b_val: FloatArray,
    key_map: KeyMap,
    *,
    n_haar: int = 3,
    seed: int = 0,
    max_samples: int = 2000,
) -> tuple[float, float]:
    """Score an unpaired alignment by mutual-NN cosine mass vs. Haar random rotations.

    Returns ``(confidence, haar_p999)``. A genuine recovered alignment satisfies
    ``confidence > haar_p999``; an unidentifiable or random rotation falls below.
    """
    Z_a = np.asarray(Z_a_val, dtype=np.float64)
    Z_b = np.asarray(Z_b_val, dtype=np.float64)
    rng = np.random.default_rng(seed)

    if Z_a.shape[0] > max_samples:
        Z_a = Z_a[rng.choice(Z_a.shape[0], size=max_samples, replace=False)]
    if Z_b.shape[0] > max_samples:
        Z_b = Z_b[rng.choice(Z_b.shape[0], size=max_samples, replace=False)]

    Z_a_hat = np.asarray(key_map.transform(Z_a), dtype=np.float64)
    U_a = _center_unit_rows(Z_a_hat)
    U_b = _center_unit_rows(Z_b)
    _, _, _, per_row = _mnn_pairs_and_scores(U_a, U_b)
    confidence = float(np.mean(per_row))

    # Build Haar random rotation null distribution
    d_a = Z_a.shape[1]
    d_b = Z_b.shape[1]
    mean_a = Z_a.mean(axis=0)
    mean_b = Z_b.mean(axis=0)
    Za_c = Z_a - mean_a
    Zb_c = Z_b - mean_b
    rms_a = float(np.sqrt(np.mean(np.sum(Za_c * Za_c, axis=1))))
    rms_b = float(np.sqrt(np.mean(np.sum(Zb_c * Zb_c, axis=1))))
    scale = rms_b / max(rms_a, 1e-12)

    draw_means: list[float] = []
    all_rows: list[FloatArray] = []
    for _ in range(max(1, int(n_haar))):
        R_rand = random_semi_orthogonal(d_b, d_a, rng=rng)
        Z_null = scale * (Za_c @ R_rand.T) + mean_b
        U_null = _center_unit_rows(Z_null)
        _, _, _, r_null = _mnn_pairs_and_scores(U_null, U_b)
        draw_means.append(float(np.mean(r_null)))
        all_rows.append(r_null)

    mean_null = float(np.mean(draw_means))
    std_draws = float(np.std(draw_means, ddof=1)) if len(draw_means) >= 2 else 0.0
    pooled = np.concatenate(all_rows)
    se_pool = float(np.std(pooled) / np.sqrt(max(1, Z_a.shape[0])))
    sigma_eff = max(std_draws, se_pool, 1e-6)
    haar_p999 = float(max(max(draw_means), mean_null + 3.090232306167813 * sigma_eff))
    return confidence, haar_p999


def fit_unpaired_procrustes(
    Z_a: FloatArray,
    Z_b: FloatArray,
    *,
    k_ica: int = 64,
    n_qap_restarts: int = 10,
    refine_iters: int = 5,
    seed: int = 0,
    max_mnn_samples: int = 2000,
) -> UnpairedAlignmentResult:
    """Fit an orthogonal Procrustes map from *unpaired* activation clouds ``Z_a`` and ``Z_b``.

    Parameters
    ----------
    Z_a, Z_b:
        Activation arrays ``(N_a, d_a)`` and ``(N_b, d_b)`` with unknown row correspondence.
    k_ica:
        Number of PCA/ICA axes extracted for co-activation QAP matching.
    n_qap_restarts:
        Number of FAQ quadratic assignment restarts (1 barycenter + random restarts).
    refine_iters:
        Number of coarse-to-fine mutual-nearest-neighbor Procrustes refinement steps.
    seed:
        Random seed for FastICA initialization, QAP restarts, and Haar null evaluation.
    """
    Za = np.asarray(Z_a, dtype=np.float64)
    Zb = np.asarray(Z_b, dtype=np.float64)
    if Za.ndim != 2 or Zb.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got {Za.shape} and {Zb.shape}")

    n_a, d_a = Za.shape
    n_b, d_b = Zb.shape
    k = min(int(k_ica), d_a, d_b, n_a - 1, n_b - 1)
    if k < 2:
        raise ValueError(f"Need at least 2 usable ICA dimensions, got k={k}")

    # 1. PCA whitening
    Za_w, mean_a, Va, std_a = _pca_whiten(Za, k)
    Zb_w, mean_b, Vb, std_b = _pca_whiten(Zb, k)

    # 2. Symmetric FastICA with positive-skew orientation
    Sa, Wa = _fastica_symmetric(Za_w, seed=seed)
    Sb, Wb = _fastica_symmetric(Zb_w, seed=seed + 1009)

    # 3. Co-activation graphs + multi-start FAQ QAP
    G_a = _coactivation_graph(Sa)
    G_b = _coactivation_graph(Sb)
    perm = _solve_coactivation_qap(G_a, G_b, n_restarts=n_qap_restarts, seed=seed + 2027)

    Sb_perm = Sb[:, perm]
    Wb_perm = Wb[perm]

    # Secondary sign disambiguation for near-symmetric components via 3rd-order cross-moments
    skew_a = np.abs(np.mean(Sa**3, axis=0))
    skew_b = np.abs(np.mean(Sb_perm**3, axis=0))
    m3_a = (Sa.T @ (Sa * Sa)) / float(n_a)
    m3_b = (Sb_perm.T @ (Sb_perm * Sb_perm)) / float(n_b)
    np.fill_diagonal(m3_a, 0.0)
    np.fill_diagonal(m3_b, 0.0)

    signs = np.ones(k, dtype=np.float64)
    for i in range(k):
        if min(skew_a[i], skew_b[i]) < 0.15:
            if float(np.dot(m3_a[i], m3_b[i])) < 0.0:
                signs[i] = -1.0
    Wb_aligned = Wb_perm * signs[:, None]

    # Assess per-axis graph-row correlation to identify trusted directions
    G_b_perm = G_b[np.ix_(perm, perm)]
    row_corrs = np.zeros(k, dtype=np.float64)
    for i in range(k):
        ra = G_a[i]
        rb = G_b_perm[i]
        na = float(np.linalg.norm(ra))
        nb = float(np.linalg.norm(rb))
        if na > 1e-12 and nb > 1e-12:
            row_corrs[i] = float(np.dot(ra, rb) / (na * nb))
    trusted_mask = row_corrs > 0.3
    n_trusted = int(np.sum(trusted_mask))

    # 4. Reconstruct mixing vectors in ambient space: Z_c ≈ S @ M
    M_a = (Wa * std_a[None, :]) @ Va  # (k, d_a)
    M_b = (Wb_aligned * std_b[None, :]) @ Vb  # (k, d_b)

    # Weight mixing vectors by positive row correlation (keeping full rank)
    weights = np.clip(row_corrs, 0.1, 1.0) if n_trusted > 0 else np.ones(k, dtype=np.float64)
    M_a_w = M_a * weights[:, None]
    M_b_w = M_b * weights[:, None]

    u, _s, vt = np.linalg.svd(M_b_w.T @ M_a_w, full_matrices=False)
    R_init = u @ vt

    Za_c = Za - mean_a
    Zb_c = Zb - mean_b
    rms_a = float(np.sqrt(np.mean(np.sum(Za_c * Za_c, axis=1))))
    rms_b = float(np.sqrt(np.mean(np.sum(Zb_c * Zb_c, axis=1))))
    scale_init = rms_b / max(rms_a, 1e-12)

    best_map = ProcrustesMap(
        mu_a=mean_a,
        mu_b=mean_b,
        scale=scale_init,
        rotation=R_init,
        metadata={"method": "unpaired_fastica_qap", "k_ica": k},
    )

    # 5. Iterative coarse-to-fine mutual-NN Procrustes refinement
    rng = np.random.default_rng(seed + 3037)
    Za_sub = Za if n_a <= max_mnn_samples else Za[rng.choice(n_a, max_mnn_samples, replace=False)]
    Zb_sub = Zb if n_b <= max_mnn_samples else Zb[rng.choice(n_b, max_mnn_samples, replace=False)]
    U_b_sub = _center_unit_rows(Zb_sub)

    def _eval_mnn(mp: ProcrustesMap) -> tuple[float, IntArray, IntArray, FloatArray]:
        U_a_hat = _center_unit_rows(mp.transform(Za_sub))
        ia, ib, m_cos, per_row = _mnn_pairs_and_scores(U_a_hat, U_b_sub)
        return float(np.mean(per_row)), ia, ib, m_cos

    best_score, ia, ib, m_cos = _eval_mnn(best_map)
    current_map = best_map
    min_pairs = max(4, min(d_a, d_b))

    for it in range(max(0, int(refine_iters))):
        if len(ia) < min_pairs:
            break
        # Coarse-to-fine keep fraction: start selective (0.5) and broaden to 1.0
        frac = 0.5 + 0.5 * (it / max(1, refine_iters - 1)) if refine_iters > 1 else 1.0
        keep_n = max(min_pairs, int(np.ceil(frac * len(ia))))
        keep_n = min(keep_n, len(ia))
        order = np.argsort(m_cos)[::-1][:keep_n]
        cand_map = ProcrustesMap.fit(
            Za_sub[ia[order]],
            Zb_sub[ib[order]],
            metadata={"method": "unpaired_fastica_qap_mnn", "k_ica": k, "refine_iter": it + 1},
        )
        cand_score, ia, ib, m_cos = _eval_mnn(cand_map)
        current_map = cand_map
        if cand_score > best_score:
            best_score = cand_score
            best_map = current_map

    # 6. Calibrate final confidence against Haar random rotations
    confidence, haar_p999 = unpaired_confidence_score(
        Za_sub, Zb_sub, best_map, n_haar=3, seed=seed + 4049, max_samples=max_mnn_samples
    )

    return UnpairedAlignmentResult(
        key_map=best_map,
        confidence=confidence,
        haar_p999=haar_p999,
        axis_permutation=perm,
        n_trusted_dirs=n_trusted,
        metadata={
            "k_ica": k,
            "n_qap_restarts": n_qap_restarts,
            "refine_iters": refine_iters,
            "mean_row_corr": float(np.mean(row_corrs)),
        },
    )
