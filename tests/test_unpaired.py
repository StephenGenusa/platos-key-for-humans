"""Unit tests for unpaired FastICA + co-activation QAP + mutual-NN Procrustes alignment."""

from __future__ import annotations

import numpy as np

from platos_key.maps import ProcrustesMap, random_semi_orthogonal
from platos_key.unpaired import (
    UnpairedAlignmentResult,
    fit_unpaired_procrustes,
    unpaired_confidence_score,
)


def _make_structured_non_gaussian_latents(
    n: int,
    d: int,
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate skewed, sparse, co-activating non-Gaussian latents (like LLM concept axes).

    Each latent dimension is a positively-skewed sparse activation modulated by a
    distinctive hierarchical co-activation structure so both FastICA (non-Gaussianity)
    and co-activation QAP (asymmetric corr(s^2) graph) have genuine signal.
    """
    # Build a unique, asymmetric co-activation weight structure across the d axes:
    # axes share overlapping overlapping latent topic gates of varying sizes so no two
    # axes have identical co-activation degrees/neighbors.
    n_topics = max(6, d // 2 + 2)
    topic_gates = (rng.random((n, n_topics)) < 0.25).astype(np.float64)
    # Deterministic asymmetric incidence pattern so every axis has a unique signature
    incidence = np.zeros((n_topics, d), dtype=np.float64)
    for j in range(d):
        # Connect axis j to 2-3 distinct topics with varying strengths
        t1 = j % n_topics
        t2 = (2 * j + 1) % n_topics
        t3 = (j * j + 3) % n_topics
        incidence[t1, j] = 1.0 + 0.15 * (j % 4)
        incidence[t2, j] = 0.7 + 0.1 * ((j + 1) % 3)
        incidence[t3, j] = 0.4 + 0.05 * (j % 5)

    drive = topic_gates @ incidence  # (n, d), non-negative structured co-activation
    # Positively-skewed sparse amplitudes (Gamma/exponential modulated by topic drive)
    base_sparse = rng.exponential(scale=1.0, size=(n, d)) * (rng.random((n, d)) < 0.35)
    S = base_sparse * (0.3 + 2.5 * drive) + 0.05 * rng.exponential(scale=1.0, size=(n, d))
    return S


def test_fit_unpaired_procrustes_recovers_unknown_rotation_from_shuffled_data() -> None:
    rng = np.random.default_rng(7)
    n, d = 1500, 12
    S = _make_structured_non_gaussian_latents(n, d, rng=rng)

    # Embed S into two differently rotated, scaled, and shifted spaces
    R_a = random_semi_orthogonal(d, d, rng=rng)
    R_b = random_semi_orthogonal(d, d, rng=rng)
    shift_a = rng.standard_normal(d) * 1.5
    shift_b = rng.standard_normal(d) * 2.0

    Z_a = S @ R_a.T + shift_a
    Z_b_paired = 1.8 * (S @ R_b.T) + shift_b

    # Shuffle B rows completely — fit_unpaired_procrustes never sees the pairing!
    perm_rows = rng.permutation(n)
    Z_b_shuffled = Z_b_paired[perm_rows]

    res = fit_unpaired_procrustes(
        Z_a,
        Z_b_shuffled,
        k_ica=d,
        n_qap_restarts=15,
        refine_iters=6,
        seed=42,
    )
    assert isinstance(res, UnpairedAlignmentResult)
    assert isinstance(res.key_map, ProcrustesMap)
    assert res.axis_permutation.shape == (d,)
    assert res.confidence > res.haar_p999

    # Verify recovered map actually aligns the hidden ground-truth pairs accurately!
    Z_b_hat = res.key_map.transform(Z_a)
    # Cosine similarity on centered paired vectors
    Zc_hat = Z_b_hat - Z_b_hat.mean(axis=0, keepdims=True)
    Zc_true = Z_b_paired - Z_b_paired.mean(axis=0, keepdims=True)
    cos = np.sum(Zc_hat * Zc_true, axis=1) / (
        np.linalg.norm(Zc_hat, axis=1) * np.linalg.norm(Zc_true, axis=1) + 1e-12
    )
    assert float(np.mean(cos)) > 0.95


def test_fit_unpaired_procrustes_isotropic_gaussian_negative_control() -> None:
    """Isotropic Gaussian has no identifiable ICA axes or co-activation graph:
    unsupervised confidence must NOT exceed the Haar null ceiling."""
    rng = np.random.default_rng(99)
    n, d = 600, 12
    S = rng.standard_normal((n, d))
    R = random_semi_orthogonal(d, d, rng=rng)
    Z_a = S
    Z_b_shuffled = (S @ R.T)[rng.permutation(n)]

    res = fit_unpaired_procrustes(
        Z_a,
        Z_b_shuffled,
        k_ica=d,
        n_qap_restarts=5,
        refine_iters=3,
        seed=11,
    )
    # Must report low confidence indistinguishable from Haar null
    assert res.confidence <= res.haar_p999 + 0.02
    assert res.confidence < 0.25


def test_unpaired_confidence_score_separates_true_map_from_haar_null() -> None:
    rng = np.random.default_rng(123)
    n, d = 400, 16
    Z_a = rng.standard_normal((n, d))
    R = random_semi_orthogonal(d, d, rng=rng)
    Z_b_paired = 2.0 * (Z_a @ R.T) + 0.5
    Z_b_shuffled = Z_b_paired[rng.permutation(n)]

    true_map = ProcrustesMap.fit(Z_a, Z_b_paired)
    conf_true, haar_p999 = unpaired_confidence_score(Z_a, Z_b_shuffled, true_map, n_haar=5, seed=0)
    assert conf_true > 0.90
    assert conf_true > haar_p999

    # Random orthogonal map should stay near/below Haar null
    R_rand = random_semi_orthogonal(d, d, rng=rng)
    bad_map = ProcrustesMap(
        mu_a=true_map.mu_a,
        mu_b=true_map.mu_b,
        scale=true_map.scale,
        rotation=R_rand,
    )
    conf_bad, haar_p999_bad = unpaired_confidence_score(Z_a, Z_b_shuffled, bad_map, n_haar=5, seed=1)
    assert conf_bad <= haar_p999_bad + 0.02
    assert conf_bad < 0.25
