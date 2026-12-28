"""Unit tests for read-aware, soft-whitened, Bures-Wasserstein, deviation-norm Ridge, orthogonal-damped maps, and full-rank anchors."""

from __future__ import annotations

import numpy as np

from platos_key.distill import fit_full_rank_anchors
from platos_key.maps import (
    AffineMap,
    DeviationNormRidgeMap,
    KeyMap,
    OrthogonalDampedMap,
    ProcrustesMap,
    SufficientStats,
    compute_read_aware_scales,
    dampen_orthogonal_residual,
    fit_bures_wasserstein_map,
    fit_deviation_norm_ridge,
    fit_read_aware_procrustes,
    fit_soft_whitened_procrustes,
    random_semi_orthogonal,
)


def test_soft_whitened_procrustes_alpha_zero_equals_procrustes() -> None:
    rng = np.random.default_rng(11)
    n, d_a, d_b = 180, 24, 32
    Z_a = rng.standard_normal((n, d_a)) + 1.0
    R = random_semi_orthogonal(d_b, d_a, rng=rng)
    Z_b = 1.7 * (Z_a @ R.T) + 0.25 * rng.standard_normal((n, d_b)) - 2.0

    mp_base = ProcrustesMap.fit(Z_a, Z_b, scale_mode="frobenius")
    mp_soft0 = fit_soft_whitened_procrustes(Z_a, Z_b, alpha=0.0, gamma=0.02, rescale=True)
    assert isinstance(mp_soft0, AffineMap)
    assert np.allclose(mp_soft0.transform(Z_a), mp_base.transform(Z_a), atol=1e-9)

    # Anisotropic rescue test: extreme singular value spread in donor
    scales = np.ones(d_a)
    scales[0] = 300.0
    Z_a_aniso = (Z_a - Z_a.mean(0)) * scales + 1.0
    mp_plain = ProcrustesMap.fit(Z_a_aniso, Z_b)
    mp_soft5 = fit_soft_whitened_procrustes(Z_a_aniso, Z_b, alpha=0.5, gamma=1e-4, rescale=True)
    mp_soft1 = fit_soft_whitened_procrustes(Z_a_aniso, Z_b, alpha=1.0, gamma=1e-4, rescale=True)
    err_plain = np.linalg.norm(Z_b - mp_plain.transform(Z_a_aniso))
    err_soft5 = np.linalg.norm(Z_b - mp_soft5.transform(Z_a_aniso))
    err_soft1 = np.linalg.norm(Z_b - mp_soft1.transform(Z_a_aniso))
    assert err_soft5 < err_plain
    assert err_soft1 < 0.25 * err_plain


def test_read_aware_scaling_recovers_map_under_extreme_gain_skew() -> None:
    rng = np.random.default_rng(42)
    n, d = 250, 24
    # Exact unit-variance orthonormalized latent cloud so empirical std matches skew cleanly
    L_raw = rng.standard_normal((n, d))
    L_raw -= L_raw.mean(axis=0)
    Q_l, _ = np.linalg.qr(L_raw)
    L = Q_l * np.sqrt(n)
    R = random_semi_orthogonal(d, d, rng=rng)
    skew = np.ones(d)
    skew[0] = 0.02
    skew[1] = 50.0
    gain_b = 1.0 / skew  # exact inverse norm gain

    # Ensure rotated latent has exact unit per-coordinate std before skew
    B_unit = L @ R.T
    B_unit = B_unit / B_unit.std(axis=0, keepdims=True)
    Z_a = B_unit @ R + 0.5
    Z_b = B_unit * skew[None, :] - 1.0

    scales_b = compute_read_aware_scales(Z_b, norm_gain=gain_b, clip_range=(1.0 / 64.0, 64.0))
    assert scales_b.shape == (d,)
    assert scales_b[0] > scales_b[2] * 10.0
    assert scales_b[1] < scales_b[2] / 10.0

    mp_plain = ProcrustesMap.fit(Z_a, Z_b)
    mp_ra = fit_read_aware_procrustes(
        Z_a, Z_b, gain_a=np.ones(d), gain_b=gain_b, clip_range=(1.0 / 64.0, 64.0)
    )
    err_plain = np.linalg.norm(Z_b - mp_plain.transform(Z_a))
    err_ra = np.linalg.norm(Z_b - mp_ra.transform(Z_a))
    assert err_ra < 0.05 * err_plain
    assert err_ra < 1e-8 or np.allclose(mp_ra.transform(Z_a), Z_b, atol=1e-1)


def test_bures_wasserstein_matches_target_covariance() -> None:
    rng = np.random.default_rng(5)
    n, d_a, d_b = 400, 20, 20
    # Construct correlated source and correlated target with distinct spectra
    A_cov = rng.standard_normal((d_a, d_a))
    B_cov = rng.standard_normal((d_b, d_b))
    L = rng.standard_normal((n, d_a))
    Z_a = L @ A_cov + 2.0
    Z_b = L @ B_cov - 1.5

    mp_bw = fit_bures_wasserstein_map(Z_a, Z_b, tau=1e-6)
    pred = mp_bw.transform(Z_a)
    cov_pred = np.cov(pred, rowvar=False)
    cov_true = np.cov(Z_b, rowvar=False)
    assert np.allclose(cov_pred, cov_true, atol=1e-2, rtol=1e-2)
    assert np.allclose(pred.mean(axis=0), Z_b.mean(axis=0), atol=1e-10)


def test_deviation_norm_ridge_preserves_mean_deviation_norm_and_roundtrips(tmp_path) -> None:
    rng = np.random.default_rng(9)
    n, d_a, d_b = 200, 32, 24
    Z_a = rng.standard_normal((n, d_a))
    W_true = rng.standard_normal((d_b, d_a)) * 0.4
    mu_b_true = rng.standard_normal(d_b) * 3.0
    Z_b = Z_a @ W_true.T + mu_b_true + 0.5 * rng.standard_normal((n, d_b))

    mp = fit_deviation_norm_ridge(Z_a, Z_b, alpha=25.0)
    assert isinstance(mp, DeviationNormRidgeMap)
    assert isinstance(mp, KeyMap)
    expected_rho = float(np.mean(np.linalg.norm(Z_b - Z_b.mean(axis=0), axis=1)))
    assert np.isclose(mp.target_dev_norm, expected_rho, rtol=1e-10)

    pred = mp.transform(Z_a)
    dev_norms = np.linalg.norm(pred - mp.mu_b, axis=1)
    assert np.allclose(dev_norms, expected_rho, rtol=1e-9)
    assert np.allclose(mp.transform(Z_a[0]), pred[0], atol=1e-11)

    saved = mp.save(tmp_path / "dev_ridge.npz")
    loaded = DeviationNormRidgeMap.load(saved)
    assert np.allclose(loaded.transform(Z_a), pred, atol=1e-11)


def test_orthogonal_damped_map_shrinks_z_perp_and_reduces_error(tmp_path) -> None:
    rng = np.random.default_rng(77)
    n, d, r = 200, 32, 8
    basis = random_semi_orthogonal(d, r, rng=rng)  # (d, r)
    L = rng.standard_normal((n, r))
    mu_b = rng.standard_normal(d) * 2.0
    Z_b = L @ basis.T + mu_b
    # Donor encodes exact signal in basis + extra orthogonal noise in complement
    perp_basis = random_semi_orthogonal(d, d - r, rng=rng)
    # Orthogonalize perp_basis against basis
    perp_basis = perp_basis - basis @ (basis.T @ perp_basis)
    Q_perp, _ = np.linalg.qr(perp_basis)
    Z_mapped_noisy = Z_b + 0.8 * (rng.standard_normal((n, d - r)) @ Q_perp.T)

    damped = dampen_orthogonal_residual(Z_mapped_noisy, mu_b, basis, shrink=0.5)
    # Parallel projection must be identical
    par_before = (Z_mapped_noisy - mu_b) @ basis
    par_after = (damped - mu_b) @ basis
    assert np.allclose(par_after, par_before, atol=1e-10)
    # Orthogonal residual norm must be scaled by exact shrink factor 0.5
    perp_before = (Z_mapped_noisy - mu_b) - par_before @ basis.T
    perp_after = (damped - mu_b) - par_after @ basis.T
    assert np.allclose(perp_after, 0.5 * perp_before, atol=1e-10)
    assert np.linalg.norm(damped - Z_b) < np.linalg.norm(Z_mapped_noisy - Z_b)

    # Full wrapped OrthogonalDampedMap + save/load
    base_mp = ProcrustesMap.fit(Z_mapped_noisy, Z_b)
    od_mp = OrthogonalDampedMap.from_targets(base_mp, Z_b, rank=r, shrink=0.5)
    assert isinstance(od_mp, KeyMap)
    out = od_mp.transform(Z_mapped_noisy)
    assert out.shape == Z_b.shape
    p = od_mp.save(tmp_path / "od.npz")
    loaded = OrthogonalDampedMap.load(p)
    assert np.allclose(loaded.transform(Z_mapped_noisy), out, atol=1e-10)


def test_fit_full_rank_anchors_diagnostics_and_streaming_parity() -> None:
    rng = np.random.default_rng(101)
    # Under-ranked case (N=30 < d=64)
    Z_a_small = rng.standard_normal((30, 64))
    Z_b_small = rng.standard_normal((30, 64))
    _mp_s, info_s = fit_full_rank_anchors(Z_a_small, Z_b_small, map_kind="procrustes", min_rank_ratio=1.0)
    assert info_s["is_full_rank"] is False
    assert info_s["rank_ratio"] < 1.0

    # Full-rank streaming case (N=256 > d=32)
    Z_a_big = rng.standard_normal((256, 32))
    R = random_semi_orthogonal(32, 32, rng=rng)
    Z_b_big = 1.5 * (Z_a_big @ R.T) + 0.1 * rng.standard_normal((256, 32))
    mp_big, info_big = fit_full_rank_anchors(
        Z_a_big, Z_b_big, map_kind="procrustes", use_streaming=True, max_norm_ratio=100.0
    )
    assert info_big["is_full_rank"] is True
    assert info_big["rank_ratio"] >= 1.0
    stats = SufficientStats(32, 32).update(Z_a_big, Z_b_big)
    mp_ref = stats.fit_procrustes()
    assert np.allclose(mp_big.transform(Z_a_big), mp_ref.transform(Z_a_big), atol=1e-9)
