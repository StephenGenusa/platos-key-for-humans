"""Unit tests for platos_key.maps."""

from __future__ import annotations

import numpy as np
import pytest

from platos_key.maps import (
    AffineMap,
    GeneralizedProcrustesHub,
    PCACompressedMap,
    ProcrustesMap,
    compose_maps,
    fit_ridge_map,
    fit_whitened_rotation_map,
    random_rotation_control,
    random_semi_orthogonal,
    shuffled_fit_control,
)


def test_procrustes_exact_recovery_equal_dims() -> None:
    rng = np.random.default_rng(42)
    N, d = 200, 32
    Z_a = rng.standard_normal((N, d)) + 1.5
    R_true = random_semi_orthogonal(d, d, rng=rng)
    # Force a reflection (det = -1) to verify O(d) support
    if np.linalg.det(R_true) > 0:
        R_true[0] *= -1
    s_true = 2.75
    shift = rng.standard_normal(d) * 3.0
    Z_b = s_true * (Z_a @ R_true.T) + shift

    mp = ProcrustesMap.fit(Z_a, Z_b)
    assert np.isclose(mp.scale, s_true, atol=1e-10)
    assert np.allclose(mp.rotation, R_true, atol=1e-10)
    assert np.allclose(mp.transform(Z_a), Z_b, atol=1e-10)
    assert np.allclose(mp.transform(Z_a[0]), Z_b[0], atol=1e-10)

    # Inverse map recovers Z_a exactly
    inv = mp.inverse()
    assert np.allclose(inv.transform(Z_b), Z_a, atol=1e-10)


@pytest.mark.parametrize("d_a,d_b", [(16, 40), (40, 16)])
def test_procrustes_semi_orthogonal_cross_dims(d_a: int, d_b: int) -> None:
    rng = np.random.default_rng(7)
    N = 150
    latent_dim = min(d_a, d_b)
    L = rng.standard_normal((N, latent_dim))
    Qa = random_semi_orthogonal(d_a, latent_dim, rng=rng)
    Qb = random_semi_orthogonal(d_b, latent_dim, rng=rng)
    Z_a = L @ Qa.T + rng.standard_normal(d_a)
    Z_b = 1.8 * (L @ Qb.T) + rng.standard_normal(d_b)

    mp = ProcrustesMap.fit(Z_a, Z_b)
    assert mp.rotation.shape == (d_b, d_a)
    # Verify semi-orthogonality
    if d_b >= d_a:
        assert np.allclose(mp.rotation.T @ mp.rotation, np.eye(d_a), atol=1e-10)
    else:
        assert np.allclose(mp.rotation @ mp.rotation.T, np.eye(d_b), atol=1e-10)
    assert np.allclose(mp.transform(Z_a), Z_b, atol=1e-10)


def test_least_squares_scale_underestimates_under_noise() -> None:
    rng = np.random.default_rng(123)
    N, d = 300, 32
    Z_a = rng.standard_normal((N, d))
    R = random_semi_orthogonal(d, d, rng=rng)
    # True isotropic scale 2.0 + independent noise matching Plato's Key Sec. 1 observation
    Z_b = 2.0 * (Z_a @ R.T) + 0.8 * rng.standard_normal((N, d))

    mp_frob = ProcrustesMap.fit(Z_a, Z_b, scale_mode="frobenius")
    mp_ls = ProcrustesMap.fit(Z_a, Z_b, scale_mode="least_squares")
    assert mp_ls.scale < mp_frob.scale
    # Frobenius map preserves recipient training spread exactly
    pred_frob = mp_frob.transform(Z_a)
    assert np.isclose(
        np.linalg.norm(pred_frob - pred_frob.mean(0)),
        np.linalg.norm(Z_b - Z_b.mean(0)),
        rtol=1e-10,
    )


def test_compose_maps_exact_chaining() -> None:
    rng = np.random.default_rng(99)
    Z_a = rng.standard_normal((120, 20)) + 2.0
    Z_b = rng.standard_normal((120, 32)) - 1.0
    Z_c = rng.standard_normal((120, 24)) + 0.5

    # Fit on slightly different subsets so intermediate means differ
    m_ab = ProcrustesMap.fit(Z_a[:100], Z_b[:100])
    m_bc = ProcrustesMap.fit(Z_b[20:], Z_c[20:])
    chained = compose_maps(m_ab, m_bc)

    probe = rng.standard_normal((15, 20))
    expected = m_bc.transform(m_ab.transform(probe))
    assert np.allclose(chained.transform(probe), expected, atol=1e-11)
    assert np.allclose(chained.transform(probe[0]), expected[0], atol=1e-11)


def test_pca_compressed_map_mean_fill() -> None:
    rng = np.random.default_rng(5)
    N, d_a, d_b, r = 150, 30, 40, 8
    L = rng.standard_normal((N, r))
    Qa = random_semi_orthogonal(d_a, r, rng=rng)
    Qb = random_semi_orthogonal(d_b, r, rng=rng)
    mu_b = rng.standard_normal(d_b) * 5.0
    Z_a = L @ Qa.T + rng.standard_normal(d_a)
    Z_b = 1.5 * (L @ Qb.T) + mu_b

    pca_mp = PCACompressedMap.fit(Z_a, Z_b, rank=r)
    assert np.allclose(pca_mp.transform(Z_a), Z_b, atol=1e-10)
    # Composed affine equivalence
    aff = pca_mp.to_affine()
    assert np.allclose(aff.transform(Z_a), pca_mp.transform(Z_a), atol=1e-10)


def test_controls_and_ablations() -> None:
    rng = np.random.default_rng(11)
    N, d = 120, 24
    Z_a = rng.standard_normal((N, d))
    R = random_semi_orthogonal(d, d, rng=rng)
    Z_b = 1.4 * (Z_a @ R.T) + 0.2 * rng.standard_normal((N, d))

    mp = ProcrustesMap.fit(Z_a, Z_b)
    rc = random_rotation_control(mp, seed=0)
    assert np.allclose(rc.mu_a, mp.mu_a)
    assert np.allclose(rc.mu_b, mp.mu_b)
    assert rc.scale == mp.scale
    assert np.allclose(rc.rotation.T @ rc.rotation, np.eye(d), atol=1e-10)

    sc = shuffled_fit_control(Z_a, Z_b, seed=0)
    err_real = np.linalg.norm(Z_b - mp.transform(Z_a))
    err_rand = np.linalg.norm(Z_b - rc.transform(Z_a))
    err_shuf = np.linalg.norm(Z_b - sc.transform(Z_a))
    assert err_real < 0.3 * err_rand
    assert err_real < 0.3 * err_shuf

    ridge = fit_ridge_map(Z_a, Z_b, alpha=5.0, rescale=False)
    ridge_rs = fit_ridge_map(Z_a, Z_b, alpha=5.0, rescale=True)
    whitened = fit_whitened_rotation_map(Z_a, Z_b, eps=1e-2)
    assert ridge.transform(Z_a).shape == Z_b.shape
    assert np.isclose(
        np.linalg.norm(ridge_rs.transform(Z_a) - ridge_rs.transform(Z_a).mean(0)),
        np.linalg.norm(Z_b - Z_b.mean(0)),
        rtol=1e-9,
    )
    assert np.linalg.norm(Z_b - whitened.transform(Z_a)) < 0.5 * err_rand


def test_generalized_procrustes_hub_multi_width() -> None:
    rng = np.random.default_rng(77)
    N, r = 180, 12
    L = rng.standard_normal((N, r))
    specs = {"m1": (24, 1.0), "m2": (36, 2.2), "m3": (18, 0.7), "m4": (30, 1.5)}
    keys = {}
    for name, (d, sc) in specs.items():
        Q = random_semi_orthogonal(d, r, rng=rng)
        keys[name] = sc * (L @ Q.T) + rng.standard_normal(d)

    hub = GeneralizedProcrustesHub.fit(
        {k: keys[k] for k in ("m1", "m2", "m3")},
        dim=r,
        max_iter=30,
        tol=1e-9,
    )
    assert hub.dim == r
    # Hub-mediated m1 -> hub -> m2 must recover m2 exactly on noiseless shared latent
    t_12 = hub.transfer_map("m1", "m2")
    assert np.allclose(t_12.transform(keys["m1"]), keys["m2"], atol=1e-9)

    # Register a 4th model in O(1) fits and transfer m4 -> hub -> m3
    hub.register_model("m4", keys["m4"])
    t_43 = hub.transfer_map("m4", "m3")
    assert np.allclose(t_43.transform(keys["m4"]), keys["m3"], atol=1e-9)


def test_save_load_roundtrip(tmp_path) -> None:
    rng = np.random.default_rng(3)
    Z_a = rng.standard_normal((60, 10))
    Z_b = rng.standard_normal((60, 14))
    mp = ProcrustesMap.fit(Z_a, Z_b, metadata={"donor": "a", "recipient": "b", "layer_a": 5, "layer_b": 7})
    p = mp.save(tmp_path / "map.npz")
    loaded = ProcrustesMap.load(p)
    assert np.allclose(loaded.transform(Z_a), mp.transform(Z_a))
    assert loaded.metadata == mp.metadata

    aff = mp.to_affine()
    pa = aff.save(tmp_path / "aff.npz")
    loaded_aff = AffineMap.load(pa)
    assert np.allclose(loaded_aff.transform(Z_a), aff.transform(Z_a))


def test_filter_norm_outliers_catches_attention_sinks() -> None:
    from platos_key.utils import filter_norm_outliers

    rng = np.random.default_rng(0)
    mat = rng.standard_normal((100, 64))
    # Inject 2 Qwen2.5-style attention-sink spikes (~200x norm)
    mat[7] *= 200.0
    mat[42] *= 150.0
    mask = filter_norm_outliers({7: mat}, max_norm_ratio=5.0)
    assert mask.sum() == 98
    assert not mask[7]
    assert not mask[42]
