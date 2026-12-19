"""CPU unit tests for Diagonal-Metric / Channel-Standardized Procrustes (Gemma-4 resolution)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import platos_key as pk
from platos_key.distill import fit_subject_space_map


def _make_gemma4_like_pair(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic donor -> Gemma-4-like recipient pair with micro-channels (act_std ~ 0.002)."""
    rng = np.random.default_rng(seed)
    n, d_a, d_b = 200, 96, 64
    A = rng.normal(0.0, 1.0, size=(n, d_a))
    # True semi-orthogonal map in standardized space
    q, _ = np.linalg.qr(rng.normal(size=(d_a, d_b)))
    R_true = q.T  # (d_b, d_a)
    # 5 micro-channels (std=0.002) paired with normal channels (std=1.0) -> med/p01 ~ 500
    sigmas = np.ones(d_b, dtype=np.float64)
    sigmas[:5] = 0.002
    mu_b = rng.normal(0.0, 0.5, size=(d_b,))
    B = mu_b[None, :] + (A @ R_true.T) * sigmas[None, :] + rng.normal(0.0, 0.05, size=(n, d_b)) * sigmas[None, :]
    return A, B, sigmas


def test_channel_standardize_auto_detects_anisotropy_and_recovers_microchannels(tmp_path: Path) -> None:
    A, B, sigmas = _make_gemma4_like_pair(seed=42)
    needs, ratio = pk.ProcrustesMap.needs_channel_standardization(B)
    assert needs is True
    assert ratio > 100.0

    # Standard Procrustes sprays massive relative error onto the 0.002 micro-channels
    mp_std = pk.ProcrustesMap.fit(A, B, scale_mode="projected_frobenius", channel_standardize=False)
    pred_std = mp_std.transform(A)
    micro_err_std = float(np.abs(pred_std[:, :5] - B[:, :5]).mean() / 0.002)

    # Auto channel-standardized Procrustes detects anisotropy and slashes micro-channel error
    mp_auto = pk.ProcrustesMap.fit(A, B, scale_mode="projected_frobenius", channel_standardize="auto")
    assert mp_auto.channel_scale is not None
    assert mp_auto.metadata.get("channel_standardize") is True
    pred_auto = mp_auto.transform(A)
    micro_err_auto = float(np.abs(pred_auto[:, :5] - B[:, :5]).mean() / 0.002)
    assert micro_err_auto < micro_err_std * 0.25

    # Exact to_affine() equivalence
    aff = mp_auto.to_affine()
    assert np.allclose(aff.transform(A), pred_auto, atol=1e-10)
    assert np.allclose(aff.transform(A[0]), mp_auto.transform(A[0]), atol=1e-10)

    # Exact save/load round-trip
    p = mp_auto.save(tmp_path / "gemma4_cstd.npz")
    reloaded = pk.ProcrustesMap.load(p)
    assert reloaded.channel_scale is not None
    assert np.allclose(reloaded.transform(A), pred_auto, atol=1e-12)

    # Clear error on inverse() when channel_scale is set
    with pytest.raises(ValueError, match="channel_scale"):
        mp_auto.inverse()


def test_channel_standardize_auto_leaves_isotropic_models_untouched() -> None:
    rng = np.random.default_rng(7)
    A = rng.normal(0.0, 1.0, size=(200, 64))
    B = rng.normal(0.0, 1.0, size=(200, 64))
    needs, ratio = pk.ProcrustesMap.needs_channel_standardization(B)
    assert needs is False
    assert ratio < 5.0

    mp_auto, metrics = fit_subject_space_map(A, B, channel_standardize="auto", seed=0)
    assert isinstance(mp_auto, pk.ProcrustesMap)
    assert mp_auto.channel_scale is None
    assert metrics["channel_standardized"] is False

    # And triggers automatically on Gemma-4-like states through fit_subject_space_map
    A_g, B_g, _ = _make_gemma4_like_pair(seed=1)
    mp_g, metrics_g = fit_subject_space_map(A_g, B_g, channel_standardize="auto", seed=0)
    assert isinstance(mp_g, pk.ProcrustesMap)
    assert mp_g.channel_scale is not None
    assert metrics_g["channel_standardized"] is True


def test_bridge_save_load_preserves_channel_scales(tmp_path) -> None:
    A_g, B_g, _ = _make_gemma4_like_pair(seed=3)
    # Also make donor anisotropic so both channel_scale and donor_channel_scale activate
    A_aniso = A_g.copy()
    A_aniso[:, :4] *= 0.005
    mp = pk.ProcrustesMap.fit(
        A_aniso,
        B_g,
        scale_mode="projected_frobenius",
        channel_standardize="auto",
        donor_channel_standardize="auto",
    )
    assert mp.channel_scale is not None
    assert mp.donor_channel_scale is not None
    br = pk.Bridge(
        key_map=mp,
        donor_model_id="donor",
        recipient_model_id="gemma4",
        layer_a=10,
        layer_b=10,
    )
    out = br.save(tmp_path / "cstd_bridge.npz")
    br2 = pk.Bridge.load(out)
    assert isinstance(br2.key_map, pk.ProcrustesMap)
    assert br2.key_map.channel_scale is not None
    assert br2.key_map.donor_channel_scale is not None
    np.testing.assert_allclose(br2.key_map.channel_scale, mp.channel_scale)
    np.testing.assert_allclose(br2.key_map.donor_channel_scale, mp.donor_channel_scale)
    np.testing.assert_allclose(br2.key_map.transform(A_aniso[:8]), mp.transform(A_aniso[:8]), atol=1e-6)
