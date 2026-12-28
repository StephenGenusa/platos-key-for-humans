"""Unit tests for zero-training cross-modal bridges (visual Centroid Shift, Early Socket Plug, Jacobian Lens)."""

from __future__ import annotations

import numpy as np

from platos_key.cross_modal import (
    CentroidShiftMap,
    EarlySocketPlug,
    JacobianLensMap,
    fit_centroid_shift_map,
    pool_visual_mean,
    pullback_unembeddings,
    select_early_socket_layers,
)
from platos_key.maps import ProcrustesMap, fit_ridge_map, random_semi_orthogonal


def test_pool_visual_mean_and_centroid_shift_eliminates_modality_gap(tmp_path) -> None:
    rng = np.random.default_rng(101)
    n, n_patches, d_a, d_b = 150, 8, 24, 32

    # Shared semantic latent concepts
    S = rng.standard_normal((n, d_a))
    R = random_semi_orthogonal(d_b, d_a, rng=rng)
    shift_b = rng.standard_normal(d_b) * 1.5

    # Text states in VLM (A) and blind LLM (B)
    Z_a_text = S + 0.5
    Z_b_text = 1.6 * (Z_a_text @ R.T) + shift_b

    # Fit text-only Procrustes map (A_text -> B_text)
    text_map = ProcrustesMap.fit(Z_a_text[:100], Z_b_text[:100])

    # Visual patch tokens in VLM (A) carry a constant modality gap vector
    modality_gap = rng.standard_normal(d_a) * 4.0
    patch_noise = rng.standard_normal((n, n_patches, d_a)) * 0.05
    visual_patches = (Z_a_text + modality_gap)[:, None, :] + patch_noise

    # Mask out last 2 padding patches
    mask = np.ones((n, n_patches), dtype=bool)
    mask[:, -2:] = False
    Z_a_vis = pool_visual_mean(visual_patches, mask=mask)
    assert Z_a_vis.shape == (n, d_a)

    # Naive text_map on visual states suffers large modality-gap error
    err_naive = float(np.mean(np.linalg.norm(text_map.transform(Z_a_vis[100:]) - Z_b_text[100:], axis=1)))

    # CentroidShiftMap cancels the modality gap cleanly using unpaired validation means
    cshift = fit_centroid_shift_map(text_map, Z_a_vis[:100], Z_b_text[:100])
    assert isinstance(cshift, CentroidShiftMap)
    pred = cshift.transform(Z_a_vis[100:])
    err_shifted = float(np.mean(np.linalg.norm(pred - Z_b_text[100:], axis=1)))

    assert err_shifted < 0.08 * err_naive

    # Save / load round-trip
    p = cshift.save(tmp_path / "cshift.npz")
    loaded = CentroidShiftMap.load(p)
    assert np.allclose(loaded.transform(Z_a_vis[100:]), pred, atol=1e-10)


def test_early_socket_selector_and_cross_host_zero_training_transfer(tmp_path) -> None:
    # Half-max readability rule picks early 9-27% band on a 32-layer host
    # 9% of 32 = 2.88 (~L3), 27% of 32 = 8.64 (~L8)
    layer_scores = {
        0: 0.10,
        1: 0.15,
        3: 0.62,
        5: 0.80,  # peak in early band
        7: 0.72,
        12: 0.78,  # mid-layer also readable, but early socket preferred
        20: 0.30,
        28: 0.12,
    }
    selected = select_early_socket_layers(layer_scores, num_layers=32, low_frac=0.09, high_frac=0.27)
    assert selected == [3, 5, 7]

    # Fit EarlySocketPlug (foreign modality -> Host 1) and compose via text-only map to Host 2
    rng = np.random.default_rng(202)
    n, d_mod, d_h1, d_h2 = 250, 16, 20, 28
    Z_mod = rng.standard_normal((n, d_mod))
    W_true = rng.standard_normal((d_h1, d_mod)) * 0.5
    Z_h1 = Z_mod @ W_true.T + 0.05 * rng.standard_normal((n, d_h1)) + 1.0

    R_12 = random_semi_orthogonal(d_h2, d_h1, rng=rng)
    Z_h2 = 1.3 * (Z_h1 @ R_12.T) - 0.7

    plug_h1 = EarlySocketPlug.fit(Z_mod[:180], Z_h1[:180], socket_layer=5, alpha=1e-2)
    pred_h1 = plug_h1.transform(Z_mod[180:])
    # Deviation-norm matching preserves target deviation norm
    train_dev_norm = float(np.mean(np.linalg.norm(Z_h1[:180] - Z_h1[:180].mean(0), axis=1)))
    pred_dev_norm = float(np.mean(np.linalg.norm(pred_h1 - plug_h1.base_map.mu_b, axis=1)))
    assert abs(pred_dev_norm - train_dev_norm) / train_dev_norm < 0.15

    # Zero-training transfer to Host 2 using only a text-calibrated Host1 -> Host2 map
    text_1_to_2 = fit_ridge_map(Z_h1[:180], Z_h2[:180], alpha=1e-3, rescale=False)
    plug_h2 = plug_h1.transfer_to_host(text_1_to_2, target_socket_layer=6)
    assert plug_h2.socket_layer == 6
    pred_h2 = plug_h2.transform(Z_mod[180:])
    err_h2 = float(np.mean(np.linalg.norm(pred_h2 - Z_h2[180:], axis=1)))
    scale_h2 = float(np.mean(np.linalg.norm(Z_h2[180:] - Z_h2[180:].mean(0), axis=1)))
    assert err_h2 / scale_h2 < 0.25

    # Save / load round-trip
    p = plug_h1.save(tmp_path / "plug.npz")
    loaded = EarlySocketPlug.load(p)
    assert loaded.socket_layer == 5
    assert np.allclose(loaded.transform(Z_mod[180:]), pred_h1, atol=1e-10)


def test_jacobian_lens_pullback_and_cross_model_alignment(tmp_path) -> None:
    rng = np.random.default_rng(303)
    vocab, d_a, d_b, d_final = 300, 16, 16, 20

    # Shared output-facing vocabulary geometry at final layer
    U_a = rng.standard_normal((vocab, d_final))
    gain_a = np.abs(rng.standard_normal(d_final)) + 0.5
    J_a = rng.standard_normal((d_final, d_a))

    # Model B's layer l is a hidden rotation R of Model A's layer l: h_b = R @ h_a
    # So J_b = J_a @ R.T gives identical output logits when h_b = R @ h_a!
    R_true = random_semi_orthogonal(d_b, d_a, rng=rng)
    J_b = J_a @ R_true.T
    U_b = U_a.copy()
    gain_b = gain_a.copy()

    V_a = pullback_unembeddings(J_a, U_a, norm_gain=gain_a)
    V_b = pullback_unembeddings(J_b, U_b, norm_gain=gain_b)
    assert V_a.shape == (vocab, d_a)
    assert V_b.shape == (vocab, d_b)
    # Exact mathematical check: v_t = J_l^T (g * u_t)
    expected_v0 = J_a.T @ (gain_a * U_a[0])
    assert np.allclose(V_a[0], expected_v0, atol=1e-12)

    # Fit JacobianLensMap directly from pulled-back unembeddings (zero input text needed!)
    jmap = JacobianLensMap.fit(J_a, U_a, J_b, U_b, norm_gain_a=gain_a, norm_gain_b=gain_b)
    # Test on arbitrary hidden states h_a -> must recover R_true @ h_a!
    H_a = rng.standard_normal((50, d_a))
    H_b_true = H_a @ R_true.T
    H_b_hat = jmap.transform(H_a)
    assert np.allclose(H_b_hat, H_b_true, atol=1e-9)

    p = jmap.save(tmp_path / "jlens.npz")
    loaded = JacobianLensMap.load(p)
    assert np.allclose(loaded.transform(H_a), H_b_hat, atol=1e-10)
