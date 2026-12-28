"""Demo 10: Zero-training cross-modal bridges (Centroid Shift, Early Socket Plug & Jacobian Lens).

Demonstrates:
  - Visual patch mean pooling (`pool_visual_mean`) and modality-gap removal via
    `fit_centroid_shift_map` (`R_text + delta_mu`), handing VLM visual features to a
    text-only LLM using only a text-calibrated map plus a single validation mean shift.
  - Early-depth foreign-modality socket selection (`select_early_socket_layers` half-max
    rule in the 9–27% depth band), `EarlySocketPlug.fit` (Ridge + deviation-norm matching),
    and zero-training cross-host `transfer_to_host` via a text-only Host1 -> Host2 map.
  - `pullback_unembeddings` (`v_t = J_l^T (g * u_t)`) and `JacobianLensMap.fit` aligning
    two models' hidden spaces from output-facing unembeddings alone (zero input corpus).

Run:
    uv run python examples/10_cross_modal_bridges.py --tiny-cpu
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

import platos_key as pk


def _run_tiny_cpu(seed: int) -> None:
    rng = np.random.default_rng(seed)

    print("=== 1. Visual Mean Pooling + Centroid Shift (R_text + delta_mu) ===")
    n, n_patches, d_vlm, d_llm = 160, 8, 24, 32
    S = rng.standard_normal((n, d_vlm))
    R = pk.random_semi_orthogonal(d_llm, d_vlm, rng=rng)
    shift_llm = rng.standard_normal(d_llm) * 1.5

    Z_vlm_text = S + 0.5
    Z_llm_text = 1.6 * (Z_vlm_text @ R.T) + shift_llm
    text_map = pk.ProcrustesMap.fit(Z_vlm_text[:110], Z_llm_text[:110])

    # Visual patch tokens carry a large modality gap offset relative to text tokens
    modality_gap = rng.standard_normal(d_vlm) * 4.0
    patches = (Z_vlm_text + modality_gap)[:, None, :] + 0.05 * rng.standard_normal((n, n_patches, d_vlm))
    mask = np.ones((n, n_patches), dtype=bool)
    mask[:, -2:] = False  # ignore 2 padding patches
    Z_vlm_vis = pk.pool_visual_mean(patches, mask=mask)

    err_naive = float(np.mean(np.linalg.norm(text_map.transform(Z_vlm_vis[110:]) - Z_llm_text[110:], axis=1)))
    cshift = pk.fit_centroid_shift_map(text_map, Z_vlm_vis[:110], Z_llm_text[:110])
    pred_vis = cshift.transform(Z_vlm_vis[110:])
    err_shifted = float(np.mean(np.linalg.norm(pred_vis - Z_llm_text[110:], axis=1)))
    print(f"  naive R_text L2 error on visual states : {err_naive:.3f}")
    print(f"  CentroidShiftMap L2 error              : {err_shifted:.3f} ({err_naive / max(err_shifted, 1e-9):.1f}x reduction)")

    print("\n=== 2. Early-Socket Plug & Zero-Training Cross-Host Transfer ===")
    readability = {0: 0.10, 1: 0.15, 3: 0.64, 5: 0.82, 7: 0.74, 12: 0.78, 20: 0.28, 28: 0.12}
    socket_layers = pk.select_early_socket_layers(readability, num_layers=32, low_frac=0.09, high_frac=0.27)
    print(f"  selected early socket layers (32L host): {socket_layers}")

    n_m, d_mod, d_h1, d_h2 = 240, 16, 20, 28
    Z_mod = rng.standard_normal((n_m, d_mod))
    W_true = rng.standard_normal((d_h1, d_mod)) * 0.5
    Z_h1 = Z_mod @ W_true.T + 0.05 * rng.standard_normal((n_m, d_h1)) + 1.0
    R_12 = pk.random_semi_orthogonal(d_h2, d_h1, rng=rng)
    Z_h2 = 1.3 * (Z_h1 @ R_12.T) - 0.7

    plug_h1 = pk.EarlySocketPlug.fit(Z_mod[:180], Z_h1[:180], socket_layer=socket_layers[1], alpha=1e-2)
    text_h1_to_h2 = pk.fit_ridge_map(Z_h1[:180], Z_h2[:180], alpha=1e-3, rescale=False)
    plug_h2 = plug_h1.transfer_to_host(text_h1_to_h2, target_socket_layer=6)
    _, cos_h1 = pk.retrieval_top1(plug_h1.transform(Z_mod[180:]), Z_h1[180:])
    _, cos_h2 = pk.retrieval_top1(plug_h2.transform(Z_mod[180:]), Z_h2[180:])
    print(f"  Host-1 EarlySocketPlug val cos         : {cos_h1:.4f} (layer {plug_h1.socket_layer})")
    print(f"  Host-2 zero-training transfer val cos  : {cos_h2:.4f} (layer {plug_h2.socket_layer})")

    print("\n=== 3. Jacobian-Lens Pullback Alignment (Zero Input Corpus) ===")
    vocab, d_a, d_b, d_final = 256, 16, 16, 20
    U = rng.standard_normal((vocab, d_final))
    gain = np.abs(rng.standard_normal(d_final)) + 0.5
    J_a = rng.standard_normal((d_final, d_a))
    R_ab = pk.random_semi_orthogonal(d_b, d_a, rng=rng)
    J_b = J_a @ R_ab.T

    V_a = pk.pullback_unembeddings(J_a, U, norm_gain=gain)
    jmap = pk.JacobianLensMap.fit(J_a, U, J_b, U, norm_gain_a=gain, norm_gain_b=gain)
    H_a = rng.standard_normal((40, d_a))
    err_j = float(np.max(np.abs(jmap.transform(H_a) - (H_a @ R_ab.T))))
    print(f"  pulled-back unembeddings shape         : {V_a.shape}")
    print(f"  JacobianLensMap max abs error          : {err_j:.2e}")

    with tempfile.TemporaryDirectory() as tmp:
        c_ok = np.allclose(pk.CentroidShiftMap.load(cshift.save(Path(tmp) / "c.npz")).transform(Z_vlm_vis[110:]), pred_vis)
        p_ok = np.allclose(pk.EarlySocketPlug.load(plug_h2.save(Path(tmp) / "p.npz")).transform(Z_mod[180:]), plug_h2.transform(Z_mod[180:]))
        j_ok = np.allclose(pk.JacobianLensMap.load(jmap.save(Path(tmp) / "j.npz")).transform(H_a), jmap.transform(H_a))
        print(f"  save/load round-trips exact            : cshift={c_ok}, plug={p_ok}, jacobian={j_ok}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-training cross-modal bridges demo")
    parser.add_argument("--tiny-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    _run_tiny_cpu(args.seed)


if __name__ == "__main__":
    main()
