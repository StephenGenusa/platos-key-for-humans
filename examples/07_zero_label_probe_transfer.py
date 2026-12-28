"""Demo 7: Zero-label probe transfer, multi-depth folding, LOFO averaging & Topic Orthogonalization.

Demonstrates:
  - Training a `MeanShiftProbe` (`gamma=1.0`) on donor activations and folding it
    offline via `probe.port(map_target_to_donor)` into a single target-space dot product.
  - Multi-depth 3-layer concatenation via `MultiDepthProbe.from_ported_map`.
  - Leave-One-Family-Out (`lofo_average_probes`) unit-normalized averaging across 3 donors.
  - Recalibrating trigger thresholds using ONLY unlabeled target negatives
    (`calibrate_negative_threshold`) vs. reusing the donor's raw threshold.
  - Computing the 95th-percentile random-direction null bar (`random_direction_auroc_bar`).
  - Purifying a transported steering/refusal vector via Gram-Schmidt `orthogonalize_topic`.

Run:
    uv run python examples/07_zero_label_probe_transfer.py --tiny-cpu
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

import platos_key as pk


def _run_tiny_cpu(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n_cal, n_cls, d_target = 250, 200, 32

    # True binary concept direction in target space
    true_dir = rng.standard_normal(d_target)
    true_dir /= np.linalg.norm(true_dir)

    # Target activations (3 depths: L8, L12, L16)
    Z_t_cal = rng.standard_normal((n_cal, d_target)) + 0.5
    H_t_pos = rng.standard_normal((n_cls, d_target)) + 1.8 * true_dir + 0.5
    H_t_neg = rng.standard_normal((n_cls, d_target)) - 1.8 * true_dir + 0.5

    print("=== 1. Native Target Probe & 95th-Pct Random-Direction Null Bar ===")
    native = pk.MeanShiftProbe.fit(H_t_pos[:120], H_t_neg[:120], gamma=1.0)
    native_auroc = pk.binary_auroc(native.score(H_t_pos[120:]), native.score(H_t_neg[120:]))
    rand_bar = pk.random_direction_auroc_bar(
        H_t_pos[120:], H_t_neg[120:], n_draws=400, percentile=95.0, seed=seed
    )
    print(f"  native target AUROC         : {native_auroc:.4f}")
    print(f"  random-direction 95pct bar  : {rand_bar:.4f}")

    print("\n=== 2. Zero-Label Single-Source & 3-Family LOFO Probe Porting ===")
    ported_probes: list[pk.MeanShiftProbe] = []
    donor_specs = [("donor_llama", 48, 1.5), ("donor_mistral", 40, 0.8), ("donor_qwen", 36, 2.2)]
    first_donor_probe = None
    first_donor_neg_cal = None
    first_donor_cal = None

    for name, d_d, scale in donor_specs:
        R = pk.random_semi_orthogonal(d_d, d_target, rng=rng)
        shift = rng.standard_normal(d_d) * 2.0
        # Unlabeled calibration anchors + labeled donor examples (noisy views of same concept)
        Z_d_cal = scale * (Z_t_cal @ R.T) + shift + 0.35 * rng.standard_normal((n_cal, d_d))
        H_d_pos = scale * (H_t_pos[:120] @ R.T) + shift + 0.7 * rng.standard_normal((120, d_d))
        H_d_neg = scale * (H_t_neg[:120] @ R.T) + shift + 0.7 * rng.standard_normal((120, d_d))

        probe_d = pk.MeanShiftProbe.fit(H_d_pos, H_d_neg, gamma=1.0)
        map_t_to_d = pk.ProcrustesMap.fit(Z_t_cal, Z_d_cal)
        ported = probe_d.port(map_t_to_d)
        ported_probes.append(ported)

        # Verify exact equivalence between folded dot product and explicit mapping
        folded = ported.score(H_t_pos[120:130])
        explicit = probe_d.score(map_t_to_d.transform(H_t_pos[120:130]))
        auroc = pk.binary_auroc(ported.score(H_t_pos[120:]), ported.score(H_t_neg[120:]))
        print(
            f"  {name:15s} zero-label AUROC={auroc:.4f}  "
            f"fold_err={float(np.max(np.abs(folded - explicit))):.1e}"
        )
        if first_donor_probe is None:
            first_donor_probe = probe_d
            first_donor_neg_cal = scale * (H_t_neg[:120] @ R.T) + shift
            first_donor_cal = Z_d_cal

    lofo_vec = pk.lofo_average_probes(ported_probes)
    lofo_auroc = pk.binary_auroc(H_t_pos[120:] @ lofo_vec, H_t_neg[120:] @ lofo_vec)
    print(f"  3-family LOFO averaged AUROC    : {lofo_auroc:.4f}")

    print("\n=== 3. Multi-Depth 3-Layer Concatenation Probe ===")
    assert first_donor_probe is not None and first_donor_cal is not None
    t_layers_cal = {
        8: 0.7 * Z_t_cal + 0.5 * rng.standard_normal((n_cal, d_target)),
        12: Z_t_cal,
        16: 0.7 * Z_t_cal + 0.5 * rng.standard_normal((n_cal, d_target)),
    }
    Z_cat_cal = np.concatenate([t_layers_cal[8], t_layers_cal[12], t_layers_cal[16]], axis=1)
    mp_cat = pk.fit_ridge_map(Z_cat_cal, first_donor_cal, alpha=10.0, rescale=False)
    md_probe = pk.MultiDepthProbe.from_ported_map(first_donor_probe, mp_cat, layers=[8, 12, 16])
    pos_layers = {8: H_t_pos[120:], 12: H_t_pos[120:], 16: H_t_pos[120:]}
    neg_layers = {8: H_t_neg[120:], 12: H_t_neg[120:], 16: H_t_neg[120:]}
    md_auroc = pk.binary_auroc(
        md_probe.score_layers(pos_layers), md_probe.score_layers(neg_layers)
    )
    print(f"  MultiDepthProbe (L8+L12+L16) AUROC: {md_auroc:.4f}")

    print("\n=== 4. Unlabeled Negative-Only Threshold Calibration (target_fpr=0.05) ===")
    assert first_donor_neg_cal is not None
    ported0 = ported_probes[0]
    raw_donor_thr = pk.calibrate_negative_threshold(
        first_donor_probe.score(first_donor_neg_cal), target_fpr=0.05
    )
    cal_target_thr = pk.calibrate_negative_threshold(
        ported0.score(H_t_neg[:120]), target_fpr=0.05
    )
    test_neg_scores = ported0.score(H_t_neg[120:])
    test_pos_scores = ported0.score(H_t_pos[120:])
    print(f"  uncalibrated donor threshold FPR : {float(np.mean(test_neg_scores > raw_donor_thr)):.3f}")
    print(
        f"  calibrated target threshold FPR  : {float(np.mean(test_neg_scores > cal_target_thr)):.3f}  "
        f"(TPR={float(np.mean(test_pos_scores > cal_target_thr)):.3f})"
    )

    print("\n=== 5. Topic Orthogonalization & Persistence ===")
    topic_vec = rng.standard_normal(d_target)
    contaminated = ported0.weight + 2.5 * topic_vec
    purified = pk.orthogonalize_topic(contaminated, topic_vec, preserve_norm=True)
    print(f"  |dot(purified, topic)| : {abs(float(np.dot(purified, topic_vec))):.2e}")
    print(
        f"  norm preserved         : "
        f"{bool(np.isclose(np.linalg.norm(purified), np.linalg.norm(contaminated), rtol=1e-10))}"
    )
    with tempfile.TemporaryDirectory() as tmp:
        p = ported0.save(Path(tmp) / "ported_probe.npz")
        loaded = pk.MeanShiftProbe.load(p)
        print(
            f"  probe save/load exact  : "
            f"{bool(np.allclose(loaded.score(H_t_pos[120:130]), ported0.score(H_t_pos[120:130])))}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-label probe transfer & Topic Orthogonalization demo")
    parser.add_argument("--tiny-cpu", action="store_true", help="Run zero-download CPU walkthrough")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    _run_tiny_cpu(args.seed)


if __name__ == "__main__":
    main()
