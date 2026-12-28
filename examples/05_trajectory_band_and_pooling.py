"""Demo 5: Multi-layer trajectory alignment, earlier-subject masking, donor pooling & disjoint hub validation.

Demonstrates:
  - Selecting a contiguous middle-layer band (`select_layer_band`) and fitting/saving
    a multi-layer `TrajectoryMap` across unequal model depths and widths.
  - Round-tripping `SteeringVector.save()` / `SteeringVector.load()`.
  - Multi-donor `pool_mapped_states` (post-average norm rescaling) and
    `SubjectDeltaBank.merge(mode="post_norm_matched")`.
  - Disjoint-entity hub verification (`validate_hub_disjoint`), showing how a shared-fact
    identity null inflates alignment while collapsing on strictly disjoint entity halves.
  - Live `TrajectoryBridge.swap(..., mask_earlier_subject_tokens=True)` when given HF models.

Run:
    uv run python examples/05_trajectory_band_and_pooling.py --tiny-cpu
    uv run python examples/05_trajectory_band_and_pooling.py \\
        --donor meta-llama/Llama-3.1-8B --recipient Qwen/Qwen2.5-3B-Instruct
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

import platos_key as pk


def _run_tiny_cpu(seed: int) -> None:
    rng = np.random.default_rng(seed)

    print("=== 1. Contiguous Layer Band & TrajectoryMap ===")
    donor_band = pk.select_layer_band(32, low_frac=0.25, high_frac=0.40)
    recip_band = pk.select_layer_band(36, low_frac=0.27, high_frac=0.40)
    k = min(len(donor_band), len(recip_band))
    layer_pairs = list(zip(donor_band[:k], recip_band[:k], strict=True))
    print(f"  layer_pairs (32L -> 36L): {layer_pairs}")

    n, d_a, d_b = 180, 32, 24
    donor_layers: dict[int, np.ndarray] = {}
    recip_layers: dict[int, np.ndarray] = {}
    for la, lb in layer_pairs:
        R = pk.random_semi_orthogonal(d_b, d_a, rng=rng)
        Za = rng.standard_normal((n, d_a))
        donor_layers[la] = Za
        recip_layers[lb] = 1.4 * (Za @ R.T) + 0.05 * rng.standard_normal((n, d_b))

    traj = pk.TrajectoryMap.fit(
        {la: donor_layers[la][:140] for la, _ in layer_pairs},
        {lb: recip_layers[lb][:140] for _, lb in layer_pairs},
        layer_pairs=layer_pairs,
        map_kind="soft_whitened",
    )
    mapped_val = dict(traj.transform({la: donor_layers[la][140:] for la, _ in layer_pairs}))
    with tempfile.TemporaryDirectory() as tmp:
        p = traj.save(Path(tmp) / "traj.npz")
        loaded = pk.TrajectoryMap.load(p)
        reloaded_val = dict(loaded.transform({la: donor_layers[la][140:] for la, _ in layer_pairs}))
        max_diff = max(
            float(np.max(np.abs(mapped_val[lb] - reloaded_val[lb]))) for _, lb in layer_pairs
        )
        print(f"  TrajectoryMap save/load max diff : {max_diff:.2e}")

        # SteeringVector save/load round-trip
        sv = pk.SteeringVector(
            vector=rng.standard_normal(d_b),
            layer=layer_pairs[0][1],
            model_id="recip_demo",
            metadata={"direction": "demo_direction"},
        )
        sv_path = sv.save(Path(tmp) / "steering.npz")
        sv_loaded = pk.SteeringVector.load(sv_path)
        print(
            f"  SteeringVector save/load exact   : "
            f"{bool(np.allclose(sv.vector, sv_loaded.vector, atol=1e-12))}"
        )

    print("\n=== 2. Norm-Matched 3-Donor Pooling & SubjectDeltaBank Merge ===")
    truth = rng.standard_normal((60, d_b))
    truth = truth / np.linalg.norm(truth, axis=1, keepdims=True) * 10.0
    donors_mapped = [truth + 1.8 * rng.standard_normal((60, d_b)) for _ in range(3)]
    pooled_raw = pk.pool_mapped_states(donors_mapped, rescale_to_mean_norm=False)
    pooled_norm = pk.pool_mapped_states(donors_mapped, rescale_to_mean_norm=True)
    mean_donor_norm = float(np.mean([np.linalg.norm(x, axis=1).mean() for x in donors_mapped]))
    single_mse = float(np.mean((donors_mapped[0] - truth) ** 2))
    pooled_mse = float(np.mean((pooled_norm - truth) ** 2))
    print(f"  donor mean norm       : {mean_donor_norm:.3f}")
    print(f"  unrescaled pool norm  : {float(np.linalg.norm(pooled_raw, axis=1).mean()):.3f} (shrunk)")
    print(f"  post_norm_matched norm: {float(np.linalg.norm(pooled_norm, axis=1).mean()):.3f} (restored)")
    print(f"  MSE single -> pooled  : {single_mse:.3f} -> {pooled_mse:.3f}")

    # SubjectDeltaBank.merge(mode="post_norm_matched")
    subjects = [f"Entity_{i}" for i in range(10)]
    ident_map = pk.ProcrustesMap(
        mu_a=np.zeros(d_b),
        mu_b=np.zeros(d_b),
        rotation=np.eye(d_b),
        scale=1.0,
    )
    recip_zeros = np.zeros((10, d_b), dtype=np.float64)
    banks = [
        pk.SubjectDeltaBank.build(
            subjects=subjects,
            donor_states=donors_mapped[k_i][:10],
            recipient_states=recip_zeros,
            key_map=ident_map,
            recipient_layer=12,
            donor_model=f"donor_{k_i}",
            recipient_model="recip_demo",
        )
        for k_i in range(3)
    ]
    merged = pk.SubjectDeltaBank.merge(banks, mode="post_norm_matched")
    print(f"  SubjectDeltaBank.merge(post_norm_matched): {len(merged.subjects)} subjects merged")

    print("\n=== 3. Disjoint-Split Multi-Model Hub Validation ===")
    n_hub, d_lat = 400, 16
    shared_lat = rng.standard_normal((n_hub, d_lat))
    group_ids = [f"subj_{i % 200}" for i in range(n_hub)]
    model_keys = {}
    for m_name, d_m in (("model_a", 24), ("model_b", 28), ("model_c", 32)):
        R_m = pk.random_semi_orthogonal(d_m, d_lat, rng=rng)
        model_keys[m_name] = shared_lat @ R_m.T + 0.15 * rng.standard_normal((n_hub, d_m))
    hub_rep = pk.validate_hub_disjoint(model_keys, group_ids=group_ids, dim=16, seed=seed)
    print(f"  shared-fact identity null cos : {hub_rep['shared_fact_identity_null_cos']:.4f} (leaky!)")
    print(f"  disjoint identity null cos    : {hub_rep['disjoint_identity_null_cos']:.4f}")
    print(f"  disjoint Gaussian null cos    : {hub_rep['disjoint_gaussian_null_cos']:.4f}")
    print(f"  real disjoint GPA hub cos     : {hub_rep['disjoint_hub_mean_cos']:.4f}")


def _run_live(donor_id: str, recip_id: str, local_only: bool) -> None:
    import torch

    donor = pk.HFModelAdapter(
        donor_id, dtype=torch.bfloat16, neutral_prefix="auto", local_files_only=local_only
    )
    recip = pk.HFModelAdapter(
        recip_id, dtype=torch.bfloat16, neutral_prefix="auto", local_files_only=local_only
    )
    donor_band = pk.select_layer_band(donor.num_layers, low_frac=0.25, high_frac=0.38)
    recip_band = pk.select_layer_band(recip.num_layers, low_frac=0.28, high_frac=0.40)
    k = min(len(donor_band), len(recip_band))
    layer_pairs = list(zip(donor_band[:k], recip_band[:k], strict=True))
    anchors = [
        ("The capital city of France is", "France"),
        ("The capital city of Japan is", "Japan"),
        ("The capital city of Italy is", "Italy"),
        ("The capital city of Germany is", "Germany"),
        ("The capital city of Brazil is", "Brazil"),
        ("The capital city of Egypt is", "Egypt"),
    ]
    d_layers = {la: [] for la, _ in layer_pairs}
    r_layers = {lb: [] for _, lb in layer_pairs}
    for p, s in anchors:
        dk = donor.run(p, s, max_new_tokens=0, extract_layers=[la for la, _ in layer_pairs]).keys
        rk = recip.run(p, s, max_new_tokens=0, extract_layers=[lb for _, lb in layer_pairs]).keys
        for la, lb in layer_pairs:
            d_layers[la].append(dk[la])
            r_layers[lb].append(rk[lb])
    traj = pk.TrajectoryMap.fit(
        {la: np.stack(v) for la, v in d_layers.items()},
        {lb: np.stack(v) for lb, v in r_layers.items()},
        layer_pairs=layer_pairs,
        map_kind="procrustes",
    )
    tbridge = pk.TrajectoryBridge(donor_id, recip_id, traj)
    res = tbridge.swap(
        "The capital city of France is",
        "France",
        into="The capital city of Japan is",
        target_subject="Japan",
        mask_earlier_subject_tokens=True,
        donor=donor,
        recipient=recip,
    )
    print(f"TrajectoryBridge swap ({layer_pairs}): before={res.before!r} -> after={res.after!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Trajectory alignment, donor pooling & disjoint hub demo")
    parser.add_argument("--tiny-cpu", action="store_true")
    parser.add_argument("--donor", default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--recipient", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.tiny_cpu:
        _run_tiny_cpu(args.seed)
    else:
        _run_live(args.donor, args.recipient, args.local_files_only)


if __name__ == "__main__":
    main()
