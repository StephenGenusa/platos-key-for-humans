"""Demo 8: Zero-pair cross-model alignment via FastICA + Co-Activation QAP + Mutual-NN Procrustes.

Demonstrates:
  - Recovering an unknown orthogonal rotation, scale, and shift between two activation
    clouds with ZERO paired rows (`fit_unpaired_procrustes`).
  - Evaluating alignment quality without ground-truth pairs via `unpaired_confidence_score`
    against Haar random rotations (`confidence > haar_p999`).
  - Isotropic Gaussian negative control showing the Haar confidence gate cleanly rejects
    unidentifiable / insufficient-structure distributions instead of shipping a false alignment.
  - Optional `--activations-a` / `--activations-b` `.npy` inputs for real model hidden states.

Run:
    uv run python examples/08_unpaired_fastica_qap.py --tiny-cpu
    uv run python examples/08_unpaired_fastica_qap.py \\
        --activations-a donor_states.npy --activations-b recip_states.npy --k-ica 64
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import platos_key as pk


def _structured_non_gaussian_latents(n: int, d: int, *, rng: np.random.Generator) -> np.ndarray:
    n_topics = max(6, d // 2 + 2)
    topic_gates = (rng.random((n, n_topics)) < 0.25).astype(np.float64)
    incidence = np.zeros((n_topics, d), dtype=np.float64)
    for j in range(d):
        incidence[j % n_topics, j] = 1.0 + 0.15 * (j % 4)
        incidence[(2 * j + 1) % n_topics, j] = 0.7 + 0.1 * ((j + 1) % 3)
        incidence[(j * j + 3) % n_topics, j] = 0.4 + 0.05 * (j % 5)
    drive = topic_gates @ incidence
    sparse = rng.exponential(scale=1.0, size=(n, d)) * (rng.random((n, d)) < 0.35)
    return sparse * (0.3 + 2.5 * drive) + 0.05 * rng.exponential(scale=1.0, size=(n, d))


def _run_tiny_cpu(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, d = 1200, 12

    print("=== 1. Structured Non-Gaussian Latents (Completely Shuffled Rows) ===")
    S = _structured_non_gaussian_latents(n, d, rng=rng)
    R_a = pk.random_semi_orthogonal(d, d, rng=rng)
    R_b = pk.random_semi_orthogonal(d, d, rng=rng)
    Z_a = S @ R_a.T + rng.standard_normal(d)
    Z_b_paired = 1.7 * (S @ R_b.T) + rng.standard_normal(d) * 1.5
    Z_b_shuffled = Z_b_paired[rng.permutation(n)]

    res = pk.fit_unpaired_procrustes(
        Z_a, Z_b_shuffled, k_ica=d, n_qap_restarts=12, refine_iters=6, seed=seed
    )
    Z_b_hat = res.key_map.transform(Z_a)
    top1, cos = pk.retrieval_top1(Z_b_hat, Z_b_paired)
    print(f"  unsupervised confidence : {res.confidence:.4f}")
    print(f"  Haar random p99.9 bar   : {res.haar_p999:.4f}")
    print(f"  gate accepted           : {res.confidence > res.haar_p999}")
    print(f"  trusted ICA directions  : {res.n_trusted_dirs}/{d}")
    print(f"  hidden ground-truth cos : {cos:.4f}  (Ret@1={top1:.4f})")

    print("\n=== 2. Isotropic Gaussian Negative Control (Unidentifiable Rotation) ===")
    G = rng.standard_normal((500, d))
    R_g = pk.random_semi_orthogonal(d, d, rng=rng)
    G_b_shuf = (G @ R_g.T)[rng.permutation(500)]
    res_null = pk.fit_unpaired_procrustes(
        G, G_b_shuf, k_ica=d, n_qap_restarts=5, refine_iters=3, seed=seed + 1
    )
    print(f"  unsupervised confidence : {res_null.confidence:.4f}")
    print(f"  Haar random p99.9 bar   : {res_null.haar_p999:.4f}")
    print(f"  gate accepted           : {res_null.confidence > res_null.haar_p999} (expected False)")


def _run_from_npy(path_a: Path, path_b: Path, k_ica: int, seed: int) -> None:
    Z_a = np.load(path_a)
    Z_b = np.load(path_b)
    res = pk.fit_unpaired_procrustes(Z_a, Z_b, k_ica=k_ica, seed=seed)
    print(
        f"Unpaired fit ({Z_a.shape} -> {Z_b.shape}): "
        f"confidence={res.confidence:.4f}, haar_p999={res.haar_p999:.4f}, "
        f"accepted={res.confidence > res.haar_p999}, trusted_dirs={res.n_trusted_dirs}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Unpaired FastICA + QAP + MNN Procrustes demo")
    parser.add_argument("--tiny-cpu", action="store_true")
    parser.add_argument("--activations-a", type=Path, default=None)
    parser.add_argument("--activations-b", type=Path, default=None)
    parser.add_argument("--k-ica", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.activations_a and args.activations_b and not args.tiny_cpu:
        _run_from_npy(args.activations_a, args.activations_b, args.k_ica, args.seed)
    else:
        _run_tiny_cpu(args.seed)


if __name__ == "__main__":
    main()
