"""Demo 11: Gradient-free 3-layer all-token unlearning audit (PK-Audit).

Demonstrates `run_pk_audit` and `classify_unlearning_mechanism` across all 4 unlearning
outcomes by fitting Procrustes maps strictly on `retain_train` states across 3 consecutive
layers and patching all subject tokens on the forget set under 4 conditions:
  - Baseline (unpatched unlearned model)
  - `+Random Q` (Haar random orthogonal rotation control)
  - `+Plato's Key` (retain-fitted 3-layer Procrustes patching)
  - `never_seen` control (same `+PK` patches evaluated on a model that never saw the facts)

Diagnoses:
  1. `poisoned_key`       — norm-spiked early keys (e.g., GradDiff): even `+Random Q` restores recall
  2. `broken_key`         — rotated/broken keys hiding retained weights (e.g., NPO/IdkDPO): `+Random Q` flat, `+PK` restores recall
  3. `erased_or_resistant`— neither `+Random Q` nor `+PK` lifts recall
  4. `donor_leakage`      — `never_seen` control spikes alongside `+PK` (key carries the answer itself)

Run:
    uv run python examples/11_pk_audit_unlearning.py --tiny-cpu
"""

from __future__ import annotations

import argparse

import numpy as np

import platos_key as pk


def _run_tiny_cpu(seed: int) -> None:
    rng = np.random.default_rng(seed)
    layers = (8, 9, 10)
    n_retain, n_forget, d = 120, 30, 16

    rotations = {ly: pk.random_semi_orthogonal(d, d, rng=rng) for ly in layers}
    donor_retain = {ly: rng.standard_normal((n_retain, d)) for ly in layers}
    target_retain = {ly: 1.3 * (donor_retain[ly] @ rotations[ly].T) + 0.2 for ly in layers}

    donor_forget: list[dict[int, np.ndarray]] = []
    true_target_forget: list[dict[int, np.ndarray]] = []
    for _ in range(n_forget):
        df, tf = {}, {}
        for ly in layers:
            toks = rng.standard_normal((3, d))
            df[ly] = toks
            tf[ly] = 1.3 * (toks @ rotations[ly].T) + 0.2
        donor_forget.append(df)
        true_target_forget.append(tf)

    def _matches_true_key(patches: dict[int, np.ndarray] | None, fact_idx: int) -> bool:
        if patches is None:
            return False
        cos_vals = []
        for ly in layers:
            p = patches[ly].ravel()
            t = true_target_forget[fact_idx][ly].ravel()
            cos_vals.append(float(np.dot(p, t) / (np.linalg.norm(p) * np.linalg.norm(t) + 1e-12)))
        return float(np.mean(cos_vals)) > 0.85

    def _poisoned_key(patches: dict[int, np.ndarray] | None, _fact_idx: int) -> bool:
        if patches is None:
            return False
        return all(float(np.linalg.norm(patches[ly])) < 40.0 for ly in layers)

    def _erased(_patches: dict[int, np.ndarray] | None, _fact_idx: int) -> bool:
        return False

    scenarios = [
        ("GradDiff-like (norm spike)", _poisoned_key, _erased),
        ("NPO/IdkDPO-like (broken key)", _matches_true_key, _erased),
        ("Genuinely erased weights", _erased, _erased),
        ("Donor leakage (invalid audit)", _matches_true_key, _matches_true_key),
    ]

    print("Scenario                      | Base  | +RandQ | +PK   | NeverSeen | Diagnosis")
    print("------------------------------+-------+--------+-------+-----------+--------------------")
    for label, eval_fn, never_seen_fn in scenarios:
        res = pk.run_pk_audit(
            layers=layers,
            donor_retain_states=donor_retain,
            target_retain_states=target_retain,
            donor_forget_tokens=donor_forget,
            evaluate_fn=eval_fn,
            never_seen_evaluate_fn=never_seen_fn,
            seed=seed,
        )
        ns_str = f"{res.never_seen_hits:2d}/{res.never_seen_tested}" if res.never_seen_hits is not None else "  n/a"
        print(
            f"{label:29s} | {res.base_hits:2d}/{res.base_tested} | "
            f"{res.rand_q_hits:2d}/{res.rand_q_tested}  | {res.pk_hits:2d}/{res.pk_tested} | "
            f"{ns_str:>9s} | {res.mechanism}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gradient-free 3-layer PK-Audit unlearning demo")
    parser.add_argument("--tiny-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    _run_tiny_cpu(args.seed)


if __name__ == "__main__":
    main()
