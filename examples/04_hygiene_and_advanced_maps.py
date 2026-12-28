"""Demo 4: Attention-sink / BOS hygiene, outlier clamping, and closed-form alignment maps.

Demonstrates:
  - Detecting no-BOS tokenizers (`needs_neutral_prefix`) and resolving a neutral `"\\n"`
    prefix (`resolve_neutral_prefix`) while warning if `<|endoftext|>` is misconfigured.
  - Auditing and clamping single-coordinate variance spikes (`audit_coordinate_outliers`,
    `clamp_coordinate_outliers`) and filtering position-0/1 attention sinks (`filter_position_mask`).
  - Full-rank anchor diagnostics (`fit_full_rank_anchors`) contrasting under-ranked (`N < d`)
    vs. full-rank (`N >= d`) fits.
  - Side-by-side comparison of closed-form maps on anisotropic/noisy hidden spaces:
    `ProcrustesMap`, `fit_read_aware_procrustes`, `fit_soft_whitened_procrustes`,
    `OrthogonalDampedMap`, `fit_deviation_norm_ridge`, and `fit_bures_wasserstein_map`.

Run:
    uv run python examples/04_hygiene_and_advanced_maps.py --tiny-cpu
    uv run python examples/04_hygiene_and_advanced_maps.py \\
        --donor meta-llama/Llama-3.1-8B --recipient Qwen/Qwen2.5-3B-Instruct
"""

from __future__ import annotations

import argparse
import warnings
from types import SimpleNamespace

import numpy as np

import platos_key as pk


def _mean_centered_cosine(pred: np.ndarray, target: np.ndarray) -> float:
    pc = pred - pred.mean(axis=0, keepdims=True)
    tc = target - target.mean(axis=0, keepdims=True)
    num = np.sum(pc * tc, axis=1)
    den = np.linalg.norm(pc, axis=1) * np.linalg.norm(tc, axis=1) + 1e-12
    return float(np.mean(num / den))


def _run_tiny_cpu(seed: int) -> None:
    rng = np.random.default_rng(seed)

    print("=== 1. No-BOS Neutral Prefix & Attention-Sink Hygiene ===")
    no_bos_tok = SimpleNamespace(bos_token=None, bos_token_id=None, eos_token="<|endoftext|>")
    bos_tok = SimpleNamespace(bos_token="<|begin_of_text|>", bos_token_id=128000, eos_token="<|end_of_text|>")
    print(f"  no-BOS tokenizer needs_neutral_prefix : {pk.needs_neutral_prefix(no_bos_tok)}")
    print(f"  BOS tokenizer    needs_neutral_prefix : {pk.needs_neutral_prefix(bos_tok)}")
    auto_prefix = pk.resolve_neutral_prefix(no_bos_tok, neutral_prefix="auto")
    print(f"  resolve_neutral_prefix(auto)          : {auto_prefix!r}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pk.resolve_neutral_prefix(no_bos_tok, prompt_prefix="<|endoftext|>", neutral_prefix="auto")
        print(f"  eos-as-prefix warnings emitted        : {len(caught)}")

    positions = np.array([0, 1, 2, 5, 0, 8])
    keep_mask = pk.filter_position_mask(positions, exclude_positions=(0, 1))
    print(f"  filter_position_mask kept             : {int(keep_mask.sum())}/{len(positions)} positions")

    print("\n=== 2. Coordinate Outlier Audit & Clamping ===")
    n_train, n_val, d = 320, 80, 48
    Z_clean = rng.standard_normal((n_train + n_val, d))
    Z_spiky = Z_clean.copy()
    # Inject a Gemma-3 / Apertus-style single-coordinate variance spike on dim 3
    Z_spiky[:, 3] *= 25.0
    report = pk.audit_coordinate_outliers(Z_spiky, max_var_share=0.25)
    print(
        f"  before clamp: max_var_share={report.max_var_share:.3f}  "
        f"outlier_dims={report.outlier_dims}  needs_clamping={report.needs_clamping}"
    )
    Z_clamped, clamp_info = pk.clamp_coordinate_outliers(
        Z_spiky, percentile=99.0, dims=report.outlier_dims
    )
    print(f"  clamped dims: {clamp_info['clamped_dims']}  untouched dim-0 max diff={np.max(np.abs(Z_clamped[:, 0] - Z_spiky[:, 0])):.1e}")

    print("\n=== 3. Full-Rank Diagnostics & Closed-Form Map Comparison ===")
    # Construct anisotropic source & target with per-channel gain skew + orthogonal noise
    R_true = pk.random_semi_orthogonal(d, d, rng=rng)
    gain_a = np.ones(d, dtype=np.float64)
    gain_b = np.ones(d, dtype=np.float64)
    gain_a[:4] = 20.0
    gain_b[:4] = 0.05

    latent = rng.standard_normal((n_train + n_val, d))
    Z_a = (latent / np.sqrt(gain_a)) + 0.1 * rng.standard_normal((n_train + n_val, d))
    Z_b = ((latent @ R_true.T) / np.sqrt(gain_b)) + 0.1 * rng.standard_normal((n_train + n_val, d))

    Za_tr, Za_va = Z_a[:n_train], Z_a[n_train:]
    Zb_tr, Zb_va = Z_b[:n_train], Z_b[n_train:]

    _, diag_low = pk.fit_full_rank_anchors(Za_tr[:20], Zb_tr[:20], min_rank_ratio=1.0)
    mp_full, diag_full = pk.fit_full_rank_anchors(Za_tr, Zb_tr, min_rank_ratio=1.0)
    print(
        f"  under-ranked fit (N=20, d={d}) : rank_ratio={diag_low['rank_ratio']:.2f}  "
        f"is_full_rank={diag_low['is_full_rank']}"
    )
    print(
        f"  full-rank fit    (N={n_train}, d={d}): rank_ratio={diag_full['rank_ratio']:.2f}  "
        f"is_full_rank={diag_full['is_full_rank']}"
    )

    maps = {
        "procrustes": mp_full,
        "read_aware": pk.fit_read_aware_procrustes(Za_tr, Zb_tr, gain_a=gain_a, gain_b=gain_b),
        "soft_whitened": pk.fit_soft_whitened_procrustes(Za_tr, Zb_tr, alpha=0.5, gamma=0.02),
        "orthogonal_damped": pk.OrthogonalDampedMap.from_targets(mp_full, Zb_tr, rank=24, shrink=0.5),
        "deviation_norm_ridge": pk.fit_deviation_norm_ridge(Za_tr, Zb_tr, alpha=1.0),
        "bures_wasserstein": pk.fit_bures_wasserstein_map(Za_tr, Zb_tr, tau=1e-3),
    }
    print("\n  Map                     | Val Ret@1 | Val Cos | Mean L2 Error")
    print("  ------------------------+-----------+---------+--------------")
    for name, mp in maps.items():
        pred = mp.transform(Za_va)
        top1, _ = pk.retrieval_top1(pred, Zb_va)
        cos = _mean_centered_cosine(pred, Zb_va)
        err = float(np.mean(np.linalg.norm(pred - Zb_va, axis=1)))
        print(f"  {name:23s} | {top1:9.3f} | {cos:7.3f} | {err:13.3f}")


def _run_live(donor_id: str, recip_id: str, layer_a: int, layer_b: int, local_only: bool) -> None:
    import torch

    prompts = [
        ("The capital city of France is", "France"),
        ("The capital city of Japan is", "Japan"),
        ("The capital city of Italy is", "Italy"),
        ("The capital city of Germany is", "Germany"),
        ("The capital city of Canada is", "Canada"),
        ("The capital city of Egypt is", "Egypt"),
        ("The capital city of India is", "India"),
        ("The capital city of Peru is", "Peru"),
    ]
    donor = pk.HFModelAdapter(
        donor_id,
        dtype=torch.bfloat16,
        neutral_prefix="auto",
        local_files_only=local_only,
    )
    recip = pk.HFModelAdapter(
        recip_id,
        dtype=torch.bfloat16,
        neutral_prefix="auto",
        local_files_only=local_only,
    )
    print(f"Donor {donor_id} needs_neutral_prefix={pk.needs_neutral_prefix(donor.tokenizer)}")
    print(f"Recip {recip_id} needs_neutral_prefix={pk.needs_neutral_prefix(recip.tokenizer)}")

    Za = np.stack(
        [donor.run(p, s, max_new_tokens=0, extract_layers=[layer_a]).keys[layer_a] for p, s in prompts]
    )
    Zb = np.stack(
        [recip.run(p, s, max_new_tokens=0, extract_layers=[layer_b]).keys[layer_b] for p, s in prompts]
    )
    aud_a = pk.audit_coordinate_outliers(Za)
    aud_b = pk.audit_coordinate_outliers(Zb)
    print(f"Donor outlier audit: max_var_share={aud_a.max_var_share:.4f}, needs_clamping={aud_a.needs_clamping}")
    print(f"Recip outlier audit: max_var_share={aud_b.max_var_share:.4f}, needs_clamping={aud_b.needs_clamping}")
    _, diag = pk.fit_full_rank_anchors(Za, Zb, map_kind="soft_whitened")
    print(f"Anchor rank diagnostics: {diag}")


def main() -> None:
    parser = argparse.ArgumentParser(description="BOS hygiene, outlier clamping, and closed-form map demo")
    parser.add_argument("--tiny-cpu", action="store_true", help="Run zero-download synthetic CPU walkthrough")
    parser.add_argument("--donor", default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--recipient", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--layer-a", type=int, default=10)
    parser.add_argument("--layer-b", type=int, default=12)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.tiny_cpu:
        _run_tiny_cpu(args.seed)
    else:
        _run_live(args.donor, args.recipient, args.layer_a, args.layer_b, args.local_files_only)


if __name__ == "__main__":
    main()
