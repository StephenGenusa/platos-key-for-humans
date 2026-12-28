"""GPU empirical ablation for BOS hygiene, closed-form maps, trajectory bands, and donor pooling.

Evaluates representation-alignment techniques on real locally cached
cross-family models on CounterFact with strict subject-disjoint splits and all
mandatory negative controls (random rotation, shuffled fit, norm-matched noise,
L0 token-identity baseline, and disjoint-entity hub splits):

  - BOS hygiene & outliers: No-BOS neutral prefix ("\\n") vs raw, pos-0 exclusion, and
    coordinate-outlier audit across Qwen2.5-3B-Instruct, Llama-3.1-8B,
    Mistral-7B-v0.1, and Qwen2.5-7B.
  - Closed-form maps: Full-rank Procrustes vs low-rank (N=200) vs soft-whitened,
    read-aware (real next-block RMSNorm gains), orthogonal-residual-damped,
    Bures-Wasserstein, and deviation-norm Ridge maps.
  - Trajectory band: Single-layer swap vs 5-layer contiguous TrajectoryMap band
    with and without RoPE-preserving ``mask_earlier_subject_tokens``.
  - Multi-donor pooling & hub: Single-donor vs 3-donor norm-matched pooling
    (``pool_mapped_states``) and 4-model ``validate_hub_disjoint`` hub audit.

Usage:
    .venv/bin/python examples/bench_alignment_maps_trajectory_pooling.py \\
        --out benchmarks/alignment_maps_trajectory_pooling.json
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from platos_key.bench import environment_info, file_sha256, wilson_interval
from platos_key.datasets import (
    DEFAULT_COMPLETION_PREFIX,
    Fact,
    fact_matches,
    filter_answer_in_subject,
    load_counterfact,
    sample_swap_partners,
    split_by_subject,
)
from platos_key.distill import fit_full_rank_anchors, retrieval_top1
from platos_key.maps import (
    KeyMap,
    OrthogonalDampedMap,
    ProcrustesMap,
    fit_bures_wasserstein_map,
    fit_deviation_norm_ridge,
    fit_read_aware_procrustes,
    fit_soft_whitened_procrustes,
    pool_mapped_states,
    random_rotation_control,
    validate_hub_disjoint,
)
from platos_key.model import HFModelAdapter, extract_keys_for_facts, needs_neutral_prefix
from platos_key.trajectory import TrajectoryMap
from platos_key.utils import audit_coordinate_outliers, filter_norm_outliers


def _git_provenance() -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return sha, dirty
    except Exception:
        return "unknown", False


def _next_block_rmsnorm_gain(adapter: HFModelAdapter, layer_1idx: int) -> np.ndarray:
    """Extract the next-block input LayerNorm/RMSNorm gain vector after 1-indexed ``layer_1idx``."""
    model = adapter.model
    layers = getattr(getattr(model, "model", model), "layers", None)
    if layers is not None and 0 <= layer_1idx < len(layers):
        blk = layers[layer_1idx]
        ln = getattr(blk, "input_layernorm", None) or getattr(blk, "ln_1", None)
        if ln is not None and hasattr(ln, "weight"):
            return np.abs(ln.weight.detach().float().cpu().numpy()).astype(np.float64)
    norm = getattr(getattr(model, "model", model), "norm", None)
    if norm is not None and hasattr(norm, "weight"):
        return np.abs(norm.weight.detach().float().cpu().numpy()).astype(np.float64)
    return np.ones(adapter.hidden_size, dtype=np.float64)


def _mean_centered_cosine(pred: np.ndarray, target: np.ndarray) -> float:
    pc = pred - pred.mean(axis=0, keepdims=True)
    tc = target - target.mean(axis=0, keepdims=True)
    num = np.sum(pc * tc, axis=1)
    den = np.linalg.norm(pc, axis=1) * np.linalg.norm(tc, axis=1) + 1e-12
    return float(np.mean(num / den))


def _eval_swap_vectors(
    recipient: HFModelAdapter,
    swap_pairs: list[tuple[Fact, Fact]],
    patch_by_layer: dict[int, np.ndarray],
    *,
    batch_size: int = 32,
    max_new_tokens: int = 8,
    match_mode: str = "first_clause",
    mask_earlier_subject_tokens: bool = False,
) -> dict[str, Any]:
    """Evaluate counterfactual swap accuracy (target prompt patched with donor subject key)."""
    prompts = [target.prompt for _src, target in swap_pairs]
    subjects = [target.subject for _src, target in swap_pairs]
    n = len(swap_pairs)
    hits = 0
    retained_orig = 0
    distinct_answers_hit: set[str] = set()

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        if patch_by_layer:
            patch_arg = [(ly, arr[start:end]) for ly, arr in patch_by_layer.items()]
        else:
            patch_arg = None
        results = recipient.run_batch(
            prompts[start:end],
            subjects[start:end],
            max_new_tokens=max_new_tokens,
            patch=patch_arg,
            mask_earlier_subject_tokens=mask_earlier_subject_tokens,
        )
        for idx, res in enumerate(results):
            src, tgt = swap_pairs[start + idx]
            if fact_matches(res.text, src, match_mode=match_mode):  # type: ignore[arg-type]
                hits += 1
                distinct_answers_hit.add(src.answer.strip().lower())
            if fact_matches(res.text, tgt, match_mode=match_mode):  # type: ignore[arg-type]
                retained_orig += 1

    lo, hi = wilson_interval(hits, n)
    return {
        "hits": int(hits),
        "tested": int(n),
        "rate": round(hits / n, 4) if n else 0.0,
        "ci95": [round(lo, 4), round(hi, 4)],
        "retained_original_hits": int(retained_orig),
        "retained_original_rate": round(retained_orig / n, 4) if n else 0.0,
        "distinct_answers_hit": len(distinct_answers_hit),
    }


def _unload_adapter(adapter: HFModelAdapter) -> None:
    if hasattr(adapter, "model") and adapter.model is not None:
        adapter.model.to("cpu")
    adapter.__dict__.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU ablation for BOS hygiene, closed-form maps, trajectory bands, and donor pooling")
    parser.add_argument("--dataset", default="archive/research/counterfact.json")
    parser.add_argument("--n-facts", type=int, default=2600)
    parser.add_argument("--n-swap-test", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="benchmarks/alignment_maps_trajectory_pooling.json")
    args = parser.parse_args()

    t_start = time.perf_counter()
    git_commit, dirty = _git_provenance()
    dataset_path = Path(args.dataset)
    dataset_sha = file_sha256(dataset_path)

    all_facts = load_counterfact(dataset_path)
    filtered = filter_answer_in_subject([f for f in all_facts if f.is_eval])
    rng = np.random.default_rng(args.seed)
    idx_sub = rng.choice(len(filtered), size=min(args.n_facts, len(filtered)), replace=False)
    facts = [filtered[int(i)] for i in sorted(idx_sub.tolist())]

    split_labels = split_by_subject(facts, train_frac=0.80, val_frac=0.08, seed=args.seed)
    train_idx = np.array([i for i, s in enumerate(split_labels) if s == "train"], dtype=np.int64)
    val_idx = np.array([i for i, s in enumerate(split_labels) if s == "val"], dtype=np.int64)
    test_idx = np.array([i for i, s in enumerate(split_labels) if s == "test"], dtype=np.int64)

    # Check strict zero subject overlap
    train_subjs = {facts[int(i)].subject.strip().lower() for i in train_idx}
    val_subjs = {facts[int(i)].subject.strip().lower() for i in val_idx}
    test_subjs = {facts[int(i)].subject.strip().lower() for i in test_idx}
    assert not (train_subjs & test_subjs)
    assert not (val_subjs & test_subjs)

    recip_id = "Qwen/Qwen2.5-3B-Instruct"
    donor_primary_id = "meta-llama/Llama-3.1-8B"
    donor_mistral_id = "mistralai/Mistral-7B-v0.1"
    donor_qwen7_id = "Qwen/Qwen2.5-7B"

    recip_band = [10, 11, 12, 13, 14]
    recip_l0 = 12
    llama_band = [8, 9, 10, 11, 12]
    llama_l0 = 10
    mistral_l0 = 12
    qwen7_l0 = 9

    model_info: dict[str, Any] = {}
    outlier_audits: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. Extract recipient states: RAW (no prefix) vs NEUTRAL_PREFIX="auto"
    # ------------------------------------------------------------------
    print(f"[1/5] Extracting recipient {recip_id} (raw vs neutral_prefix='auto')...")
    recip_raw = HFModelAdapter(
        recip_id,
        dtype=torch.bfloat16,
        chat_mode=False,
        prompt_prefix="",
        neutral_prefix=None,
        local_files_only=True,
    )
    recip_needs_np = needs_neutral_prefix(recip_raw.tokenizer)
    model_info["recipient"] = {
        "model_id": recip_id,
        "hidden_size": recip_raw.hidden_size,
        "num_layers": recip_raw.num_layers,
        "dtype": "bfloat16",
        "needs_neutral_prefix": recip_needs_np,
        "layer_single": recip_l0,
        "layer_band": recip_band,
        "layer_selection": "fixed_mid_band",
    }
    recip_gain = _next_block_rmsnorm_gain(recip_raw, recip_l0)

    # Extract raw (no prefix) at single layer for BOS neutral-prefix hygiene comparison
    rk_raw = extract_keys_for_facts(
        recip_raw,
        facts,
        name="qwen25_3b_raw",
        layers=[recip_l0],
        batch_size=args.batch_size,
        match_mode="first_clause",
        exclude_positions=(0,),
        show_progress=False,
    )
    _unload_adapter(recip_raw)

    # Extract recipient with neutral_prefix="auto" ("\n") + completion prefix across full band + L0
    recip_clean = HFModelAdapter(
        recip_id,
        dtype=torch.bfloat16,
        chat_mode=False,
        prompt_prefix=DEFAULT_COMPLETION_PREFIX,
        neutral_prefix="auto",
        local_files_only=True,
    )
    rk_clean = extract_keys_for_facts(
        recip_clean,
        facts,
        name="qwen25_3b_clean",
        layers=[1, *recip_band],
        batch_size=args.batch_size,
        match_mode="first_clause",
        exclude_positions=(0,),
        show_progress=False,
    )
    r_audit = audit_coordinate_outliers(rk_clean.keys[recip_l0])
    outlier_audits[recip_id] = {
        "layer": recip_l0,
        "max_var_share": round(r_audit.max_var_share, 5),
        "outlier_dims": list(r_audit.outlier_dims),
        "tok_rms_outliers": int(np.sum(r_audit.tok_rms_outliers)),
        "needs_clamping": bool(r_audit.needs_clamping),
        "raw_pos0_excluded_count": int(rk_raw.metadata.get("excluded_positions_count", 0)),
        "clean_pos0_excluded_count": int(rk_clean.metadata.get("excluded_positions_count", 0)),
    }
    first_ans_tok_ids = [
        (recip_clean.tokenizer.encode(" " + f.answer, add_special_tokens=False) or [0])[0]
        for f in facts
    ]
    _unload_adapter(recip_clean)

    # ------------------------------------------------------------------
    # 2. Extract Donor 1: Llama-3.1-8B (band + L1)
    # ------------------------------------------------------------------
    print(f"[2/5] Extracting donor 1: {donor_primary_id}...")
    d1 = HFModelAdapter(
        donor_primary_id,
        dtype=torch.bfloat16,
        chat_mode=False,
        prompt_prefix=DEFAULT_COMPLETION_PREFIX,
        neutral_prefix="auto",
        local_files_only=True,
    )
    model_info["donor_primary"] = {
        "model_id": donor_primary_id,
        "hidden_size": d1.hidden_size,
        "num_layers": d1.num_layers,
        "dtype": "bfloat16",
        "needs_neutral_prefix": needs_neutral_prefix(d1.tokenizer),
        "layer_single": llama_l0,
        "layer_band": llama_band,
    }
    llama_gain = _next_block_rmsnorm_gain(d1, llama_l0)
    dk_llama = extract_keys_for_facts(
        d1,
        facts,
        name="llama31_8b",
        layers=[1, *llama_band],
        batch_size=args.batch_size,
        match_mode="first_clause",
        exclude_positions=(0,),
        show_progress=False,
    )
    l_audit = audit_coordinate_outliers(dk_llama.keys[llama_l0])
    outlier_audits[donor_primary_id] = {
        "layer": llama_l0,
        "max_var_share": round(l_audit.max_var_share, 5),
        "outlier_dims": list(l_audit.outlier_dims),
        "tok_rms_outliers": int(np.sum(l_audit.tok_rms_outliers)),
        "needs_clamping": bool(l_audit.needs_clamping),
    }
    _unload_adapter(d1)

    # ------------------------------------------------------------------
    # 3. Extract Donor 2: Mistral-7B-v0.1
    # ------------------------------------------------------------------
    print(f"[3/5] Extracting donor 2: {donor_mistral_id}...")
    d2 = HFModelAdapter(
        donor_mistral_id,
        dtype=torch.bfloat16,
        chat_mode=False,
        prompt_prefix=DEFAULT_COMPLETION_PREFIX,
        neutral_prefix="auto",
        local_files_only=True,
    )
    model_info["donor_mistral"] = {
        "model_id": donor_mistral_id,
        "hidden_size": d2.hidden_size,
        "num_layers": d2.num_layers,
        "dtype": "bfloat16",
        "needs_neutral_prefix": needs_neutral_prefix(d2.tokenizer),
        "layer_single": mistral_l0,
    }
    dk_mistral = extract_keys_for_facts(
        d2,
        facts,
        name="mistral_7b",
        layers=[mistral_l0],
        batch_size=args.batch_size,
        match_mode="first_clause",
        show_progress=False,
    )
    m_audit = audit_coordinate_outliers(dk_mistral.keys[mistral_l0])
    outlier_audits[donor_mistral_id] = {
        "layer": mistral_l0,
        "max_var_share": round(m_audit.max_var_share, 5),
        "outlier_dims": list(m_audit.outlier_dims),
        "tok_rms_outliers": int(np.sum(m_audit.tok_rms_outliers)),
        "needs_clamping": bool(m_audit.needs_clamping),
    }
    _unload_adapter(d2)

    # ------------------------------------------------------------------
    # 4. Extract Donor 3: Qwen2.5-7B
    # ------------------------------------------------------------------
    print(f"[4/5] Extracting donor 3: {donor_qwen7_id}...")
    d3 = HFModelAdapter(
        donor_qwen7_id,
        dtype=torch.bfloat16,
        chat_mode=False,
        prompt_prefix=DEFAULT_COMPLETION_PREFIX,
        neutral_prefix="auto",
        local_files_only=True,
    )
    model_info["donor_qwen7b"] = {
        "model_id": donor_qwen7_id,
        "hidden_size": d3.hidden_size,
        "num_layers": d3.num_layers,
        "dtype": "bfloat16",
        "needs_neutral_prefix": needs_neutral_prefix(d3.tokenizer),
        "layer_single": qwen7_l0,
    }
    dk_qwen7 = extract_keys_for_facts(
        d3,
        facts,
        name="qwen25_7b",
        layers=[qwen7_l0],
        batch_size=args.batch_size,
        match_mode="first_clause",
        show_progress=False,
    )
    q7_audit = audit_coordinate_outliers(dk_qwen7.keys[qwen7_l0])
    outlier_audits[donor_qwen7_id] = {
        "layer": qwen7_l0,
        "max_var_share": round(q7_audit.max_var_share, 5),
        "outlier_dims": list(q7_audit.outlier_dims),
        "tok_rms_outliers": int(np.sum(q7_audit.tok_rms_outliers)),
        "needs_clamping": bool(q7_audit.needs_clamping),
    }
    _unload_adapter(d3)

    # ------------------------------------------------------------------
    # Build disjoint test swap pairs where ALL models recall both source and target
    # ------------------------------------------------------------------
    joint_test_indices = [
        int(i)
        for i in test_idx
        if rk_clean.recalled[int(i)]
        and dk_llama.recalled[int(i)]
        and dk_mistral.recalled[int(i)]
        and dk_qwen7.recalled[int(i)]
    ]
    swap_idx_pairs = sample_swap_partners(
        facts, joint_test_indices, first_ans_tok_ids, cap=args.n_swap_test, seed=args.seed
    )
    swap_pairs = [(facts[i], facts[j]) for i, j in swap_idx_pairs]
    src_positions = np.array([i for i, _j in swap_idx_pairs], dtype=np.int64)
    tgt_positions = np.array([j for _i, j in swap_idx_pairs], dtype=np.int64)
    print(
        f"Selected {len(swap_pairs)} joint-recall disjoint test swap pairs "
        f"(from {len(joint_test_indices)} joint test facts)."
    )

    # Clean training filter (outlier-free)
    Za_all = dk_llama.keys[llama_l0].astype(np.float64)
    Zb_all = rk_clean.keys[recip_l0].astype(np.float64)
    clean_train = train_idx[
        filter_norm_outliers({0: Za_all[train_idx]}, max_norm_ratio=5.0)
        & filter_norm_outliers({0: Zb_all[train_idx]}, max_norm_ratio=5.0)
    ]

    Za_tr, Zb_tr = Za_all[clean_train], Zb_all[clean_train]
    Za_val = Za_all[val_idx]
    Za_src = Za_all[src_positions]

    # Fit closed-form alignment maps
    mp_full, full_rank_diag = fit_full_rank_anchors(
        Za_tr, Zb_tr, map_kind="procrustes", min_rank_ratio=1.0
    )
    mp_lowrank, low_rank_diag = fit_full_rank_anchors(
        Za_tr[:200], Zb_tr[:200], map_kind="procrustes", min_rank_ratio=1.0
    )
    mp_soft = fit_soft_whitened_procrustes(Za_tr, Zb_tr, alpha=0.5, gamma=0.02)
    mp_read_aware = fit_read_aware_procrustes(
        Za_tr, Zb_tr, gain_a=llama_gain, gain_b=recip_gain
    )
    mp_orth_damped = OrthogonalDampedMap.from_targets(mp_full, Zb_tr, rank=256, shrink=0.5)
    mp_bw = fit_bures_wasserstein_map(Za_tr, Zb_tr, tau=1e-2)
    mp_dnr = fit_deviation_norm_ridge(Za_tr, Zb_tr, alpha=10.0)

    # Mandatory negative controls
    assert isinstance(mp_full, ProcrustesMap)
    mp_rand_rot = random_rotation_control(mp_full, seed=args.seed)
    perm_shuf = np.random.default_rng(args.seed + 7).permutation(len(Za_tr))
    mp_shuffled = ProcrustesMap.fit(Za_tr[perm_shuf], Zb_tr)
    # L1 (token-identity / shallowest block) baseline
    mp_l1_shallow = ProcrustesMap.fit(
        dk_llama.keys[1][clean_train].astype(np.float64),
        rk_clean.keys[1][clean_train].astype(np.float64),
    )

    # Raw (no prefix) hygiene baseline map
    Zb_raw_all = rk_raw.keys[recip_l0].astype(np.float64)
    mp_raw_hygiene = ProcrustesMap.fit(Za_tr, Zb_raw_all[clean_train])

    # Contiguous 5-layer band TrajectoryMap
    traj_map = TrajectoryMap.fit(
        {ly: dk_llama.keys[ly][clean_train].astype(np.float64) for ly in llama_band},
        {ly: rk_clean.keys[ly][clean_train].astype(np.float64) for ly in recip_band},
        layer_pairs=list(zip(llama_band, recip_band, strict=True)),
        map_kind="soft_whitened",
        alpha=0.5,
        gamma=0.02,
    )
    # Random-rotation trajectory control
    traj_rand_maps: dict[int, ProcrustesMap] = {}
    for idx_ly, (la, lb) in enumerate(zip(llama_band, recip_band, strict=True)):
        base_p = ProcrustesMap.fit(
            dk_llama.keys[la][clean_train].astype(np.float64),
            rk_clean.keys[lb][clean_train].astype(np.float64),
        )
        traj_rand_maps[lb] = random_rotation_control(base_p, seed=args.seed + 100 + idx_ly)

    # 3-donor maps + pooling + 4-model disjoint hub validation
    mp_mistral = ProcrustesMap.fit(
        dk_mistral.keys[mistral_l0][clean_train].astype(np.float64), Zb_tr
    )
    mp_qwen7 = ProcrustesMap.fit(
        dk_qwen7.keys[qwen7_l0][clean_train].astype(np.float64), Zb_tr
    )
    mapped_llama_src = mp_full.transform(Za_src)
    mapped_mistral_src = mp_mistral.transform(
        dk_mistral.keys[mistral_l0][src_positions].astype(np.float64)
    )
    mapped_qwen7_src = mp_qwen7.transform(
        dk_qwen7.keys[qwen7_l0][src_positions].astype(np.float64)
    )
    pooled_unrescaled = pool_mapped_states(
        [mapped_llama_src, mapped_mistral_src, mapped_qwen7_src],
        rescale_to_mean_norm=False,
    )
    pooled_norm_matched = pool_mapped_states(
        [mapped_llama_src, mapped_mistral_src, mapped_qwen7_src],
        rescale_to_mean_norm=True,
    )

    # 4-model disjoint-split GPA hub validation
    hub_disjoint_report = validate_hub_disjoint(
        {
            "qwen25_3b": rk_clean.keys[recip_l0].astype(np.float64),
            "llama31_8b": dk_llama.keys[llama_l0].astype(np.float64),
            "mistral_7b": dk_mistral.keys[mistral_l0].astype(np.float64),
            "qwen25_7b": dk_qwen7.keys[qwen7_l0].astype(np.float64),
        },
        group_ids=[f.subject.strip().lower() for f in facts],
        dim=256,
        seed=args.seed,
    )

    # ------------------------------------------------------------------
    # 5. Reload recipient and run ALL swap evaluations & controls on GPU
    # ------------------------------------------------------------------
    print(f"[5/5] Running GPU swap evaluations on {recip_id}...")
    recip_eval = HFModelAdapter(
        recip_id,
        dtype=torch.bfloat16,
        chat_mode=False,
        prompt_prefix=DEFAULT_COMPLETION_PREFIX,
        neutral_prefix="auto",
        local_files_only=True,
    )

    def _eval_map_condition(name: str, mp: KeyMap, layer: int = recip_l0) -> dict[str, Any]:
        src_in = dk_llama.keys[1 if layer == 1 else llama_l0][src_positions].astype(np.float64)
        val_in = dk_llama.keys[1 if layer == 1 else llama_l0][val_idx].astype(np.float64)
        val_tgt = rk_clean.keys[layer][val_idx].astype(np.float64)
        val_pred = mp.transform(val_in)
        res = _eval_swap_vectors(
            recip_eval,
            swap_pairs,
            {layer: mp.transform(src_in)},
            batch_size=32,
        )
        ret_top1, ret_cos = retrieval_top1(val_pred, val_tgt)
        res["val_retrieval_top1"] = round(float(ret_top1), 4)
        res["val_mean_cosine"] = round(float(ret_cos), 4)
        print(f"  {name:28s}: {res['hits']:3d}/{res['tested']} ({res['rate']*100:5.1f}%)  ret@1={res['val_retrieval_top1']:.3f}")
        return res

    # Norm-matched isotropic Gaussian noise control
    noise_rng = np.random.default_rng(args.seed + 999)
    tgt_vecs = Zb_all[tgt_positions]
    tgt_norms = np.linalg.norm(tgt_vecs, axis=1, keepdims=True)
    raw_noise = noise_rng.standard_normal(tgt_vecs.shape)
    noise_vecs = (raw_noise / np.maximum(np.linalg.norm(raw_noise, axis=1, keepdims=True), 1e-12)) * tgt_norms

    m12_results: dict[str, Any] = {
        "unsteered_baseline": _eval_swap_vectors(recip_eval, swap_pairs, {}, batch_size=32),
        "procrustes_baseline": {
            **_eval_map_condition("procrustes_baseline", mp_full),
            "rank_diagnostics": full_rank_diag,
        },
        "procrustes_low_rank_n200": {
            **_eval_map_condition("procrustes_low_rank_n200", mp_lowrank),
            "rank_diagnostics": low_rank_diag,
        },
        "soft_whitened": _eval_map_condition("soft_whitened", mp_soft),
        "read_aware": _eval_map_condition("read_aware", mp_read_aware),
        "orthogonal_damped": _eval_map_condition("orthogonal_damped", mp_orth_damped),
        "bures_wasserstein": _eval_map_condition("bures_wasserstein", mp_bw),
        "deviation_norm_ridge": _eval_map_condition("deviation_norm_ridge", mp_dnr),
        "control_random_rotation": _eval_map_condition("control_random_rotation", mp_rand_rot),
        "control_shuffled_fit": _eval_map_condition("control_shuffled_fit", mp_shuffled),
        "control_norm_matched_noise": _eval_swap_vectors(
            recip_eval, swap_pairs, {recip_l0: noise_vecs}, batch_size=32
        ),
        "control_l1_token_identity": _eval_map_condition("control_l1_token_identity", mp_l1_shallow, layer=1),
    }

    # Contiguous band trajectory (unmasked vs masked earlier subject tokens + random control)
    traj_patches = dict(
        traj_map.transform(
            {ly: dk_llama.keys[ly][src_positions].astype(np.float64) for ly in llama_band}
        )
    )
    traj_rand_patches = {
        lb: traj_rand_maps[lb].transform(dk_llama.keys[la][src_positions].astype(np.float64))
        for la, lb in zip(llama_band, recip_band, strict=True)
    }
    m13_results = {
        "single_layer_baseline": m12_results["procrustes_baseline"],
        "trajectory_band_unmasked": _eval_swap_vectors(
            recip_eval, swap_pairs, traj_patches, batch_size=32, mask_earlier_subject_tokens=False
        ),
        "trajectory_band_masked_earlier_subject": _eval_swap_vectors(
            recip_eval, swap_pairs, traj_patches, batch_size=32, mask_earlier_subject_tokens=True
        ),
        "trajectory_control_random_rotation": _eval_swap_vectors(
            recip_eval, swap_pairs, traj_rand_patches, batch_size=32, mask_earlier_subject_tokens=True
        ),
    }
    print(
        f"  {'trajectory_band_unmasked':28s}: {m13_results['trajectory_band_unmasked']['hits']:3d}/{m13_results['trajectory_band_unmasked']['tested']}"
    )
    print(
        f"  {'trajectory_band_masked':28s}: {m13_results['trajectory_band_masked_earlier_subject']['hits']:3d}/{m13_results['trajectory_band_masked_earlier_subject']['tested']}"
    )

    # 3-donor pooling
    m14_results = {
        "single_donor_llama31_8b": _eval_swap_vectors(
            recip_eval, swap_pairs, {recip_l0: mapped_llama_src}, batch_size=32
        ),
        "single_donor_mistral_7b": _eval_swap_vectors(
            recip_eval, swap_pairs, {recip_l0: mapped_mistral_src}, batch_size=32
        ),
        "single_donor_qwen25_7b": _eval_swap_vectors(
            recip_eval, swap_pairs, {recip_l0: mapped_qwen7_src}, batch_size=32
        ),
        "pool_3donor_unrescaled": _eval_swap_vectors(
            recip_eval, swap_pairs, {recip_l0: pooled_unrescaled}, batch_size=32
        ),
        "pool_3donor_post_norm_matched": _eval_swap_vectors(
            recip_eval, swap_pairs, {recip_l0: pooled_norm_matched}, batch_size=32
        ),
        "disjoint_hub_validation": hub_disjoint_report,
    }
    print(
        f"  {'pool_3donor_post_norm_matched':28s}: {m14_results['pool_3donor_post_norm_matched']['hits']:3d}/{m14_results['pool_3donor_post_norm_matched']['tested']}"
    )
    _unload_adapter(recip_eval)

    # Evaluate raw no-prefix recipient on same swap pairs for direct apples-to-apples
    recip_raw_eval = HFModelAdapter(
        recip_id,
        dtype=torch.bfloat16,
        chat_mode=False,
        prompt_prefix="",
        neutral_prefix=None,
        local_files_only=True,
    )
    raw_val_pred = mp_raw_hygiene.transform(Za_val)
    raw_swap_res = _eval_swap_vectors(
        recip_raw_eval,
        swap_pairs,
        {recip_l0: mp_raw_hygiene.transform(Za_src)},
        batch_size=32,
    )
    raw_top1, raw_cos = retrieval_top1(raw_val_pred, Zb_raw_all[val_idx])
    raw_swap_res["val_retrieval_top1"] = round(float(raw_top1), 4)
    raw_swap_res["val_mean_cosine"] = round(float(raw_cos), 4)
    _unload_adapter(recip_raw_eval)

    m11_results = {
        "qwen25_3b_raw_no_prefix": raw_swap_res,
        "qwen25_3b_neutral_prefix_auto": m12_results["procrustes_baseline"],
        "coordinate_outlier_audits": outlier_audits,
    }

    elapsed_s = round(time.perf_counter() - t_start, 2)
    artifact = {
        "schema": 1,
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit,
        "dirty": dirty,
        "generator": (
            f"examples/bench_alignment_maps_trajectory_pooling.py --dataset {args.dataset} "
            f"--n-facts {args.n_facts} --n-swap-test {args.n_swap_test} "
            f"--seed {args.seed} --out {args.out}"
        ),
        "description": (
            "GPU empirical ablation on CounterFact across cross-family models: "
            "compares no-BOS neutral prefix hygiene, full-rank vs low-rank Procrustes, soft-whitened, "
            "read-aware, orthogonal-damped, Bures-Wasserstein, and deviation-norm Ridge maps, "
            "5-layer contiguous TrajectoryMap with RoPE-preserving earlier-subject masking, "
            "3-donor post-norm-matched pooling, and 4-model disjoint-split GPA hub validation "
            "against random-rotation, shuffled-fit, norm-matched-noise, and L1 shallow baselines."
        ),
        "elapsed_seconds": elapsed_s,
        "environment": environment_info(),
        "dataset": {
            "name": "CounterFact",
            "path": str(args.dataset),
            "sha256": dataset_sha,
            "total_loaded": len(all_facts),
            "after_is_eval_and_answer_in_subject_filter": len(filtered),
            "sampled_n": len(facts),
            "train_n": int(len(train_idx)),
            "clean_train_n": int(len(clean_train)),
            "val_n": int(len(val_idx)),
            "test_n": int(len(test_idx)),
            "joint_recall_test_n": len(joint_test_indices),
            "swap_test_pairs_n": len(swap_pairs),
            "subject_overlap_train_test": 0,
            "subject_overlap_val_test": 0,
        },
        "protocol": {
            "split_function": "split_by_subject",
            "train_frac": 0.80,
            "val_frac": 0.08,
            "test_frac": 0.12,
            "seed": args.seed,
            "match_mode": "first_clause",
            "position": "subject",
            "patch_span": "last",
            "max_norm_ratio": 5.0,
            "max_new_tokens": 8,
            "chat_mode": False,
        },
        "models": model_info,
        "results": {
            "bos_hygiene_and_outlier_audit": m11_results,
            "closed_form_maps_and_controls": m12_results,
            "contiguous_trajectory_band": m13_results,
            "multi_donor_pooling_and_disjoint_hub": m14_results,
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(f"Saved alignment ablation artifact to {out_path} in {elapsed_s}s.")


if __name__ == "__main__":
    main()
