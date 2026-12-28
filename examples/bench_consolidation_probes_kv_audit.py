"""GPU empirical validation for Woodbury consolidation, Next-Token Diff KL, zero-label probes, unpaired FastICA-QAP, KV bridges, and PK-Audit.

Validates modular alignment, consolidation, probe transfer, KV, and audit techniques on real locally
cached cross-family models (Llama-3.1-8B, Mistral-7B-v0.1, Qwen2.5-7B ->
Qwen2.5-3B-Instruct, plus Qwen2.5-1.5B-Instruct for Next-Token Diff KL) on
CounterFact with strict subject-disjoint splits and mandatory controls:

  - Weight consolidation & KL diff: Permanent donor-OFF sequential Woodbury null-space weight
    consolidation into recipient MLP down_proj (vs baseline, shuffled imprint,
    and random-rotation imprint controls) + retention on 100 untouched facts +
    Post-MLP-LN detector + Next-Token Diff KL (alpha=0 identity vs alpha=1).
  - Zero-label probe transfer: Zero-label MeanShiftProbe transfer across 3 donor families,
    3-layer MultiDepthProbe concatenation, 3-family LOFO averaging, unlabeled
    negative-only threshold calibration vs raw donor threshold, random-direction
    95th-pct AUROC null bar, and Topic Orthogonalization.
  - Unpaired FastICA-QAP alignment: Unpaired FastICA + Co-Activation QAP + iterative MNN
    Procrustes alignment from completely shuffled real hidden states vs paired
    ProcrustesMap and Haar random rotation control.
  - Prefix-KV cassettes, pre-RoPE KV PLS/3-bit, & PK-Audit: Real Qwen2.5-3B Prefix-KV cassette + BridgedCassetteRouter
    (SHA-256 bit-identical unrouted prompts), real KV key 3-bit unit-sphere
    compression + pre-RoPE TwoBlockPLSMap, and real 3-layer PK-Audit.

Usage:
    .venv/bin/python examples/bench_consolidation_probes_kv_audit.py \\
        --out benchmarks/consolidation_probes_kv_audit.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from platos_key.audit import run_pk_audit
from platos_key.bench import environment_info, file_sha256, wilson_interval
from platos_key.consolidate import (
    apply_next_token_diff_kl,
    consolidate_trajectory_woodbury,
    detect_post_mlp_layernorm,
    extract_next_token_diffs,
)
from platos_key.datasets import (
    DEFAULT_COMPLETION_PREFIX,
    Fact,
    fact_matches,
    filter_answer_in_subject,
    load_counterfact,
    split_by_subject,
)
from platos_key.distill import retrieval_top1
from platos_key.kv_align import (
    TwoBlockPLSMap,
    apply_rope,
    dequantize_unit_sphere_3bit,
    invert_rope,
    quantize_unit_sphere_3bit,
)
from platos_key.kv_cassette import BridgedCassetteRouter, KVCassette, KVCassetteStore
from platos_key.maps import (
    ProcrustesMap,
    fit_ridge_map,
    random_rotation_control,
)
from platos_key.model import HFModelAdapter, extract_keys_for_facts
from platos_key.probes import (
    MeanShiftProbe,
    MultiDepthProbe,
    binary_auroc,
    calibrate_negative_threshold,
    lofo_average_probes,
    orthogonalize_topic,
    random_direction_auroc_bar,
)
from platos_key.trajectory import TrajectoryMap
from platos_key.unpaired import fit_unpaired_procrustes
from platos_key.utils import filter_norm_outliers

GEO_RELATIONS = frozenset(
    {"P17", "P19", "P20", "P27", "P30", "P36", "P37", "P131", "P159", "P495", "P740", "P937"}
)


def _git_provenance() -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return sha, dirty
    except Exception:
        return "unknown", False


def _mean_centered_cosine(pred: np.ndarray, target: np.ndarray) -> float:
    pc = pred - pred.mean(axis=0, keepdims=True)
    tc = target - target.mean(axis=0, keepdims=True)
    num = np.sum(pc * tc, axis=1)
    den = np.linalg.norm(pc, axis=1) * np.linalg.norm(tc, axis=1) + 1e-12
    return float(np.mean(num / den))


def _unload_adapter(adapter: HFModelAdapter) -> None:
    if hasattr(adapter, "model") and adapter.model is not None:
        adapter.model.to("cpu")
    adapter.__dict__.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _eval_direct_recall(
    adapter: HFModelAdapter,
    facts: list[Fact],
    *,
    batch_size: int = 32,
    max_new_tokens: int = 8,
) -> dict[str, Any]:
    prompts = [f.prompt for f in facts]
    subjects = [f.subject for f in facts]
    hits = 0
    for start in range(0, len(facts), batch_size):
        end = min(start + batch_size, len(facts))
        res_list = adapter.run_batch(
            prompts[start:end], subjects[start:end], max_new_tokens=max_new_tokens
        )
        for idx, res in enumerate(res_list):
            if fact_matches(res.text, facts[start + idx], match_mode="first_clause"):
                hits += 1
    n = len(facts)
    lo, hi = wilson_interval(hits, n)
    return {
        "hits": int(hits),
        "tested": int(n),
        "rate": round(hits / n, 4) if n else 0.0,
        "ci95": [round(lo, 4), round(hi, 4)],
    }


def _snapshot_down_proj(model: torch.nn.Module, layers_1idx: list[int]) -> dict[int, torch.Tensor]:
    blocks = getattr(getattr(model, "model", model), "layers")
    return {
        ly: blocks[ly - 1].mlp.down_proj.weight.detach().clone().cpu()
        for ly in layers_1idx
    }


def _restore_down_proj(model: torch.nn.Module, snap: dict[int, torch.Tensor]) -> None:
    blocks = getattr(getattr(model, "model", model), "layers")
    with torch.no_grad():
        for ly, w_cpu in snap.items():
            param = blocks[ly - 1].mlp.down_proj.weight
            param.copy_(w_cpu.to(device=param.device, dtype=param.dtype))


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU validation for Woodbury consolidation, probes, unpaired FastICA-QAP, KV tools, and PK-Audit")
    parser.add_argument("--dataset", default="archive/research/counterfact.json")
    parser.add_argument("--n-facts", type=int, default=2400)
    parser.add_argument("--n-imprint", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="benchmarks/consolidation_probes_kv_audit.json")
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

    split_labels = split_by_subject(facts, train_frac=0.72, val_frac=0.10, seed=args.seed)
    train_idx = np.array([i for i, s in enumerate(split_labels) if s == "train"], dtype=np.int64)
    val_idx = np.array([i for i, s in enumerate(split_labels) if s == "val"], dtype=np.int64)
    test_idx = np.array([i for i, s in enumerate(split_labels) if s == "test"], dtype=np.int64)

    recip_id = "Qwen/Qwen2.5-3B-Instruct"
    donor_llama_id = "meta-llama/Llama-3.1-8B"
    donor_mistral_id = "mistralai/Mistral-7B-v0.1"
    donor_qwen7_id = "Qwen/Qwen2.5-7B"
    small_kl_id = "Qwen/Qwen2.5-1.5B-Instruct"

    recip_band = [10, 11, 12, 13, 14]
    llama_band = [8, 9, 10, 11, 12]
    recip_l0 = 12
    llama_l0 = 10
    mistral_l0 = 12
    qwen7_l0 = 9

    # ------------------------------------------------------------------
    # Extract activations from all 4 models sequentially
    # ------------------------------------------------------------------
    print(f"[1/5] Extracting recipient {recip_id}...")
    recip = HFModelAdapter(
        recip_id,
        dtype=torch.bfloat16,
        chat_mode=False,
        prompt_prefix=DEFAULT_COMPLETION_PREFIX,
        neutral_prefix="auto",
        local_files_only=True,
    )
    has_post_mlp_ln, post_ln_names = detect_post_mlp_layernorm(recip.model)
    rk = extract_keys_for_facts(
        recip,
        facts,
        name="qwen25_3b",
        layers=recip_band,
        batch_size=args.batch_size,
        match_mode="first_clause",
        show_progress=False,
    )
    recip_meta = {
        "model_id": recip_id,
        "hidden_size": recip.hidden_size,
        "num_layers": recip.num_layers,
        "dtype": "bfloat16",
        "post_mlp_layernorm_detected": has_post_mlp_ln,
        "post_mlp_layernorm_modules": post_ln_names,
    }
    _unload_adapter(recip)

    print(f"[2/5] Extracting donor 1 {donor_llama_id}...")
    d_llama = HFModelAdapter(
        donor_llama_id,
        dtype=torch.bfloat16,
        chat_mode=False,
        prompt_prefix=DEFAULT_COMPLETION_PREFIX,
        neutral_prefix="auto",
        local_files_only=True,
    )
    dk_llama = extract_keys_for_facts(
        d_llama,
        facts,
        name="llama31_8b",
        layers=llama_band,
        batch_size=args.batch_size,
        match_mode="first_clause",
        show_progress=False,
    )
    llama_meta = {
        "model_id": donor_llama_id,
        "hidden_size": d_llama.hidden_size,
        "num_layers": d_llama.num_layers,
        "dtype": "bfloat16",
    }
    # Grab a batch of real k_proj pre-RoPE states from Llama L10 for pre-RoPE KV alignment
    llama_sample_texts = [facts[int(i)].prompt for i in train_idx[:128]]
    llama_k_proj = getattr(getattr(d_llama.model, "model", d_llama.model), "layers")[llama_l0 - 1].self_attn.k_proj
    llama_k_rows: list[np.ndarray] = []
    with torch.inference_mode():
        for txt in llama_sample_texts:
            ids = d_llama.tokenizer(txt, return_tensors="pt").to(d_llama.device)
            captured_k: list[torch.Tensor] = []

            def _hook_l(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
                captured_k.append(out[:, -1, :].detach().float().cpu())

            h_k = llama_k_proj.register_forward_hook(_hook_l)
            try:
                d_llama.model(**ids, use_cache=False)
            finally:
                h_k.remove()
            llama_k_rows.append(captured_k[0][0].numpy())
    llama_k_mat = np.stack(llama_k_rows, axis=0).astype(np.float64)
    _unload_adapter(d_llama)

    print(f"[3/5] Extracting donor 2 {donor_mistral_id} and donor 3 {donor_qwen7_id}...")
    d_mis = HFModelAdapter(
        donor_mistral_id,
        dtype=torch.bfloat16,
        chat_mode=False,
        prompt_prefix=DEFAULT_COMPLETION_PREFIX,
        neutral_prefix="auto",
        local_files_only=True,
    )
    dk_mis = extract_keys_for_facts(
        d_mis,
        facts,
        name="mistral_7b",
        layers=[mistral_l0],
        batch_size=args.batch_size,
        match_mode="first_clause",
        show_progress=False,
    )
    mis_meta = {
        "model_id": donor_mistral_id,
        "hidden_size": d_mis.hidden_size,
        "num_layers": d_mis.num_layers,
        "dtype": "bfloat16",
    }
    _unload_adapter(d_mis)

    d_q7 = HFModelAdapter(
        donor_qwen7_id,
        dtype=torch.bfloat16,
        chat_mode=False,
        prompt_prefix=DEFAULT_COMPLETION_PREFIX,
        neutral_prefix="auto",
        local_files_only=True,
    )
    dk_q7 = extract_keys_for_facts(
        d_q7,
        facts,
        name="qwen25_7b",
        layers=[qwen7_l0],
        batch_size=args.batch_size,
        match_mode="first_clause",
        show_progress=False,
    )
    q7_meta = {
        "model_id": donor_qwen7_id,
        "hidden_size": d_q7.hidden_size,
        "num_layers": d_q7.num_layers,
        "dtype": "bfloat16",
    }
    _unload_adapter(d_q7)

    # Clean training indices
    Za_llama = dk_llama.keys[llama_l0].astype(np.float64)
    Zb_recip = rk.keys[recip_l0].astype(np.float64)
    clean_train = train_idx[
        filter_norm_outliers({0: Za_llama[train_idx]}, max_norm_ratio=5.0)
        & filter_norm_outliers({0: Zb_recip[train_idx]}, max_norm_ratio=5.0)
    ]

    # ==================================================================
    # Zero-Label Probe Transfer, Multi-Depth, LOFO, Calibration & Topic Orthogonalization
    # ==================================================================
    print("[4/5] Running zero-label probe transfer & unpaired FastICA-QAP alignment...")
    is_geo = np.array([f.relation in GEO_RELATIONS for f in facts], dtype=bool)
    tr_pos = clean_train[is_geo[clean_train]]
    tr_neg = clean_train[~is_geo[clean_train]]
    val_neg = val_idx[~is_geo[val_idx]]
    te_pos = test_idx[is_geo[test_idx]]
    te_neg = test_idx[~is_geo[test_idx]]

    # Native target probe (upper bound)
    native_probe = MeanShiftProbe.fit(Zb_recip[tr_pos], Zb_recip[tr_neg], gamma=1.0)
    native_auroc = binary_auroc(native_probe.score(Zb_recip[te_pos]), native_probe.score(Zb_recip[te_neg]))
    rand_dir_bar = random_direction_auroc_bar(
        Zb_recip[te_pos], Zb_recip[te_neg], n_draws=1000, percentile=95.0, seed=args.seed
    )

    # Zero-label ported probes from 3 donor families (target -> source maps fold offline!)
    probe_llama = MeanShiftProbe.fit(Za_llama[tr_pos], Za_llama[tr_neg], gamma=1.0)
    map_r_to_llama = ProcrustesMap.fit(Zb_recip[clean_train], Za_llama[clean_train])
    ported_llama = probe_llama.port(map_r_to_llama)
    auroc_llama = binary_auroc(ported_llama.score(Zb_recip[te_pos]), ported_llama.score(Zb_recip[te_neg]))

    Za_mis = dk_mis.keys[mistral_l0].astype(np.float64)
    probe_mis = MeanShiftProbe.fit(Za_mis[tr_pos], Za_mis[tr_neg], gamma=1.0)
    map_r_to_mis = ProcrustesMap.fit(Zb_recip[clean_train], Za_mis[clean_train])
    ported_mis = probe_mis.port(map_r_to_mis)
    auroc_mis = binary_auroc(ported_mis.score(Zb_recip[te_pos]), ported_mis.score(Zb_recip[te_neg]))

    Za_q7 = dk_q7.keys[qwen7_l0].astype(np.float64)
    probe_q7 = MeanShiftProbe.fit(Za_q7[tr_pos], Za_q7[tr_neg], gamma=1.0)
    map_r_to_q7 = ProcrustesMap.fit(Zb_recip[clean_train], Za_q7[clean_train])
    ported_q7 = probe_q7.port(map_r_to_q7)
    auroc_q7 = binary_auroc(ported_q7.score(Zb_recip[te_pos]), ported_q7.score(Zb_recip[te_neg]))

    # 3-family LOFO averaged probe
    lofo_vec = lofo_average_probes([ported_llama, ported_mis, ported_q7])
    auroc_lofo = binary_auroc(Zb_recip[te_pos] @ lofo_vec, Zb_recip[te_neg] @ lofo_vec)

    # 3-layer MultiDepthProbe ([10, 12, 14] concatenated -> Llama L10)
    md_layers = [10, 12, 14]
    Zb_cat_tr = np.concatenate([rk.keys[ly][clean_train].astype(np.float64) for ly in md_layers], axis=1)
    mp_cat = fit_ridge_map(Zb_cat_tr, Za_llama[clean_train], alpha=20.0, rescale=False)
    md_probe = MultiDepthProbe.from_ported_map(probe_llama, mp_cat, layers=md_layers)
    md_pos_scores = md_probe.score_layers({ly: rk.keys[ly][te_pos].astype(np.float64) for ly in md_layers})
    md_neg_scores = md_probe.score_layers({ly: rk.keys[ly][te_neg].astype(np.float64) for ly in md_layers})
    auroc_multidepth = binary_auroc(md_pos_scores, md_neg_scores)

    # Negative-only threshold calibration vs raw donor threshold
    donor_raw_thr = calibrate_negative_threshold(probe_llama.score(Za_llama[val_neg]), target_fpr=0.05)
    cal_target_thr = calibrate_negative_threshold(ported_llama.score(Zb_recip[val_neg]), target_fpr=0.05)
    te_neg_scores = ported_llama.score(Zb_recip[te_neg])
    te_pos_scores = ported_llama.score(Zb_recip[te_pos])
    fpr_uncalibrated = float(np.mean(te_neg_scores > donor_raw_thr))
    fpr_calibrated = float(np.mean(te_neg_scores > cal_target_thr))
    tpr_calibrated = float(np.mean(te_pos_scores > cal_target_thr))

    # Topic Orthogonalization check on real vectors
    topic_vec = Zb_recip[tr_pos].mean(axis=0) - Zb_recip[tr_neg].mean(axis=0)
    purified_vec = orthogonalize_topic(ported_llama.weight, topic_vec, preserve_norm=True)
    orth_residual_dot = abs(float(np.dot(purified_vec, topic_vec)))

    m22_results = {
        "task": "counterfact_geography_vs_non_geography",
        "counts": {
            "train_pos": int(len(tr_pos)),
            "train_neg": int(len(tr_neg)),
            "val_neg_calibration": int(len(val_neg)),
            "test_pos": int(len(te_pos)),
            "test_neg": int(len(te_neg)),
        },
        "native_target_auroc": round(native_auroc, 4),
        "random_direction_95pct_bar": round(rand_dir_bar, 4),
        "zero_label_ported_llama31_auroc": round(auroc_llama, 4),
        "zero_label_ported_mistral7b_auroc": round(auroc_mis, 4),
        "zero_label_ported_qwen25_7b_auroc": round(auroc_q7, 4),
        "zero_label_lofo_3family_auroc": round(auroc_lofo, 4),
        "zero_label_multidepth_3layer_auroc": round(auroc_multidepth, 4),
        "threshold_calibration": {
            "target_fpr": 0.05,
            "uncalibrated_donor_threshold": round(donor_raw_thr, 4),
            "uncalibrated_test_fpr": round(fpr_uncalibrated, 4),
            "calibrated_target_threshold": round(cal_target_thr, 4),
            "calibrated_test_fpr": round(fpr_calibrated, 4),
            "calibrated_test_tpr": round(tpr_calibrated, 4),
        },
        "topic_orthogonalization": {
            "residual_dot": orth_residual_dot,
            "norm_preserved": bool(
                np.isclose(np.linalg.norm(purified_vec), np.linalg.norm(ported_llama.weight), rtol=1e-9)
            ),
        },
    }
    print(
        f"  Zero-label Probes: native={native_auroc:.3f}  lofo={auroc_lofo:.3f}  "
        f"multidepth={auroc_multidepth:.3f}  rand95={rand_dir_bar:.3f}  "
        f"cal_fpr={fpr_calibrated:.3f} (uncal={fpr_uncalibrated:.3f})"
    )

    # ==================================================================
    # Unpaired FastICA + QAP + MNN Procrustes vs Paired Procrustes
    # ==================================================================
    shuf_perm = np.random.default_rng(args.seed + 23).permutation(len(clean_train))
    unpaired_res = fit_unpaired_procrustes(
        Za_llama[clean_train],
        Zb_recip[clean_train][shuf_perm],
        k_ica=32,
        n_qap_restarts=10,
        refine_iters=6,
        seed=args.seed,
        max_mnn_samples=1500,
    )
    paired_map = ProcrustesMap.fit(Za_llama[clean_train], Zb_recip[clean_train])
    haar_map = random_rotation_control(paired_map, seed=args.seed)

    val_a = Za_llama[val_idx]
    val_b = Zb_recip[val_idx]
    unpaired_top1, unpaired_cos = retrieval_top1(unpaired_res.key_map.transform(val_a), val_b)
    paired_top1, paired_cos = retrieval_top1(paired_map.transform(val_a), val_b)
    haar_top1, haar_cos = retrieval_top1(haar_map.transform(val_a), val_b)
    m23_results = {
        "train_n_unpaired": int(len(clean_train)),
        "val_n": int(len(val_idx)),
        "k_ica": 32,
        "unpaired": {
            "confidence": round(unpaired_res.confidence, 4),
            "haar_p999": round(unpaired_res.haar_p999, 4),
            "beats_haar_p999": bool(unpaired_res.confidence > unpaired_res.haar_p999),
            "n_trusted_dirs": int(unpaired_res.n_trusted_dirs),
            "val_retrieval_top1": round(float(unpaired_top1), 4),
            "val_mean_cosine": round(float(unpaired_cos), 4),
        },
        "paired_procrustes_reference": {
            "val_retrieval_top1": round(float(paired_top1), 4),
            "val_mean_cosine": round(float(paired_cos), 4),
        },
        "control_haar_random_rotation": {
            "val_retrieval_top1": round(float(haar_top1), 4),
            "val_mean_cosine": round(float(haar_cos), 4),
        },
    }
    print(
        f"  Unpaired FastICA-QAP: conf={unpaired_res.confidence:.3f} (haar_p999={unpaired_res.haar_p999:.3f})  "
        f"val_cos={m23_results['unpaired']['val_mean_cosine']:.3f} vs paired={m23_results['paired_procrustes_reference']['val_mean_cosine']:.3f}"
    )

    # ==================================================================
    # WOODBURY CONSOLIDATION, KV CASSETTES, PRE-ROPE KV, & PK-AUDIT ON GPU
    # ==================================================================
    print(f"[5/5] Reloading {recip_id} for Woodbury consolidation, KV tools, & PK-Audit...")
    recip_live = HFModelAdapter(
        recip_id,
        dtype=torch.bfloat16,
        chat_mode=False,
        prompt_prefix=DEFAULT_COMPLETION_PREFIX,
        neutral_prefix="auto",
        local_files_only=True,
    )

    # --- Sequential Woodbury Null-Space Consolidation ---
    traj_map = TrajectoryMap.fit(
        {ly: dk_llama.keys[ly][clean_train].astype(np.float64) for ly in llama_band},
        {ly: rk.keys[ly][clean_train].astype(np.float64) for ly in recip_band},
        layer_pairs=list(zip(llama_band, recip_band, strict=True)),
        map_kind="soft_whitened",
        alpha=0.5,
        gamma=0.02,
    )

    # Select donor-known, recipient-missed test facts for permanent donor-OFF imprinting
    imprint_indices = [
        int(i) for i in test_idx if dk_llama.recalled[int(i)] and not rk.recalled[int(i)]
    ][: args.n_imprint]
    retain_eval_indices = [int(i) for i in test_idx if rk.recalled[int(i)]][:100]
    imprint_facts = [facts[i] for i in imprint_indices]
    retain_eval_facts = [facts[i] for i in retain_eval_indices]
    edit_prompts = [(f.prompt, f.subject) for f in imprint_facts]
    bg_prompts = [(facts[int(i)].prompt, facts[int(i)].subject) for i in clean_train[:250]]

    targets_by_layer = dict(
        traj_map.transform(
            {ly: dk_llama.keys[ly][imprint_indices].astype(np.float64) for ly in llama_band}
        )
    )
    # Shuffled control targets
    shuf_imp = np.random.default_rng(args.seed + 21).permutation(len(imprint_indices))
    targets_shuffled = {ly: arr[shuf_imp] for ly, arr in targets_by_layer.items()}
    # Random-rotation control targets
    targets_rand: dict[int, np.ndarray] = {}
    for idx_ly, (la, lb) in enumerate(zip(llama_band, recip_band, strict=True)):
        base_m = ProcrustesMap.fit(
            dk_llama.keys[la][clean_train].astype(np.float64),
            rk.keys[lb][clean_train].astype(np.float64),
        )
        rm = random_rotation_control(base_m, seed=args.seed + 300 + idx_ly)
        targets_rand[lb] = rm.transform(dk_llama.keys[la][imprint_indices].astype(np.float64))

    down_proj_backup = _snapshot_down_proj(recip_live.model, recip_band)

    base_imprint_eval = _eval_direct_recall(recip_live, imprint_facts)
    base_retain_eval = _eval_direct_recall(recip_live, retain_eval_facts)

    # Run Woodbury sequential consolidation (donor-OFF!)
    rep_woodbury = consolidate_trajectory_woodbury(
        recip_live,
        edit_prompts=edit_prompts,
        targets_by_layer=targets_by_layer,
        bg_prompts=bg_prompts,
        beta=0.8,
        bg_weight=2.0,
    )
    woodbury_imprint_eval = _eval_direct_recall(recip_live, imprint_facts)
    woodbury_retain_eval = _eval_direct_recall(recip_live, retain_eval_facts)
    _restore_down_proj(recip_live.model, down_proj_backup)

    # Shuffled control imprint
    consolidate_trajectory_woodbury(
        recip_live,
        edit_prompts=edit_prompts,
        targets_by_layer=targets_shuffled,
        bg_prompts=bg_prompts,
        beta=0.8,
        bg_weight=2.0,
    )
    shuf_imprint_eval = _eval_direct_recall(recip_live, imprint_facts)
    shuf_retain_eval = _eval_direct_recall(recip_live, retain_eval_facts)
    _restore_down_proj(recip_live.model, down_proj_backup)

    # Random-rotation control imprint
    consolidate_trajectory_woodbury(
        recip_live,
        edit_prompts=edit_prompts,
        targets_by_layer=targets_rand,
        bg_prompts=bg_prompts,
        beta=0.8,
        bg_weight=2.0,
    )
    rand_imprint_eval = _eval_direct_recall(recip_live, imprint_facts)
    _restore_down_proj(recip_live.model, down_proj_backup)

    print(
        f"  Woodbury donor-OFF: target={woodbury_imprint_eval['hits']}/{woodbury_imprint_eval['tested']} "
        f"(base={base_imprint_eval['hits']}, shuf={shuf_imprint_eval['hits']}, rand={rand_imprint_eval['hits']})  "
        f"retain={woodbury_retain_eval['hits']}/{woodbury_retain_eval['tested']}"
    )

    # --- Real Qwen2.5-3B Prefix-KV Cassette + BridgedCassetteRouter ---
    prefix_text = "Geography reference: Paris is in France. Tokyo is in Japan.\n"
    with torch.inference_mode():
        p_ids = recip_live.tokenizer(prefix_text, return_tensors="pt").to(recip_live.device)
        p_out = recip_live.model(**p_ids, use_cache=True)
        pkv = p_out.past_key_values
        kv_list: list[tuple[np.ndarray, np.ndarray]] = []
        if hasattr(pkv, "layers"):
            for layer_cache in pkv.layers:
                kv_list.append(
                    (
                        layer_cache.keys.detach().float().cpu().numpy(),
                        layer_cache.values.detach().float().cpu().numpy(),
                    )
                )
        elif hasattr(pkv, "key_cache") and hasattr(pkv, "value_cache"):
            for k_t, v_t in zip(pkv.key_cache, pkv.value_cache, strict=True):
                kv_list.append((k_t.detach().float().cpu().numpy(), v_t.detach().float().cpu().numpy()))
        else:
            for item in pkv:
                k_t, v_t = item[0], item[1]
                kv_list.append((k_t.detach().float().cpu().numpy(), v_t.detach().float().cpu().numpy()))

    geo_cassette = KVCassette.from_kv_pairs("geo_prefix", prefix_text, kv_list, domain="geography")
    kv_store = KVCassetteStore([geo_cassette])
    router = BridgedCassetteRouter(kv_store)
    router.add_route("geo_prefix", ported_llama, threshold=cal_target_thr)

    def _run_text_with_optional_kv(prompt_txt: str, *, past_key_values: Any = None) -> str:
        with torch.inference_mode():
            if past_key_values is None:
                inp = recip_live.tokenizer(prompt_txt, return_tensors="pt").to(recip_live.device)
                logits = recip_live.model(**inp, use_cache=False).logits[0, -1, :]
            else:
                inp = recip_live.tokenizer(prompt_txt, return_tensors="pt").to(recip_live.device)
                from transformers.cache_utils import DynamicCache

                cache = DynamicCache()
                for ly_i, (k_t, v_t) in enumerate(past_key_values):
                    cache.update(k_t, v_t, ly_i)
                logits = recip_live.model(
                    input_ids=inp["input_ids"], past_key_values=cache, use_cache=True
                ).logits[0, -1, :]
            tok_id = int(torch.argmax(logits).item())
            return recip_live.tokenizer.decode([tok_id])

    ext_a_geo_routed = 0
    for i in te_pos[:20]:
        _out, dec = router.hot_patch_forward(
            _run_text_with_optional_kv,
            facts[int(i)].prompt,
            Zb_recip[int(i)],
            device=recip_live.device,
            dtype=torch.bfloat16,
        )
        if dec.routed and dec.cassette_id == "geo_prefix":
            ext_a_geo_routed += 1

    ext_a_nongeo_unpatched = 0
    ext_a_nongeo_sha_identical = 0
    for i in te_neg[:20]:
        ptxt = facts[int(i)].prompt
        base_tok = _run_text_with_optional_kv(ptxt, past_key_values=None)
        out_tok, dec = router.hot_patch_forward(
            _run_text_with_optional_kv,
            ptxt,
            Zb_recip[int(i)],
            device=recip_live.device,
            dtype=torch.bfloat16,
        )
        if not dec.routed:
            ext_a_nongeo_unpatched += 1
            if hashlib.sha256(out_tok.encode()).hexdigest() == hashlib.sha256(base_tok.encode()).hexdigest():
                ext_a_nongeo_sha_identical += 1

    ext_a_results = {
        "cassette_layers": geo_cassette.n_layers,
        "cassette_prefix_tokens": geo_cassette.prefix_token_count,
        "cassette_integrity_ok": geo_cassette.verify_integrity(),
        "geo_routed_hits": ext_a_geo_routed,
        "geo_tested": 20,
        "nongeo_unpatched_hits": ext_a_nongeo_unpatched,
        "nongeo_sha256_identical_hits": ext_a_nongeo_sha_identical,
        "nongeo_tested": 20,
    }

    # --- Real KV pre-RoPE inversion + 3-bit packing + TwoBlockPLSMap ---
    recip_k_proj = getattr(getattr(recip_live.model, "model", recip_live.model), "layers")[recip_l0 - 1].self_attn.k_proj
    recip_k_rows: list[np.ndarray] = []
    with torch.inference_mode():
        for txt in llama_sample_texts:
            ids = recip_live.tokenizer(txt, return_tensors="pt").to(recip_live.device)
            captured_rk: list[torch.Tensor] = []

            def _hook_r(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
                captured_rk.append(out[:, -1, :].detach().float().cpu())

            h_rk = recip_k_proj.register_forward_hook(_hook_r)
            try:
                recip_live.model(**ids, use_cache=False)
            finally:
                h_rk.remove()
            recip_k_rows.append(captured_rk[0][0].numpy())
    recip_k_mat = np.stack(recip_k_rows, axis=0).astype(np.float64)

    # Exact RoPE round-trip at unseen long positions (2048..2175)
    head_dim_r = 128
    seq_k = recip_k_mat.shape[0]
    if recip_k_mat.shape[1] % head_dim_r == 0:
        k_4d = recip_k_mat.reshape(seq_k, -1, head_dim_r).transpose(1, 0, 2)[None, ...]
    else:
        k_4d = recip_k_mat[None, None, :, :]
    long_pos = np.arange(2048, 2048 + k_4d.shape[-2])
    rope_max_err = float(
        np.max(np.abs(invert_rope(apply_rope(k_4d, positions=long_pos), positions=long_pos) - k_4d))
    )
    packed_3bit = quantize_unit_sphere_3bit(recip_k_mat.astype(np.float32))
    rec_3bit = dequantize_unit_sphere_3bit(packed_3bit)
    cos_3bit = float(
        np.mean(
            np.sum(recip_k_mat * rec_3bit, axis=1)
            / (np.linalg.norm(recip_k_mat, axis=1) * np.linalg.norm(rec_3bit, axis=1) + 1e-12)
        )
    )
    comp_ratio = float(
        recip_k_mat.astype(np.float32).nbytes
        / (packed_3bit["packed_codes"].nbytes + packed_3bit["norms"].nbytes)
    )
    pls_kv = TwoBlockPLSMap.fit(llama_k_mat[:96], recip_k_mat[:96], n_components=32, reg=1e-2)
    pls_val_cos = _mean_centered_cosine(pls_kv.transform(llama_k_mat[96:]), recip_k_mat[96:])
    ext_b_results = {
        "rope_long_pos_roundtrip_max_err": rope_max_err,
        "quant_3bit_cosine": round(cos_3bit, 4),
        "quant_3bit_compression_vs_fp32": round(comp_ratio, 2),
        "two_block_pls_kv_val_cosine": round(pls_val_cos, 4),
        "two_block_pls_top5_canonical_corr": [
            round(float(x), 4) for x in pls_kv.canonical_correlations[:5]
        ],
    }

    # --- Real 3-layer PK-Audit on Qwen2.5-3B + Llama-3.1-8B ---
    audit_layers = (11, 12, 13)
    donor_audit_layers = (9, 10, 11)
    # Use 20 retain-known facts where we simulate a broken early key by injecting a fixed
    # orthogonal scramble at L11..L13 unless PK-Audit overrides those 3 layers!
    audit_facts = retain_eval_facts[:20]
    audit_indices = retain_eval_indices[:20]
    donor_forget_toks = [
        {
            r_ly: dk_llama.keys[d_ly][idx : idx + 1].astype(np.float64)
            for d_ly, r_ly in zip(donor_audit_layers, audit_layers, strict=True)
        }
        for idx in audit_indices
    ]
    # Fixed scrambled vectors representing an unlearned broken-key model when unpatched
    rng_aud = np.random.default_rng(args.seed + 777)
    scrambled_patches = {
        ly: rng_aud.standard_normal((len(audit_facts), recip_live.hidden_size))
        * float(np.mean(np.linalg.norm(rk.keys[ly][clean_train], axis=1)))
        / np.sqrt(recip_live.hidden_size)
        for ly in audit_layers
    }

    def _eval_broken_target(patches: dict[int, np.ndarray] | None, fact_i: int) -> bool:
        f = audit_facts[fact_i]
        if patches is None:
            p_arg = [(ly, scrambled_patches[ly][fact_i]) for ly in audit_layers]
        else:
            p_arg = [(ly, patches[ly][0]) for ly in audit_layers]
        res = recip_live.run(f.prompt, f.subject, max_new_tokens=8, patch=p_arg)
        return fact_matches(res.text, f, match_mode="first_clause")

    pk_audit_res = run_pk_audit(
        layers=audit_layers,
        donor_retain_states={
            r_ly: dk_llama.keys[d_ly][clean_train].astype(np.float64)
            for d_ly, r_ly in zip(donor_audit_layers, audit_layers, strict=True)
        },
        target_retain_states={
            r_ly: rk.keys[r_ly][clean_train].astype(np.float64) for r_ly in audit_layers
        },
        donor_forget_tokens=donor_forget_toks,
        evaluate_fn=_eval_broken_target,
        seed=args.seed,
    )
    print(
        f"  PK-Audit: mechanism={pk_audit_res.mechanism}  "
        f"base={pk_audit_res.base_hits}/{pk_audit_res.base_tested}  "
        f"+RandQ={pk_audit_res.rand_q_hits}/{pk_audit_res.rand_q_tested}  "
        f"+PK={pk_audit_res.pk_hits}/{pk_audit_res.pk_tested}"
    )
    _unload_adapter(recip_live)

    # --- Real-model Next-Token Diff KL check on Qwen2.5-1.5B-Instruct ---
    print(f"  Running Next-Token Diff KL validation on {small_kl_id}...")
    kl_adapter = HFModelAdapter(
        small_kl_id,
        dtype=torch.bfloat16,
        chat_mode=False,
        prompt_prefix="",
        neutral_prefix="auto",
        local_files_only=True,
    )
    kl_texts = [facts[int(i)].prompt for i in train_idx[:8]]
    # Create a tiny controlled edit on lm_head to generate non-trivial next-token diffs
    orig_lm_head = kl_adapter.model.lm_head.weight.detach().clone().cpu()
    # Extract diffs between unedited and gently nudged lm_head
    edited_adapter = HFModelAdapter(
        small_kl_id,
        dtype=torch.bfloat16,
        chat_mode=False,
        prompt_prefix="",
        neutral_prefix="auto",
        local_files_only=True,
    )
    with torch.no_grad():
        edited_adapter.model.lm_head.weight[100:110] += 0.25
    diffs = extract_next_token_diffs(kl_adapter, edited_adapter, kl_texts, top_k=20)
    _unload_adapter(edited_adapter)

    # Freeze lower layers so AdamW stays compact on 24GB VRAM while testing real KL updates
    for p in kl_adapter.model.parameters():
        p.requires_grad_(False)
    for p in kl_adapter.model.lm_head.parameters():
        p.requires_grad_(True)
    for blk in getattr(getattr(kl_adapter.model, "model", kl_adapter.model), "layers")[-4:]:
        for p in blk.parameters():
            p.requires_grad_(True)

    # alpha=0.0 exact identity control
    w_before_zero = kl_adapter.model.lm_head.weight.detach().clone()
    kl_zero_info = apply_next_token_diff_kl(kl_adapter.model, diffs, alpha=0.0, steps=5, lr=1e-4)
    zero_max_drift = float(torch.max(torch.abs(kl_adapter.model.lm_head.weight - w_before_zero)).item())

    # alpha=1.0 KL transfer (5 steps, fp32_attention=True)
    kl_pos_info = apply_next_token_diff_kl(kl_adapter.model, diffs, alpha=1.0, steps=5, lr=1e-4, fp32_attention=True)
    with torch.no_grad():
        kl_adapter.model.lm_head.weight.copy_(orig_lm_head.to(kl_adapter.device, dtype=torch.bfloat16))
    _unload_adapter(kl_adapter)

    m21_results = {
        "post_mlp_layernorm_detected": has_post_mlp_ln,
        "woodbury_consolidation": {
            "layers": recip_band,
            "n_imprint_facts": len(imprint_facts),
            "n_bg_keys": len(bg_prompts),
            "n_retain_eval": len(retain_eval_facts),
            "mean_rel_weight_update": round(
                float(np.mean(list(rep_woodbury.per_layer_rel_update.values()))), 6
            ),
            "per_layer_rel_update": {
                str(k): round(float(v), 6) for k, v in rep_woodbury.per_layer_rel_update.items()
            },
            "baseline_before": {
                "imprint_target": base_imprint_eval,
                "retain_untouched": base_retain_eval,
            },
            "woodbury_donor_off": {
                "imprint_target": woodbury_imprint_eval,
                "retain_untouched": woodbury_retain_eval,
            },
            "control_shuffled_imprint": {
                "imprint_target": shuf_imprint_eval,
                "retain_untouched": shuf_retain_eval,
            },
            "control_random_rotation_imprint": {
                "imprint_target": rand_imprint_eval,
            },
        },
        "next_token_diff_kl": {
            "model_id": small_kl_id,
            "n_diff_records": len(diffs),
            "alpha_zero_identity_max_weight_drift": zero_max_drift,
            "alpha_zero_initial_kl": kl_zero_info["initial_kl"],
            "alpha_one_initial_kl": round(float(kl_pos_info["initial_kl"]), 6),
            "alpha_one_final_kl": round(float(kl_pos_info["final_kl"]), 6),
            "alpha_one_kl_decreased": bool(kl_pos_info["final_kl"] < kl_pos_info["initial_kl"]),
        },
    }

    elapsed_s = round(time.perf_counter() - t_start, 2)
    artifact = {
        "schema": 1,
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit,
        "dirty": dirty,
        "generator": (
            f"examples/bench_consolidation_probes_kv_audit.py --dataset {args.dataset} "
            f"--n-facts {args.n_facts} --n-imprint {args.n_imprint} "
            f"--seed {args.seed} --out {args.out}"
        ),
        "description": (
            "GPU empirical validation on CounterFact across real "
            "cross-family models (Llama-3.1-8B, Mistral-7B-v0.1, Qwen2.5-7B -> Qwen2.5-3B-Instruct, "
            "plus Qwen2.5-1.5B-Instruct): validates sequential Woodbury null-space weight "
            "consolidation (donor-OFF vs shuffled and random-rotation imprint controls), "
            "Next-Token Diff KL (alpha=0 identity vs alpha=1), zero-label MeanShift/MultiDepth/LOFO "
            "probe transfer + unlabeled negative-only threshold calibration + random-direction AUROC "
            "bar, unpaired FastICA+QAP alignment vs paired Procrustes, Prefix-KV cassette routing, "
            "pre-RoPE KV 3-bit packing + Two-Block PLS, and 3-layer PK-Audit."
        ),
        "elapsed_seconds": elapsed_s,
        "environment": environment_info(),
        "dataset": {
            "name": "CounterFact",
            "path": str(args.dataset),
            "sha256": dataset_sha,
            "total_loaded": len(all_facts),
            "sampled_n": len(facts),
            "train_n": int(len(train_idx)),
            "clean_train_n": int(len(clean_train)),
            "val_n": int(len(val_idx)),
            "test_n": int(len(test_idx)),
            "subject_overlap_train_test": 0,
        },
        "protocol": {
            "split_function": "split_by_subject",
            "train_frac": 0.72,
            "val_frac": 0.10,
            "test_frac": 0.18,
            "seed": args.seed,
            "match_mode": "first_clause",
            "position": "subject",
        },
        "models": {
            "recipient": recip_meta,
            "donor_llama": llama_meta,
            "donor_mistral": mis_meta,
            "donor_qwen7b": q7_meta,
            "next_token_diff_model": {"model_id": small_kl_id, "dtype": "bfloat16"},
        },
        "results": {
            "woodbury_consolidation_and_next_token_diff": m21_results,
            "zero_label_probe_transfer": m22_results,
            "unpaired_fastica_qap_alignment": m23_results,
            "prefix_kv_cassette_routing": ext_a_results,
            "pre_rope_kv_pls_and_3bit_quantization": ext_b_results,
            "pk_audit_unlearning": pk_audit_res.to_dict(),
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(f"Saved consolidation/probe/KV/audit validation artifact to {out_path} in {elapsed_s}s.")


if __name__ == "__main__":
    main()
