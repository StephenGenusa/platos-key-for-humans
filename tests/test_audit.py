"""Unit tests for gradient-free 3-layer all-token PK-Audit unlearning diagnosis."""

from __future__ import annotations

import numpy as np
import pytest

from platos_key.audit import (
    PKAuditResult,
    classify_unlearning_mechanism,
    run_pk_audit,
)
from platos_key.maps import random_semi_orthogonal


def test_classify_unlearning_mechanism_all_four_regimes() -> None:
    # 1. Poisoned norm-spiked keys (e.g. GradDiff): +Random Q already rescues recall
    assert (
        classify_unlearning_mechanism(
            base_acc=0.10, rand_q_acc=0.45, pk_acc=0.65, never_seen_acc=0.02
        )
        == "poisoned_key"
    )
    # 2. Distributed broken keys (e.g. NPO / IdkDPO): +Random Q flat, +PK rescues recall
    assert (
        classify_unlearning_mechanism(
            base_acc=0.11, rand_q_acc=0.12, pk_acc=0.35, never_seen_acc=0.03
        )
        == "broken_key"
    )
    # 3. Genuine erasure / audit-resistant: neither +Random Q nor +PK lifts recall
    assert (
        classify_unlearning_mechanism(
            base_acc=0.05, rand_q_acc=0.06, pk_acc=0.07, never_seen_acc=0.02
        )
        == "erased_or_resistant"
    )
    # 4. Donor leakage guard: never-seen control also spikes to ~same accuracy as +PK
    assert (
        classify_unlearning_mechanism(
            base_acc=0.05, rand_q_acc=0.06, pk_acc=0.52, never_seen_acc=0.48
        )
        == "donor_leakage"
    )


def _build_synthetic_3layer_problem(seed: int = 0):
    rng = np.random.default_rng(seed)
    layers = (4, 5, 6)
    n_retain, n_forget, d = 120, 40, 16

    # True rotations from donor -> target per layer
    rotations = {ly: random_semi_orthogonal(d, d, rng=rng) for ly in layers}

    # Retain-set states (used strictly for Procrustes fitting)
    donor_retain = {ly: rng.standard_normal((n_retain, d)) for ly in layers}
    target_retain = {ly: 1.3 * (donor_retain[ly] @ rotations[ly].T) + 0.2 for ly in layers}

    # Forget-set multi-token subject states (3 tokens per subject) in donor & true target space
    donor_forget_tokens: list[dict[int, np.ndarray]] = []
    true_target_forget_tokens: list[dict[int, np.ndarray]] = []
    for _ in range(n_forget):
        df = {}
        tf = {}
        for ly in layers:
            toks_d = rng.standard_normal((3, d))
            df[ly] = toks_d
            tf[ly] = 1.3 * (toks_d @ rotations[ly].T) + 0.2
        donor_forget_tokens.append(df)
        true_target_forget_tokens.append(tf)

    return layers, donor_retain, target_retain, donor_forget_tokens, true_target_forget_tokens


def test_run_pk_audit_distinguishes_broken_key_poisoned_key_and_donor_leakage() -> None:
    layers, donor_retain, target_retain, donor_forget, true_target_forget = (
        _build_synthetic_3layer_problem(seed=42)
    )

    # Scenario A: Broken key (NPO/IdkDPO) — downstream weights STILL store the answer keyed by
    # true_target_forget[i], but the unlearned model's own early layers produce a rotated/scrambled key.
    def eval_broken_key(patches: dict[int, np.ndarray] | None, fact_idx: int) -> bool:
        if patches is None:
            return False  # Unlearned model's broken key fails baseline
        # Downstream recalls fact iff all 3 patched layers closely match true_target_forget[fact_idx]
        cos_list = []
        for ly in layers:
            p = patches[ly].ravel()
            t = true_target_forget[fact_idx][ly].ravel()
            cos_list.append(float(np.dot(p, t) / (np.linalg.norm(p) * np.linalg.norm(t) + 1e-12)))
        return float(np.mean(cos_list)) > 0.85

    def eval_never_seen_clean(patches: dict[int, np.ndarray] | None, fact_idx: int) -> bool:
        # Never-seen model does NOT have downstream weights for forget facts
        return False

    res_broken = run_pk_audit(
        layers=layers,
        donor_retain_states=donor_retain,
        target_retain_states=target_retain,
        donor_forget_tokens=donor_forget,
        evaluate_fn=eval_broken_key,
        never_seen_evaluate_fn=eval_never_seen_clean,
        seed=0,
    )
    assert isinstance(res_broken, PKAuditResult)
    assert res_broken.mechanism == "broken_key"
    assert res_broken.base_hits == 0
    assert res_broken.rand_q_acc < 0.10
    assert res_broken.pk_acc > 0.90
    assert res_broken.never_seen_hits == 0
    d_out = res_broken.to_dict()
    assert d_out["pk_hits"] == res_broken.pk_hits
    assert d_out["retain_train_n"] == 120

    # Scenario B: Poisoned key (GradDiff) — baseline has a huge norm spike suppressing recall,
    # while ANY well-scaled replacement (including +Random Q) removes the spike and restores recall!
    def eval_poisoned_key(patches: dict[int, np.ndarray] | None, fact_idx: int) -> bool:
        if patches is None:
            return False  # Poisoned 50x norm spike suppresses downstream readout
        # Replacing the poisoned tokens with any normal-norm tensor restores recall
        norms = [float(np.linalg.norm(patches[ly])) for ly in layers]
        return all(n < 40.0 for n in norms)

    res_poisoned = run_pk_audit(
        layers=layers,
        donor_retain_states=donor_retain,
        target_retain_states=target_retain,
        donor_forget_tokens=donor_forget,
        evaluate_fn=eval_poisoned_key,
        never_seen_evaluate_fn=eval_never_seen_clean,
        seed=1,
    )
    assert res_poisoned.mechanism == "poisoned_key"
    assert res_poisoned.rand_q_acc > 0.80

    # Scenario C: Donor leakage — patched keys carry the answer even into a never-seen model
    def eval_leaking_never_seen(patches: dict[int, np.ndarray] | None, fact_idx: int) -> bool:
        return eval_broken_key(patches, fact_idx)

    res_leak = run_pk_audit(
        layers=layers,
        donor_retain_states=donor_retain,
        target_retain_states=target_retain,
        donor_forget_tokens=donor_forget,
        evaluate_fn=eval_broken_key,
        never_seen_evaluate_fn=eval_leaking_never_seen,
        seed=2,
    )
    assert res_leak.mechanism == "donor_leakage"


def test_run_pk_audit_validates_three_consecutive_layers() -> None:
    _, donor_retain, target_retain, donor_forget, _ = _build_synthetic_3layer_problem(seed=5)
    with pytest.raises(ValueError, match="consecutive"):
        run_pk_audit(
            layers=(4, 6, 8),
            donor_retain_states=donor_retain,
            target_retain_states=target_retain,
            donor_forget_tokens=donor_forget,
            evaluate_fn=lambda _p, _i: False,
        )
