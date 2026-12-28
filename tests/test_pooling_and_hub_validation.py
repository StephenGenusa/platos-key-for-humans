"""Unit tests for post-norm-matched multi-donor pooling and disjoint-entity hub validation."""

from __future__ import annotations

import numpy as np

from platos_key.maps import (
    pool_mapped_states,
    random_semi_orthogonal,
    validate_hub_disjoint,
)
from platos_key.subject_bank import SubjectDeltaBank


def test_pool_mapped_states_beats_best_single_donor_and_preserves_mean_norm() -> None:
    rng = np.random.default_rng(7)
    n, d = 150, 32
    true_states = rng.standard_normal((n, d)) * 2.0
    # 3 donors with independent uncorrelated noise of equal magnitude
    donors = [true_states + 0.9 * rng.standard_normal((n, d)) for _ in range(3)]

    pooled_raw = pool_mapped_states(donors, rescale_to_mean_norm=False)
    pooled_rescaled = pool_mapped_states(donors, rescale_to_mean_norm=True)

    # Averaging shrinks norms; rescaled matches exact per-row mean norm of donors
    donor_mean_norms = np.mean([np.linalg.norm(m, axis=1) for m in donors], axis=0)
    assert np.allclose(np.linalg.norm(pooled_rescaled, axis=1), donor_mean_norms, rtol=1e-10)
    assert np.mean(np.linalg.norm(pooled_raw, axis=1)) < np.mean(donor_mean_norms)

    # Pooled MSE strictly beats the best single donor
    best_single_err = min(float(np.linalg.norm(m - true_states)) for m in donors)
    pooled_err = float(np.linalg.norm(pooled_raw - true_states))
    assert pooled_err < 0.75 * best_single_err

    # Also supports 1D single-vector inputs
    single_out = pool_mapped_states([m[0] for m in donors], rescale_to_mean_norm=True)
    assert single_out.shape == (d,)
    assert np.allclose(single_out, pooled_rescaled[0], atol=1e-10)


def test_validate_hub_disjoint_exposes_shared_fact_identity_null_artifact() -> None:
    rng = np.random.default_rng(31)
    n, r = 240, 12
    L = rng.standard_normal((n, r))
    model_keys = {}
    for name, d in (("m_a", 20), ("m_b", 24), ("m_c", 18), ("m_d", 22)):
        Q = random_semi_orthogonal(d, r, rng=rng)
        model_keys[name] = L @ Q.T + 0.08 * rng.standard_normal((n, d)) + rng.standard_normal(d)

    # Group IDs so disjoint halves never share entities
    group_ids = [f"ent_{i // 2}" for i in range(n)]
    report = validate_hub_disjoint(model_keys, group_ids=group_ids, dim=r, seed=0)

    # Shared-fact identity null looks artificially high (the Sciscape #62 artifact!)
    assert report["shared_fact_identity_null_cos"] > 0.75
    # On disjoint halves, identity null and Gaussian null collapse to chance (~0)
    assert abs(report["disjoint_identity_null_cos"]) < 0.20
    assert abs(report["disjoint_gaussian_null_cos"]) < 0.20
    # Real GPA hub retains strong cross-model cosine and 2-hop chain retention on disjoint splits
    assert report["disjoint_hub_mean_cos"] > 0.85
    assert report["disjoint_chain_mean_cos"] > 0.80
    assert report["n_half_a"] > 0 and report["n_half_b"] > 0 and report["n_eval"] > 0


def test_subject_delta_bank_merge_post_norm_matched() -> None:
    rng = np.random.default_rng(55)
    subjects = [f"Entity_{i}" for i in range(20)]
    d = 32
    base = rng.standard_normal((20, d)).astype(np.float32) * 3.0
    # Three donors with orthogonal noise so naive mean shrinks norm noticeably
    b1 = SubjectDeltaBank.from_deltas(
        subjects, base + 2.5 * rng.standard_normal((20, d)).astype(np.float32),
        donor_model="d1", recipient_model="r", recipient_layer=4, storage="fp32"
    )
    b2 = SubjectDeltaBank.from_deltas(
        subjects, base + 2.5 * rng.standard_normal((20, d)).astype(np.float32),
        donor_model="d2", recipient_model="r", recipient_layer=4, storage="fp32"
    )
    b3 = SubjectDeltaBank.from_deltas(
        subjects, base + 2.5 * rng.standard_normal((20, d)).astype(np.float32),
        donor_model="d3", recipient_model="r", recipient_layer=4, storage="fp32"
    )

    m_mean = SubjectDeltaBank.merge([b1, b2, b3], mode="mean", storage="fp32")
    m_post = SubjectDeltaBank.merge([b1, b2, b3], mode="post_norm_matched", storage="fp32")

    d_mean = m_mean.all_deltas()
    d_post = m_post.all_deltas()
    expected_norms = np.mean(
        [np.linalg.norm(b.all_deltas(), axis=1) for b in (b1, b2, b3)], axis=0
    )
    assert np.allclose(np.linalg.norm(d_post, axis=1), expected_norms, rtol=1e-5)
    assert np.mean(np.linalg.norm(d_post, axis=1)) > np.mean(np.linalg.norm(d_mean, axis=1))
