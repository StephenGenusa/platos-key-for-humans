"""Unit tests for zero-label MeanShift/MultiDepth probe transfer, LOFO averaging, negative-only calibration, and Topic Orthogonalization."""

from __future__ import annotations

import numpy as np

from platos_key.maps import ProcrustesMap, fit_ridge_map, random_semi_orthogonal
from platos_key.probes import (
    MeanShiftProbe,
    MultiDepthProbe,
    binary_auroc,
    calibrate_negative_threshold,
    lofo_average_probes,
    orthogonalize_topic,
    random_direction_auroc_bar,
)


def test_mean_shift_probe_fit_offline_fold_and_save_load(tmp_path) -> None:
    rng = np.random.default_rng(12)
    n, d_a, d_b = 200, 24, 32
    direction_a = rng.standard_normal(d_a)
    direction_a /= np.linalg.norm(direction_a)

    # Shared alignment anchors
    Z_a = rng.standard_normal((n, d_a)) + 1.0
    R = random_semi_orthogonal(d_b, d_a, rng=rng)  # B = 1.5 * A @ R.T + shift
    shift = rng.standard_normal(d_b) * 2.0
    Z_b = 1.5 * (Z_a @ R.T) + shift

    # Positive & negative examples in A and corresponding B
    H_a_pos = rng.standard_normal((120, d_a)) + 1.5 * direction_a + 1.0
    H_a_neg = rng.standard_normal((120, d_a)) - 1.5 * direction_a + 1.0
    H_b_pos = 1.5 * (H_a_pos @ R.T) + shift
    H_b_neg = 1.5 * (H_a_neg @ R.T) + shift

    probe_a = MeanShiftProbe.fit(H_a_pos, H_a_neg, gamma=1.0)
    assert binary_auroc(probe_a.score(H_a_pos), probe_a.score(H_a_neg)) > 0.97

    # Fit translator B -> A so porting folds offline into one target-space dot product
    map_b_to_a = ProcrustesMap.fit(Z_b, Z_a)
    ported_b = probe_a.port(map_b_to_a)

    H_b_test = np.vstack([H_b_pos[:20], H_b_neg[:20]])
    # Exact mathematical equivalence: score(H_b) via folded vector == probe_a.score(map_b_to_a.transform(H_b))
    folded_scores = ported_b.score(H_b_test)
    explicit_scores = probe_a.score(map_b_to_a.transform(H_b_test))
    assert np.allclose(folded_scores, explicit_scores, atol=1e-10)
    assert binary_auroc(ported_b.score(H_b_pos), ported_b.score(H_b_neg)) > 0.97

    p = ported_b.save(tmp_path / "probe.npz")
    loaded = MeanShiftProbe.load(p)
    assert np.allclose(loaded.score(H_b_test), folded_scores, atol=1e-10)


def test_multi_depth_probe_offline_folding_exact_equivalence() -> None:
    rng = np.random.default_rng(23)
    n, d_a, d_b = 180, 16, 12
    # Target reads 3 depths concatenated (3 * 12 = 36 dims) -> maps to source depth (16 dims)
    Z_a = rng.standard_normal((n, d_a))
    Z_b_layers = {
        4: rng.standard_normal((n, d_b)),
        8: rng.standard_normal((n, d_b)),
        12: rng.standard_normal((n, d_b)),
    }
    Z_b_cat = np.concatenate([Z_b_layers[4], Z_b_layers[8], Z_b_layers[12]], axis=1)
    # Construct source signal correlated with layer 8
    W_true = rng.standard_normal((d_a, 3 * d_b)) * 0.3
    Z_a = Z_b_cat @ W_true.T + 0.1 * rng.standard_normal((n, d_a))

    probe_a = MeanShiftProbe.fit(Z_a[:90] + 1.0, Z_a[90:] - 1.0, gamma=1.0)
    mp_cat = fit_ridge_map(Z_b_cat, Z_a, alpha=5.0, rescale=False)

    md_probe = MultiDepthProbe.from_ported_map(probe_a, mp_cat, layers=[4, 8, 12])
    folded = md_probe.score_layers(Z_b_layers)
    explicit = probe_a.score(mp_cat.transform(Z_b_cat))
    assert np.allclose(folded, explicit, atol=1e-10)


def test_lofo_average_probes_reduces_error_over_single_noisy_source() -> None:
    rng = np.random.default_rng(33)
    d = 64
    true_dir = rng.standard_normal(d)
    true_dir /= np.linalg.norm(true_dir)

    # 4 noisy source-family ported probes
    ported = [true_dir + 0.7 * rng.standard_normal(d) for _ in range(4)]
    avg = lofo_average_probes(ported)
    assert np.isclose(np.linalg.norm(avg), 1.0, atol=1e-10)
    mean_single_cos = float(np.mean([np.dot(p / np.linalg.norm(p), true_dir) for p in ported]))
    avg_cos = float(np.dot(avg, true_dir))
    assert avg_cos > mean_single_cos + 0.05


def test_calibrate_negative_threshold_hits_target_fpr() -> None:
    rng = np.random.default_rng(44)
    cal_neg = rng.standard_normal(500) * 2.0 + 1.5
    test_neg = rng.standard_normal(5000) * 2.0 + 1.5
    thr = calibrate_negative_threshold(cal_neg, target_fpr=0.05)
    emp_fpr = float(np.mean(test_neg > thr))
    assert 0.025 <= emp_fpr <= 0.085


def test_orthogonalize_topic_exact_orthogonality_and_norm_preservation() -> None:
    rng = np.random.default_rng(55)
    v = rng.standard_normal(48) * 3.0
    topic = rng.standard_normal(48) * 2.0
    # Inject a strong topic component into v
    v = v + 2.0 * topic

    purified = orthogonalize_topic(v, topic, preserve_norm=True)
    assert abs(float(np.dot(purified, topic))) < 1e-11
    assert np.isclose(np.linalg.norm(purified), np.linalg.norm(v), rtol=1e-10)


def test_random_direction_auroc_bar_detects_trivially_separable_clusters() -> None:
    rng = np.random.default_rng(66)
    # Hard overlapping clusters -> random-direction 95th pct bar near chance (~0.55-0.65)
    H_pos_hard = rng.standard_normal((150, 32)) + 0.05
    H_neg_hard = rng.standard_normal((150, 32)) - 0.05
    bar_hard = random_direction_auroc_bar(H_pos_hard, H_neg_hard, n_draws=300, percentile=95.0, seed=0)
    assert bar_hard < 0.72

    # Trivially separated clusters (like AdvBench vs everyday) -> bar > 0.85!
    shift = np.ones(32) * 1.5
    H_pos_easy = rng.standard_normal((150, 32)) + shift
    H_neg_easy = rng.standard_normal((150, 32)) - shift
    bar_easy = random_direction_auroc_bar(H_pos_easy, H_neg_easy, n_draws=300, percentile=95.0, seed=0)
    assert bar_easy > 0.85
