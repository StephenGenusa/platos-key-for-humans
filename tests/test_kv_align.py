"""Unit tests for pre-RoPE KV alignment, Two-Block PLS hub, 3-bit unit-sphere packing, and Words-Before-KV."""

from __future__ import annotations

import numpy as np

from platos_key.kv_align import (
    TwoBlockPLSMap,
    apply_rope,
    dequantize_unit_sphere_3bit,
    format_words_before_kv_prompt,
    invert_rope,
    quantize_unit_sphere_3bit,
    scale_translated_kv,
    select_high_surprisal_words,
)
from platos_key.maps import ProcrustesMap, random_semi_orthogonal


def test_rope_apply_and_invert_exact_roundtrip_both_layouts() -> None:
    rng = np.random.default_rng(10)
    k = rng.standard_normal((2, 4, 32, 16))
    positions = np.arange(100, 132)

    for interleaved in (False, True):
        k_rot = apply_rope(k, positions=positions, rope_theta=10000.0, interleaved=interleaved)
        # RoPE preserves per-token L2 norms exactly
        assert np.allclose(np.linalg.norm(k_rot, axis=-1), np.linalg.norm(k, axis=-1), atol=1e-10)
        # Exact inverse recovers original pre-RoPE keys
        k_inv = invert_rope(k_rot, positions=positions, rope_theta=10000.0, interleaved=interleaved)
        assert np.allclose(k_inv, k, atol=1e-10)


def test_pre_rope_rotation_generalizes_to_unseen_long_positions_where_post_rope_fails() -> None:
    rng = np.random.default_rng(20)
    head_dim = 16
    n_train, n_test = 64, 32
    pos_train = np.arange(0, n_train)
    pos_test = np.arange(2048, 2048 + n_test)

    # Underlying pre-RoPE semantic keys in model A and rotated model B
    K_a_pre_train = rng.standard_normal((1, 1, n_train, head_dim))
    K_a_pre_test = rng.standard_normal((1, 1, n_test, head_dim))
    R_true = random_semi_orthogonal(head_dim, head_dim, rng=rng)
    K_b_pre_train = K_a_pre_train @ R_true.T
    K_b_pre_test = K_a_pre_test @ R_true.T

    # Post-RoPE keys observed in KV cache
    K_a_post_train = apply_rope(K_a_pre_train, positions=pos_train)
    K_b_post_train = apply_rope(K_b_pre_train, positions=pos_train)
    K_a_post_test = apply_rope(K_a_pre_test, positions=pos_test)
    K_b_post_test = apply_rope(K_b_pre_test, positions=pos_test)

    # 1. Pre-RoPE workflow: invert_rope -> fit map -> transform -> apply_rope
    pre_map = ProcrustesMap.fit(
        invert_rope(K_a_post_train, positions=pos_train).reshape(-1, head_dim),
        invert_rope(K_b_post_train, positions=pos_train).reshape(-1, head_dim),
    )
    K_b_hat_pre = apply_rope(
        pre_map.transform(
            invert_rope(K_a_post_test, positions=pos_test).reshape(-1, head_dim)
        ).reshape(K_b_post_test.shape),
        positions=pos_test,
    )
    err_pre = float(np.linalg.norm(K_b_hat_pre - K_b_post_test))

    # 2. Naive post-RoPE workflow: fit directly on post-RoPE keys
    post_map = ProcrustesMap.fit(
        K_a_post_train.reshape(-1, head_dim),
        K_b_post_train.reshape(-1, head_dim),
    )
    K_b_hat_post = post_map.transform(K_a_post_test.reshape(-1, head_dim)).reshape(
        K_b_post_test.shape
    )
    err_post = float(np.linalg.norm(K_b_hat_post - K_b_post_test))

    assert err_pre < 1e-8
    assert err_post > 10.0 * err_pre + 1.0


def test_two_block_pls_hub_discards_private_family_variance_and_roundtrips(tmp_path) -> None:
    rng = np.random.default_rng(30)
    n, d_shared, d_a, d_b = 600, 6, 20, 24

    # Shared semantic latent + huge family-private noise (10x std -> 100x variance)
    S_shared = rng.standard_normal((n, d_shared))
    U_a = random_semi_orthogonal(d_a, d_shared, rng=rng)
    U_b = random_semi_orthogonal(d_b, d_shared, rng=rng)
    # Construct orthogonal private subspaces
    P_a = np.linalg.qr(rng.standard_normal((d_a, d_a)))[0]
    P_a = P_a - U_a @ (U_a.T @ P_a)
    P_b = np.linalg.qr(rng.standard_normal((d_b, d_b)))[0]
    P_b = P_b - U_b @ (U_b.T @ P_b)

    Z_a = S_shared @ U_a.T + 8.0 * (rng.standard_normal((n, d_a)) @ P_a.T) + 0.5
    Z_b_signal = S_shared @ U_b.T - 0.3
    Z_b = Z_b_signal + 8.0 * (rng.standard_normal((n, d_b)) @ P_b.T)

    pls = TwoBlockPLSMap.fit(Z_a[:450], Z_b[:450], n_components=d_shared, reg=1e-3)
    assert pls.d_in == d_a
    assert pls.d_out == d_b
    assert pls.canonical_correlations.shape == (d_shared,)
    assert float(np.min(pls.canonical_correlations)) > 0.85

    # Out-of-sample reconstruction of the shared signal component
    Z_b_hat = pls.transform(Z_a[450:])
    # Hub roundtrip identity: from_hub(to_hub(Z_a)) == transform(Z_a)
    assert np.allclose(pls.from_hub(pls.to_hub(Z_a[450:])), Z_b_hat, atol=1e-10)

    # Cosine similarity to the TRUE shared signal (excluding B's unpredictable private noise)
    sig_c = Z_b_signal[450:] - Z_b_signal[450:].mean(axis=0, keepdims=True)
    hat_c = Z_b_hat - Z_b_hat.mean(axis=0, keepdims=True)
    cos = np.sum(sig_c * hat_c, axis=1) / (
        np.linalg.norm(sig_c, axis=1) * np.linalg.norm(hat_c, axis=1) + 1e-12
    )
    assert float(np.mean(cos)) > 0.90

    # Save / load round-trip
    p = pls.save(tmp_path / "pls.npz")
    loaded = TwoBlockPLSMap.load(p)
    assert np.allclose(loaded.transform(Z_a[450:]), Z_b_hat, atol=1e-10)


def test_unit_sphere_3bit_quantization_fidelity_and_compression() -> None:
    rng = np.random.default_rng(40)
    X = rng.standard_normal((128, 64)).astype(np.float32) * 3.5

    packed = quantize_unit_sphere_3bit(X)
    X_rec = dequantize_unit_sphere_3bit(packed)

    assert X_rec.shape == X.shape
    # Unit-sphere norm preservation (within float16 norm precision)
    assert np.allclose(np.linalg.norm(X_rec, axis=1), np.linalg.norm(X, axis=1), rtol=1e-2)
    # 3-bit cosine fidelity > 0.95
    cos = np.sum(X * X_rec, axis=1) / (
        np.linalg.norm(X, axis=1) * np.linalg.norm(X_rec, axis=1) + 1e-12
    )
    assert float(np.mean(cos)) > 0.95
    # Verify actual byte compression vs float32 (> 7x)
    raw_bytes = X.nbytes
    packed_bytes = packed["packed_codes"].nbytes + packed["norms"].nbytes
    assert raw_bytes / packed_bytes > 7.0


def test_words_before_kv_selection_ordering_and_v_scaling() -> None:
    words = ["the", "quicksort", "pivot", "in", "binary", "heap", "tree", "is"]
    surprisals = [0.2, 8.5, 6.1, 0.1, 4.9, 7.2, 3.8, 0.3]

    top = select_high_surprisal_words(words, surprisals, top_k=3, preserve_order=True)
    assert top == ["quicksort", "pivot", "heap"]

    prompt = format_words_before_kv_prompt(top, "Which algorithm?", kv_placeholder_slots=4)
    # Copied high-surprisal words MUST appear strictly before KV slots and the query
    pos_words = prompt.index("quicksort")
    pos_kv = prompt.index("<kv>")
    pos_query = prompt.index("Which algorithm?")
    assert pos_words < pos_kv < pos_query

    # v_scale=0.5 scaling leaves keys untouched and halves values without mutating inputs
    k = np.ones((1, 2, 4, 8), dtype=np.float32) * 2.0
    v = np.ones((1, 2, 4, 8), dtype=np.float32) * 4.0
    scaled = scale_translated_kv([(k, v)], v_scale=0.5)
    assert np.allclose(scaled[0][0], k)
    assert np.allclose(scaled[0][1], v * 0.5)
    assert float(v[0, 0, 0, 0]) == 4.0  # original not mutated
