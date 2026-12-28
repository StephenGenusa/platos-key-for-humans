"""Unit tests for lossless Prefix-KV cassettes and bridged cross-model probe routing."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

from platos_key.kv_cassette import (
    BridgedCassetteRouter,
    KVCassette,
    KVCassetteStore,
    RouteDecision,
)
from platos_key.maps import ProcrustesMap, random_semi_orthogonal
from platos_key.probes import MeanShiftProbe, calibrate_negative_threshold


def _make_kv_pairs(
    rng: np.random.Generator,
    n_layers: int = 3,
    n_heads: int = 2,
    seq_len: int = 5,
    head_dim: int = 8,
) -> list[tuple[np.ndarray, np.ndarray]]:
    return [
        (
            rng.standard_normal((1, n_heads, seq_len, head_dim)).astype(np.float32),
            rng.standard_normal((1, n_heads, seq_len, head_dim)).astype(np.float32),
        )
        for _ in range(n_layers)
    ]


def test_kv_cassette_integrity_save_load_and_torch_conversion(tmp_path) -> None:
    rng = np.random.default_rng(1)
    kv = _make_kv_pairs(rng, n_layers=2, n_heads=2, seq_len=4, head_dim=6)
    cas = KVCassette.from_kv_pairs("sci_fact_1", "Water boils at 100C.", kv, domain="science")
    assert cas.prefix_token_count == 4
    assert cas.verify_integrity()

    # Round-trip save & load preserves exact bit values and SHA-256
    p = cas.save(tmp_path / "sci_fact_1.npz")
    loaded = KVCassette.load(p)
    assert loaded.sha256 == cas.sha256
    assert loaded.verify_integrity()
    assert loaded.prefix_text == "Water boils at 100C."
    for (k0, v0), (k1, v1) in zip(zip(cas.keys, cas.values), zip(loaded.keys, loaded.values)):
        assert np.array_equal(k0, k1)
        assert np.array_equal(v0, v1)

    # Corruption detection
    tampered = KVCassette(
        cassette_id=loaded.cassette_id,
        domain=loaded.domain,
        prefix_text=loaded.prefix_text,
        prefix_token_count=loaded.prefix_token_count,
        keys=(loaded.keys[0] + 1e-3, *loaded.keys[1:]),
        values=loaded.values,
        sha256=loaded.sha256,
        metadata=loaded.metadata,
    )
    assert not tampered.verify_integrity()

    # Torch past_key_values conversion
    pkv = loaded.to_past_key_values(dtype=torch.float32)
    assert len(pkv) == 2
    assert pkv[0][0].shape == (1, 2, 4, 6)
    assert isinstance(pkv[0][0], torch.Tensor)


def test_kv_cassette_store_incremental_rebuild_preserves_untouched_cells(tmp_path) -> None:
    rng = np.random.default_rng(2)
    store = KVCassetteStore()
    c1 = KVCassette.from_kv_pairs("cell_a", "Fact A", _make_kv_pairs(rng, seq_len=3))
    c2 = KVCassette.from_kv_pairs("cell_b", "Fact B", _make_kv_pairs(rng, seq_len=4))
    store.add(c1)
    store.add(c2)

    orig_hash_a = store.get("cell_a").sha256
    orig_hash_b = store.get("cell_b").sha256

    # Rebuild ONLY cell_a -> cell_b must remain bit-identical
    c1_new = KVCassette.from_kv_pairs("cell_a", "Fact A v2", _make_kv_pairs(rng, seq_len=5))
    hashes = store.rebuild_cell("cell_a", c1_new)
    assert hashes["cell_a"] == c1_new.sha256
    assert hashes["cell_a"] != orig_hash_a
    assert hashes["cell_b"] == orig_hash_b
    assert np.array_equal(store.get("cell_b").keys[0], c2.keys[0])

    # Concatenation along sequence axis
    combo = store.concat_cassettes(["cell_a", "cell_b"], cassette_id="ab")
    assert combo.prefix_token_count == 5 + 4
    assert combo.keys[0].shape[-2] == 9
    assert combo.verify_integrity()

    # Directory save/load
    store.save(tmp_path / "store")
    reloaded = KVCassetteStore.load(tmp_path / "store")
    assert reloaded.list_ids() == ["cell_a", "cell_b"]
    assert reloaded.get("cell_b").sha256 == orig_hash_b


def test_bridged_cassette_router_routes_science_and_keeps_unrelated_bit_identical() -> None:
    rng = np.random.default_rng(3)
    n, d_a, d_b = 200, 16, 20
    # Shared alignment anchors across donor A -> recipient B
    Z_a = rng.standard_normal((n, d_a))
    R = random_semi_orthogonal(d_b, d_a, rng=rng)
    Z_b = 1.4 * (Z_a @ R.T) + 0.5
    map_b_to_a = ProcrustesMap.fit(Z_b, Z_a)

    # Science vs Python hidden states in donor A, mapped into recipient B
    sci_dir = rng.standard_normal(d_a)
    sci_dir /= np.linalg.norm(sci_dir)
    H_a_sci = rng.standard_normal((220, d_a)) + 3.0 * sci_dir
    H_a_py = rng.standard_normal((220, d_a)) - 3.0 * sci_dir
    H_b_sci = 1.4 * (H_a_sci @ R.T) + 0.5
    H_b_py = 1.4 * (H_a_py @ R.T) + 0.5

    # Zero-label transfer: fit probe on donor A, fold offline to B, calibrate on 200 unlabeled B negatives
    probe_a = MeanShiftProbe.fit(H_a_sci[:150], H_a_py[:150], gamma=1.0)
    probe_b = probe_a.port(map_b_to_a)
    thr = calibrate_negative_threshold(probe_b.score(H_b_py[:200]), target_fpr=0.001)

    store = KVCassetteStore()
    sci_cas = KVCassette.from_kv_pairs("science_cas", "Science prefix", _make_kv_pairs(rng))
    store.add(sci_cas)

    router = BridgedCassetteRouter(store)
    router.add_route("science_cas", probe_b, threshold=thr)

    def toy_forward(prompt: str, *, past_key_values=None) -> str:
        if past_key_values is None:
            return f"UNPATCHED:{prompt}"
        return f"PATCHED({len(past_key_values)}L):{prompt}"

    # 10 held-out science prompts should route to science_cas
    sci_routed = 0
    for i in range(10):
        out, dec = router.hot_patch_forward(toy_forward, f"sci_{i}", H_b_sci[200 + i])
        assert isinstance(dec, RouteDecision)
        if dec.routed and dec.cassette_id == "science_cas" and out.startswith("PATCHED"):
            sci_routed += 1
    assert sci_routed == 10

    # 10 held-out Python prompts must stay SHA-256 bit-identical to unpatched execution
    for i in range(10):
        baseline_out = toy_forward(f"py_{i}", past_key_values=None)
        out, dec = router.hot_patch_forward(toy_forward, f"py_{i}", H_b_py[200 + i])
        assert not dec.routed
        assert dec.cassette_id is None
        h_base = hashlib.sha256(baseline_out.encode()).hexdigest()
        h_out = hashlib.sha256(out.encode()).hexdigest()
        assert h_out == h_base

    # Missing cassette id raises ValueError
    with pytest.raises(KeyError):
        router.add_route("nonexistent", probe_b, threshold=thr)
