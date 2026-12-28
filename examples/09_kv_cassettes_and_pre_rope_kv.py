"""Demo 9: Lossless Prefix-KV cassettes, bridged routing, pre-RoPE KV alignment, 3-bit packing & WBK.

Demonstrates:
  - Part 1 (Zero-regression Prefix-KV hot-patching):
    `KVCassette` SHA-256 integrity, `KVCassetteStore` isolated cell rebuilds and
    sequence-axis concatenation, and `BridgedCassetteRouter` driven by a zero-label
    ported `MeanShiftProbe` + calibrated negative threshold (unrouted prompts stay bit-identical).
  - Part 2 (Portable cross-family KV translation):
    Exact `apply_rope` / `invert_rope` proving pre-RoPE rotation generalizes to unseen long
    positions (`pos >= 2048`) where post-RoPE fails, `TwoBlockPLSMap` rejecting high-variance
    family-private noise, 3-bit unit-sphere packing (`quantize_unit_sphere_3bit`), and
    Words-Before-KV formatting with `v_scale=0.5`.

Run:
    uv run python examples/09_kv_cassettes_and_pre_rope_kv.py --tiny-cpu
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np

import platos_key as pk


def _fake_kv(rng: np.random.Generator, n_layers: int = 3, seq_len: int = 4) -> list[tuple[np.ndarray, np.ndarray]]:
    return [
        (
            rng.standard_normal((1, 2, seq_len, 8)).astype(np.float32),
            rng.standard_normal((1, 2, seq_len, 8)).astype(np.float32),
        )
        for _ in range(n_layers)
    ]


def _run_tiny_cpu(seed: int) -> None:
    rng = np.random.default_rng(seed)

    print("=== 1. Lossless Prefix-KV Cassettes & Isolated Cell Rebuilds ===")
    store = pk.KVCassetteStore()
    sci_cas = pk.KVCassette.from_kv_pairs("science", "Water boils at 100C.", _fake_kv(rng, seq_len=4), domain="science")
    hist_cas = pk.KVCassette.from_kv_pairs("history", "Rome was founded in 753 BC.", _fake_kv(rng, seq_len=5), domain="history")
    store.add(sci_cas)
    store.add(hist_cas)

    hist_hash_before = store.get("history").sha256
    sci_v2 = pk.KVCassette.from_kv_pairs("science", "Water boils at 100C at 1 atm.", _fake_kv(rng, seq_len=6), domain="science")
    hashes = store.rebuild_cell("science", sci_v2)
    combo = store.concat_cassettes(["science", "history"], cassette_id="sci_plus_hist")
    print(f"  science rebuilt (sha changed)  : {hashes['science'] != sci_cas.sha256}")
    print(f"  history untouched bit-identical: {hashes['history'] == hist_hash_before}")
    print(f"  concat_cassettes tokens        : {combo.prefix_token_count} (integrity={combo.verify_integrity()})")

    with tempfile.TemporaryDirectory() as tmp:
        store.save(Path(tmp) / "cassettes")
        reloaded = pk.KVCassetteStore.load(Path(tmp) / "cassettes")
        print(f"  store save/load verified cells : {reloaded.list_ids()}")

    print("\n=== 2. Bridged Probe Routing (Zero Regression on Unrelated Prompts) ===")
    d_a, d_b = 16, 20
    Z_a = rng.standard_normal((200, d_a))
    R = pk.random_semi_orthogonal(d_b, d_a, rng=rng)
    Z_b = 1.4 * (Z_a @ R.T) + 0.5
    map_b_to_a = pk.ProcrustesMap.fit(Z_b, Z_a)

    sci_dir = rng.standard_normal(d_a)
    sci_dir /= np.linalg.norm(sci_dir)
    H_a_sci = rng.standard_normal((220, d_a)) + 3.0 * sci_dir
    H_a_py = rng.standard_normal((220, d_a)) - 3.0 * sci_dir
    H_b_sci = 1.4 * (H_a_sci @ R.T) + 0.5
    H_b_py = 1.4 * (H_a_py @ R.T) + 0.5

    probe_b = pk.MeanShiftProbe.fit(H_a_sci[:150], H_a_py[:150], gamma=1.0).port(map_b_to_a)
    thr = pk.calibrate_negative_threshold(probe_b.score(H_b_py[:200]), target_fpr=0.001)
    router = pk.BridgedCassetteRouter(store)
    router.add_route("science", probe_b, threshold=thr)

    def _toy_forward(prompt: str, *, past_key_values=None) -> str:
        return f"UNPATCHED:{prompt}" if past_key_values is None else f"CASSETTE({len(past_key_values)}L):{prompt}"

    sci_routed = sum(
        1 for i in range(10) if router.hot_patch_forward(_toy_forward, f"sci_{i}", H_b_sci[200 + i])[1].routed
    )
    py_identical = 0
    for i in range(10):
        base = _toy_forward(f"py_{i}", past_key_values=None)
        out, dec = router.hot_patch_forward(_toy_forward, f"py_{i}", H_b_py[200 + i])
        if (not dec.routed) and hashlib.sha256(out.encode()).hexdigest() == hashlib.sha256(base.encode()).hexdigest():
            py_identical += 1
    print(f"  science routed to cassette     : {sci_routed}/10")
    print(f"  Python SHA-256 bit-identical   : {py_identical}/10")

    print("\n=== 3. Pre-RoPE vs Post-RoPE Generalization at Unseen Positions (2048+) ===")
    head_dim = 16
    pos_tr = np.arange(0, 64)
    pos_te = np.arange(2048, 2080)
    R_k = pk.random_semi_orthogonal(head_dim, head_dim, rng=rng)
    Ka_pre_tr = rng.standard_normal((1, 1, 64, head_dim))
    Ka_pre_te = rng.standard_normal((1, 1, 32, head_dim))
    Ka_post_tr = pk.apply_rope(Ka_pre_tr, positions=pos_tr)
    Kb_post_tr = pk.apply_rope(Ka_pre_tr @ R_k.T, positions=pos_tr)
    Ka_post_te = pk.apply_rope(Ka_pre_te, positions=pos_te)
    Kb_post_te = pk.apply_rope(Ka_pre_te @ R_k.T, positions=pos_te)

    pre_map = pk.ProcrustesMap.fit(
        pk.invert_rope(Ka_post_tr, positions=pos_tr).reshape(-1, head_dim),
        pk.invert_rope(Kb_post_tr, positions=pos_tr).reshape(-1, head_dim),
    )
    Kb_hat_pre = pk.apply_rope(
        pre_map.transform(pk.invert_rope(Ka_post_te, positions=pos_te).reshape(-1, head_dim)).reshape(Kb_post_te.shape),
        positions=pos_te,
    )
    post_map = pk.ProcrustesMap.fit(Ka_post_tr.reshape(-1, head_dim), Kb_post_tr.reshape(-1, head_dim))
    Kb_hat_post = post_map.transform(Ka_post_te.reshape(-1, head_dim)).reshape(Kb_post_te.shape)
    print(f"  pre-RoPE L2 error at pos 2048+ : {float(np.linalg.norm(Kb_hat_pre - Kb_post_te)):.2e}")
    print(f"  post-RoPE L2 error at pos 2048+: {float(np.linalg.norm(Kb_hat_post - Kb_post_te)):.3f} (breaks!)")

    print("\n=== 4. Two-Block PLS Hub, 3-Bit Packing & Words-Before-KV ===")
    n_pls, d_sh, d_pa, d_pb = 500, 6, 20, 24
    S_sh = rng.standard_normal((n_pls, d_sh))
    Ua = pk.random_semi_orthogonal(d_pa, d_sh, rng=rng)
    Ub = pk.random_semi_orthogonal(d_pb, d_sh, rng=rng)
    Pa = np.linalg.qr(rng.standard_normal((d_pa, d_pa)))[0]
    Pa -= Ua @ (Ua.T @ Pa)
    Pb = np.linalg.qr(rng.standard_normal((d_pb, d_pb)))[0]
    Pb -= Ub @ (Ub.T @ Pb)
    Xa = S_sh @ Ua.T + 8.0 * (rng.standard_normal((n_pls, d_pa)) @ Pa.T)
    Xb_sig = S_sh @ Ub.T
    Xb = Xb_sig + 8.0 * (rng.standard_normal((n_pls, d_pb)) @ Pb.T)
    pls = pk.TwoBlockPLSMap.fit(Xa[:400], Xb[:400], n_components=d_sh, reg=1e-3)
    _, pls_cos = pk.retrieval_top1(pls.transform(Xa[400:]), Xb_sig[400:])
    print(f"  TwoBlockPLSMap shared-signal cos (under 64x private noise): {pls_cos:.4f}")

    kv_vecs = rng.standard_normal((128, 64)).astype(np.float32) * 3.0
    packed = pk.quantize_unit_sphere_3bit(kv_vecs)
    rec = pk.dequantize_unit_sphere_3bit(packed)
    cos_3b = float(
        np.mean(
            np.sum(kv_vecs * rec, axis=1)
            / (np.linalg.norm(kv_vecs, axis=1) * np.linalg.norm(rec, axis=1) + 1e-12)
        )
    )
    ratio = kv_vecs.nbytes / (packed["packed_codes"].nbytes + packed["norms"].nbytes)
    print(f"  3-bit unit-sphere KV packing  : cos={cos_3b:.4f}, compression={ratio:.2f}x vs fp32")

    top_words = pk.select_high_surprisal_words(
        ["the", "quicksort", "pivot", "in", "heap", "tree"], [0.2, 8.5, 6.1, 0.1, 7.2, 3.8], top_k=3
    )
    wbk_prompt = pk.format_words_before_kv_prompt(top_words, "Which algorithm?", kv_placeholder_slots=4)
    scaled_kv = pk.scale_translated_kv([(np.ones((1, 2, 4, 8)), np.ones((1, 2, 4, 8)) * 4.0)], v_scale=0.5)
    print(f"  Words-Before-KV prompt        : {wbk_prompt.replace(chr(10), ' | ')}")
    print(f"  scale_translated_kv(v_scale=0.5) V mean: {float(scaled_kv[0][1].mean()):.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prefix-KV cassettes and pre-RoPE KV alignment demo")
    parser.add_argument("--tiny-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    _run_tiny_cpu(args.seed)


if __name__ == "__main__":
    main()
