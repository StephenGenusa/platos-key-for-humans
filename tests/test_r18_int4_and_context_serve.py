"""CPU unit tests for Phase R18e int4 SubjectDeltaBank storage and ContextGatedMatcher serving."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel

import platos_key as pk


class _TinyCharTokenizer:
    def __init__(self) -> None:
        vocab = [chr(i) for i in range(32, 127)] + ["\n"]
        self._c2i = {c: i + 2 for i, c in enumerate(vocab)}
        self._i2c = {i + 2: c for i, c in enumerate(vocab)}
        self.eos_token_id = 1
        self.bos_token_id = 1
        self.pad_token_id = 0
        self.chat_template = None

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
        ids = [self._c2i.get(ch, 2) for ch in text]
        out: dict[str, object] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out

    def decode(self, ids, skip_special_tokens: bool = True, clean_up_tokenization_spaces: bool = False) -> str:
        return "".join(self._i2c.get(int(i), "") for i in ids if int(i) >= 2)


def _tiny_gpt2_adapter(d_model: int = 48) -> pk.HFModelAdapter:
    torch.manual_seed(0)
    cfg = GPT2Config(
        vocab_size=128, n_positions=128, n_embd=d_model, n_layer=2, n_head=4, bos_token_id=1, eos_token_id=1
    )
    model = GPT2LMHeadModel(cfg).eval()
    adapter = pk.HFModelAdapter.__new__(pk.HFModelAdapter)
    adapter.model_id = "tiny-gpt2"
    adapter.gguf_file = None
    adapter.device = torch.device("cpu")
    adapter.dtype = torch.float32
    adapter.model = model
    adapter.tokenizer = _TinyCharTokenizer()
    adapter.blocks = list(model.transformer.h)
    adapter.num_layers = 2
    adapter.base_hidden_size = d_model
    adapter.hc_count = 1
    adapter.hidden_size = d_model
    adapter.chat_mode = False
    adapter.system_prompt = None
    adapter.prompt_prefix = ""
    adapter.assistant_prefix = ""
    adapter._cache_kwarg = "past_key_values"
    return adapter


def test_int4_storage_roundtrip_and_fidelity(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    for d in (48, 64, 100, 1536, 2048):
        deltas = rng.normal(0.0, 1.5, size=(12, d)).astype(np.float32)
        subjs = [f"Concept_{i}" for i in range(12)]
        bank4 = pk.SubjectDeltaBank.from_deltas(
            subjs, deltas, recipient_layer=1, storage="int4", recipient_model="tiny"
        )
        # Verify compact size (half of int8 at large d)
        n_groups = (d + 63) // 64
        assert bank4.bytes_per_entry == (n_groups * 64) // 2 + n_groups * 2
        if d >= 1536:
            bank8 = bank4.quantize("int8")
            assert bank4.bytes_per_entry < bank8.bytes_per_entry * 0.56

        # High cosine fidelity (>0.985)
        rec = bank4.all_deltas()
        assert rec.shape == (12, d)
        cos = np.sum(rec * deltas, axis=1) / (np.linalg.norm(rec, axis=1) * np.linalg.norm(deltas, axis=1))
        assert float(cos.mean()) > 0.985

        # Exact disk save/load round-trip
        p = bank4.save(tmp_path / f"bank_{d}.npz")
        loaded = pk.SubjectDeltaBank.load(p)
        assert loaded.storage == "int4"
        assert loaded.bytes_per_entry == bank4.bytes_per_entry
        assert np.allclose(loaded.all_deltas(), rec, atol=1e-6)


def test_serve_prompts_and_sidecar_with_context_gate() -> None:
    d = 48
    recip = _tiny_gpt2_adapter(d_model=d)
    rng = np.random.default_rng(1)
    deltas = rng.normal(0.0, 2.0, size=(2, d)).astype(np.float32)
    bank = pk.SubjectDeltaBank.from_deltas(
        ["yield", "graphlib.TopologicalSorter"],
        deltas,
        recipient_layer=1,
        storage="int4",
        alpha=0.80,
        confidence_threshold=None,
    )
    matcher = bank.build_matcher(denylist=frozenset())

    # Fit a domain gate that rejects `yield` in everyday prose and accepts it in Python prompts
    p_in = "Python yield generator"
    p_out = "Highway yield traffic"
    h_in = recip.run_batch([p_in], ["yield"], max_new_tokens=0, extract_layers=[1])[0].keys[1]
    h_out = recip.run_batch([p_out], ["yield"], max_new_tokens=0, extract_layers=[1])[0].keys[1]
    # Add tiny jitter replicas so covariance is non-singular
    H_pos = h_in[None, :] + rng.normal(0.0, 1e-3, size=(8, d)).astype(np.float32)
    H_neg = h_out[None, :] + rng.normal(0.0, 1e-3, size=(8, d)).astype(np.float32)
    cgm = pk.ContextGatedMatcher.fit_domain_gate(matcher, H_pos, H_neg, ridge=0.10)

    # Single-entity serve_prompts with context_gate
    res = bank.serve_prompts(
        recip,
        [p_in, p_out, "Use graphlib.TopologicalSorter here"],
        context_gate=cgm,
        context_gate_mode="hybrid",
        mention_policy="last",
        max_new_tokens=4,
        gate="none",
    )
    assert res[0].in_bank is True and res[0].injected is True
    assert res[1].in_bank is False and res[1].injected is False  # rejected by ContextGatedMatcher!
    assert res[2].in_bank is True and res[2].injected is True    # accepted via qualified fast-path!

    # Multi-entity ("all") + SidecarService integration
    svc = pk.SidecarService(
        recip,
        bank,
        config=pk.SidecarConfig(mention_policy="all", gate="none", default_max_tokens=4),
        matcher=matcher,
        context_gate=cgm,
    )
    r_in = svc.complete_text(p_in, max_tokens=4)
    r_out = svc.complete_text(p_out, max_tokens=4)
    assert r_in["platos_key"]["injected"] is True
    assert r_out["platos_key"]["injected"] is False


def test_entity_stats_and_estimate_firing() -> None:
    d = 48
    recip = _tiny_gpt2_adapter(d_model=d)
    rng = np.random.default_rng(7)
    deltas = rng.normal(0.0, 1.0, size=(5, d)).astype(np.float32)
    deltas[4] = 0.0  # one zero-delta entity
    subjs = ["Francisco Silvela", "Jernej Kopitar", "Mount Erebus", "the", "Zero Entity"]
    bank = pk.SubjectDeltaBank.from_deltas(
        subjs, deltas, recipient_layer=1, storage="int4", alpha=0.90, confidence_threshold=0.70
    )

    stats = bank.entity_stats()
    assert stats["loaded_entities"] == 5
    assert stats["nonzero_delta_entities"] == 4
    # "the" is filtered by DEFAULT_COMMON_STOPWORDS
    assert stats["matcher_reachable_entities"] == 4
    assert stats["matcher_skipped_denylist"] == 1

    est = bank.estimate_firing(recip, sample_size=5, seed=0, batch_size=4)
    assert est["compatible"] is True
    assert est["loaded_entities"] == 5
    assert est["sample_size"] == 5
    assert 0 <= est["estimated_firing_entities_binary"] <= est["matcher_reachable_entities"]
    assert 0 <= est["estimated_firing_entities_power"] <= est["matcher_reachable_entities"]

    svc = pk.SidecarService(
        recip, bank, config=pk.SidecarConfig(mention_policy="all", gate="none", default_max_tokens=3)
    )
    h = svc.health()
    assert h["loaded_entities"] == 5
    assert h["nonzero_delta_entities"] == 4
    assert h["matcher_reachable_entities"] == 4
    svc.estimate_firing(sample_size=5, seed=0, batch_size=4)
    assert "firing_estimate" in svc.health()
    svc.complete_text("Tell me about Francisco Silvela", max_tokens=3)
    st = svc.stats()
    assert st["unique_entities_matched"] == 1
    assert st["unique_entities_fired"] == 1
    assert st["top_fired_subjects"][0]["subject"] == "Francisco Silvela"
