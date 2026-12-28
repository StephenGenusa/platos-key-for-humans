"""Unit tests for multi-layer band trajectory alignment, RoPE-preserving earlier-subject masking, and SteeringVector persistence."""

from __future__ import annotations

import numpy as np
import torch

from platos_key.bridge import SteeringVector, TrajectoryBridge
from platos_key.maps import random_semi_orthogonal
from platos_key.model import HFModelAdapter
from platos_key.trajectory import TrajectoryMap, select_layer_band


class _MockTokenizer:
    def __init__(self) -> None:
        self.bos_token_id = 1
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.chat_template = None

    def __call__(self, text: str, *, add_special_tokens: bool = True, return_offsets_mapping: bool = False):
        words = text.split(" ")
        ids = []
        offsets = []
        if add_special_tokens:
            ids.append(1)
            offsets.append((0, 0))
        cursor = 0
        for i, w in enumerate(words):
            if i > 0:
                cursor += 1
            ids.append(10 + i)
            offsets.append((cursor, cursor + len(w)))
            cursor += len(w)
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def decode(self, ids, **_kwargs) -> str:
        return "Wellington"


class _SpyTransformer(torch.nn.Module):
    """Minimal multi-layer PyTorch transformer double that records attention_mask and position_ids."""

    def __init__(self, vocab: int = 64, d: int = 12, n_layers: int = 4) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, d)
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(d, d, bias=False) for _ in range(n_layers)])
        for b in self.blocks:
            torch.nn.init.eye_(b.weight)
        self.head = torch.nn.Linear(d, vocab, bias=False)
        self.seen_masks: list[torch.Tensor | None] = []
        self.seen_pos_ids: list[torch.Tensor | None] = []

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False, **_kwargs):
        self.seen_masks.append(None if attention_mask is None else attention_mask.detach().clone())
        self.seen_pos_ids.append(None if position_ids is None else position_ids.detach().clone())
        h = self.emb(input_ids)
        for blk in self.blocks:
            h = blk(h)
        return type("Out", (), {"logits": self.head(h), "past_key_values": None})()


def _make_spy_adapter(d: int = 12, n_layers: int = 4) -> tuple[HFModelAdapter, _SpyTransformer]:
    spy = _SpyTransformer(d=d, n_layers=n_layers)
    adapter = object.__new__(HFModelAdapter)
    adapter.model_id = "spy-tiny"
    adapter.gguf_file = None
    adapter.chat_mode = False
    adapter.system_prompt = None
    adapter.assistant_prefix = ""
    adapter.prompt_prefix = ""
    adapter.tokenizer = _MockTokenizer()
    adapter.model = spy
    adapter.blocks = spy.blocks
    adapter.num_layers = n_layers
    adapter.orig_num_layers = n_layers
    adapter.base_hidden_size = d
    adapter.hc_count = 1
    adapter.hidden_size = d
    adapter.device = torch.device("cpu")
    adapter.dtype = torch.float32
    adapter._cache_kwarg = "past_key_values"
    return adapter, spy


def test_select_layer_band_across_depths() -> None:
    b12 = select_layer_band(12, low_frac=0.20, high_frac=0.80)
    b28 = select_layer_band(28, low_frac=0.20, high_frac=0.80)
    b32 = select_layer_band(32, low_frac=0.20, high_frac=0.80)
    b64 = select_layer_band(64, low_frac=0.20, high_frac=0.80, step=2)

    assert b12[0] >= 2 and b12[-1] <= 10 and b12 == sorted(b12)
    assert b28[0] >= 5 and b28[-1] <= 23
    assert b32[0] >= 6 and b32[-1] <= 26
    assert all(b64[i + 1] - b64[i] == 2 for i in range(len(b64) - 1))


def test_trajectory_map_fit_transform_and_save_load(tmp_path) -> None:
    rng = np.random.default_rng(13)
    n, d_a, d_b = 120, 16, 20
    donor_layers = {}
    recip_layers = {}
    true_rotations = {}
    pairs = [(3, 4), (5, 7), (7, 10)]
    for la, lb in pairs:
        Za = rng.standard_normal((n, d_a)) + la * 0.2
        R = random_semi_orthogonal(d_b, d_a, rng=rng)
        Zb = 1.3 * (Za @ R.T) + lb * 0.1
        donor_layers[la] = Za
        recip_layers[lb] = Zb
        true_rotations[(la, lb)] = R

    tmap = TrajectoryMap.fit(donor_layers, recip_layers, layer_pairs=pairs, map_kind="procrustes")
    assert tmap.layer_pairs == pairs
    patches = tmap.transform({la: donor_layers[la][0] for la, _ in pairs})
    assert [lb for lb, _ in patches] == [4, 7, 10]
    for (la, lb), (out_lb, vec) in zip(pairs, patches):
        assert out_lb == lb
        assert np.allclose(vec, recip_layers[lb][0], atol=1e-9)

    p = tmap.save(tmp_path / "traj.npz")
    loaded = TrajectoryMap.load(p)
    patches2 = loaded.transform({la: donor_layers[la][0] for la, _ in pairs})
    for (_, v1), (_, v2) in zip(patches, patches2):
        assert np.allclose(v1, v2, atol=1e-9)

    # Also verify soft_whitened mode
    tmap_sw = TrajectoryMap.fit(donor_layers, recip_layers, layer_pairs=pairs, map_kind="soft_whitened", alpha=0.35)
    assert len(tmap_sw.maps) == 3


def test_mask_earlier_subject_tokens_preserves_pos0_and_rope_position_ids() -> None:
    adapter, spy = _make_spy_adapter(d=12, n_layers=4)
    # Prompt tokens with BOS: [BOS(0), The(1), capital(2), of(3), New(4), South(5), Wales(6), is(7)]
    prompt = "The capital of New South Wales is"
    subject = "New South Wales"

    adapter.run(prompt, subject, max_new_tokens=0, extract_layers=[2], mask_earlier_subject_tokens=False)
    adapter.run(prompt, subject, max_new_tokens=0, extract_layers=[2], mask_earlier_subject_tokens=True)

    mask_unmasked, mask_masked = spy.seen_masks[0], spy.seen_masks[1]
    pos_unmasked, pos_masked = spy.seen_pos_ids[0], spy.seen_pos_ids[1]
    assert mask_masked is not None and pos_masked is not None
    # Token 0 (BOS/sink) must stay visible (1); tokens 4, 5 ("New", "South") masked to 0; token 6 ("Wales") stays 1
    assert mask_masked[0, 0].item() == 1
    assert mask_masked[0, 4].item() == 0
    assert mask_masked[0, 5].item() == 0
    assert mask_masked[0, 6].item() == 1
    assert mask_masked[0, 7].item() == 1
    # RoPE position_ids must remain strictly sequential [0, 1, ..., 7]
    expected_pos = torch.arange(8, dtype=torch.long).unsqueeze(0)
    assert torch.equal(pos_masked, expected_pos)
    if pos_unmasked is not None:
        assert torch.equal(pos_masked, pos_unmasked)
    assert mask_unmasked is not None and int(mask_unmasked.sum().item()) == 8


def test_trajectory_bridge_swap_and_save_load(tmp_path) -> None:
    donor, _ = _make_spy_adapter(d=12, n_layers=4)
    recip, spy_r = _make_spy_adapter(d=12, n_layers=4)
    rng = np.random.default_rng(21)
    pairs = [(2, 2), (3, 3)]
    d_states = {l: rng.standard_normal((40, 12)) for l, _ in pairs}
    r_states = {l: rng.standard_normal((40, 12)) for _, l in pairs}
    tmap = TrajectoryMap.fit(d_states, r_states, layer_pairs=pairs, map_kind="procrustes")
    tbridge = TrajectoryBridge(
        donor_model_id="donor",
        recipient_model_id="recip",
        trajectory_map=tmap,
    )
    res = tbridge.swap(
        "The capital of New Zealand is",
        "New Zealand",
        into="The capital of New South Wales is",
        target_subject="New South Wales",
        donor=donor,
        recipient=recip,
        max_new_tokens=1,
        mask_earlier_subject_tokens=True,
    )
    assert res.layer_a == 2 and res.layer_b == 2
    # Recipient after-pass must have used earlier-subject masking
    assert any(m is not None and m[0, 4].item() == 0 and m[0, 6].item() == 1 for m in spy_r.seen_masks)

    p = tbridge.save(tmp_path / "tbridge.npz")
    loaded = TrajectoryBridge.load(p)
    assert loaded.trajectory_map.layer_pairs == pairs


def test_steering_vector_save_load_roundtrip(tmp_path) -> None:
    vec = np.linspace(-1.0, 1.0, 16, dtype=np.float64)
    sv = SteeringVector(vector=vec, layer=7, model_id="demo-model", metadata={"axis": "concise"})
    saved_path = sv.save(tmp_path / "sv.npz")
    assert saved_path.exists()
    loaded = SteeringVector.load(saved_path)
    assert np.allclose(loaded.vector, vec)
    assert loaded.layer == 7
    assert loaded.model_id == "demo-model"
    assert loaded.metadata == {"axis": "concise"}
