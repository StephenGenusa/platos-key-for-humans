"""Unit tests for attention-sink / BOS neutral prefix hygiene and coordinate outlier sanitization."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from platos_key.distill import fit_subject_space_map
from platos_key.model import (
    HFModelAdapter,
    extract_keys_for_facts,
    extract_prompt_states,
    needs_neutral_prefix,
    resolve_neutral_prefix,
)
from platos_key.datasets import Fact
from platos_key.utils import (
    CoordinateOutlierReport,
    audit_coordinate_outliers,
    clamp_coordinate_outliers,
    filter_position_mask,
)


class _FakeTokenizer:
    """Minimal tokenizer double for deterministic BOS / no-BOS tests."""

    def __init__(self, *, bos_id: int | None, eos_token: str | None = "<|endoftext|>", add_bos: bool = True) -> None:
        self.bos_token_id = bos_id
        self.bos_token = "<bos>" if bos_id is not None else None
        self.eos_token = eos_token
        self.eos_token_id = 99 if eos_token is not None else None
        self.pad_token_id = 0
        self.add_bos_token = add_bos
        self.chat_template = None

    def __call__(self, text: str, *, add_special_tokens: bool = True, return_offsets_mapping: bool = False):
        words = text.split(" ")
        ids = []
        offsets = []
        if add_special_tokens and self.bos_token_id is not None and self.add_bos_token:
            ids.append(self.bos_token_id)
            offsets.append((0, 0))
        cursor = 0
        for idx, w in enumerate(words):
            if idx > 0:
                cursor += 1
            start = cursor
            end = start + len(w)
            ids.append(10 + (abs(hash(w)) % 50))
            offsets.append((start, end))
            cursor = end
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def decode(self, ids, **_kwargs) -> str:
        return "Paris"


class _TinyBlock(torch.nn.Module):
    def __init__(self, d: int, scale_pos0: float = 1.0) -> None:
        super().__init__()
        self.d = d
        self.scale_pos0 = scale_pos0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        if self.scale_pos0 != 1.0:
            out[:, 0, :] *= self.scale_pos0
        return out


class _TinyLM(torch.nn.Module):
    def __init__(self, vocab: int = 128, d: int = 16, n_layers: int = 2) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, d)
        torch.manual_seed(0)
        torch.nn.init.normal_(self.emb.weight, mean=0.0, std=0.5)
        self.blocks = torch.nn.ModuleList([_TinyBlock(d, scale_pos0=100.0 if i == 0 else 1.0) for i in range(n_layers)])
        self.head = torch.nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False, **_kwargs):
        h = self.emb(input_ids)
        for blk in self.blocks:
            h = blk(h)
        logits = self.head(h)
        return type("Out", (), {"logits": logits, "past_key_values": None})()


def _make_fake_adapter(*, bos_id: int | None, prompt_prefix: str = "", neutral_prefix=None) -> HFModelAdapter:
    tok = _FakeTokenizer(bos_id=bos_id, add_bos=(bos_id is not None))
    adapter = object.__new__(HFModelAdapter)
    adapter.model_id = "tiny-test"
    adapter.gguf_file = None
    adapter.chat_mode = False
    adapter.system_prompt = None
    adapter.assistant_prefix = ""
    adapter.tokenizer = tok
    adapter.prompt_prefix = resolve_neutral_prefix(
        tok, prompt_prefix=prompt_prefix, neutral_prefix=neutral_prefix
    )
    adapter.model = _TinyLM()
    adapter.blocks = adapter.model.blocks
    adapter.num_layers = len(adapter.blocks)
    adapter.orig_num_layers = adapter.num_layers
    adapter.base_hidden_size = 16
    adapter.hc_count = 1
    adapter.hidden_size = 16
    adapter.device = torch.device("cpu")
    adapter.dtype = torch.float32
    adapter._cache_kwarg = "past_key_values"
    return adapter


def test_needs_neutral_prefix_detects_no_bos_and_warns_on_eos_prefix() -> None:
    tok_with_bos = _FakeTokenizer(bos_id=1, add_bos=True)
    tok_no_bos = _FakeTokenizer(bos_id=None, add_bos=False)
    tok_inactive_bos = _FakeTokenizer(bos_id=1, add_bos=False)

    assert needs_neutral_prefix(tok_with_bos) is False
    assert needs_neutral_prefix(tok_no_bos) is True
    assert needs_neutral_prefix(tok_inactive_bos) is True

    assert resolve_neutral_prefix(tok_no_bos, neutral_prefix="auto") == "\n"
    assert resolve_neutral_prefix(tok_with_bos, neutral_prefix="auto") == ""
    assert resolve_neutral_prefix(tok_no_bos, prompt_prefix="Fact: ", neutral_prefix="auto") == "Fact: "

    with pytest.warns(UserWarning, match="endoftext|eos"):
        pref = resolve_neutral_prefix(tok_no_bos, prompt_prefix="<|endoftext|>")
        assert pref == "<|endoftext|>"


def test_filter_position_mask_excludes_pos0_and_pos1() -> None:
    positions = np.array([0, 1, 2, 5, 0, 3, 1])
    mask01 = filter_position_mask(positions, exclude_positions=(0, 1))
    assert mask01.dtype == np.bool_
    assert mask01.tolist() == [False, False, True, True, False, True, False]

    mask0 = filter_position_mask(positions, exclude_positions=(0,))
    assert mask0.tolist() == [False, True, True, True, False, True, True]


def test_audit_and_clamp_coordinate_outliers_gemma3_spike() -> None:
    rng = np.random.default_rng(123)
    states = rng.standard_normal((200, 64))
    # Inject a Gemma-3 / Apertus-style single-coordinate massive variance spike (>60% variance share)
    states[:, 17] = rng.standard_normal(200) * 18.0
    # Inject extreme values on 2 rows in dim 17 and a high tok_rms spike on row 5
    states[3, 17] = 250.0
    states[9, 17] = -240.0
    states[5, :] *= 60.0

    report = audit_coordinate_outliers(states, max_var_share=0.25, max_tok_rms=40.0)
    assert isinstance(report, CoordinateOutlierReport)
    assert report.needs_clamping is True
    assert 17 in report.outlier_dims
    assert report.max_var_share > 0.60
    assert bool(report.tok_rms_outliers[5]) is True

    clamped, info = clamp_coordinate_outliers(states, percentile=98.0, max_var_share=0.25)
    assert clamped.shape == states.shape
    assert 17 in info["clamped_dims"]
    # Clean dimensions must be bit-identical
    clean_cols = [c for c in range(64) if c != 17]
    assert np.array_equal(clamped[:, clean_cols], states[:, clean_cols])
    # Extreme values in outlier dim 17 must be clamped strictly below their raw magnitude
    assert abs(clamped[3, 17]) < 100.0
    assert abs(clamped[9, 17]) < 100.0


def test_audit_coordinate_outliers_clean_data_no_clamping() -> None:
    rng = np.random.default_rng(7)
    states = rng.standard_normal((150, 64))
    report = audit_coordinate_outliers(states, max_var_share=0.25, max_tok_rms=40.0)
    assert report.needs_clamping is False
    assert report.outlier_dims == ()
    assert int(report.tok_rms_outliers.sum()) == 0
    clamped, info = clamp_coordinate_outliers(states)
    assert np.array_equal(clamped, states)
    assert info["clamped_dims"] == []


def test_extract_prompt_states_exclude_positions() -> None:
    adapter = _make_fake_adapter(bos_id=None, neutral_prefix=None)
    prompts = ["alpha beta gamma delta", "one two three four"]
    # Without excluding pos 0, token 0 has a 100x spike from _TinyBlock
    raw = extract_prompt_states(adapter, prompts, layers=[1], position="mean", skip_first_token=False)
    clean = extract_prompt_states(
        adapter, prompts, layers=[1], position="mean", exclude_positions=(0, 1)
    )
    assert np.linalg.norm(raw[1]) > 5.0 * np.linalg.norm(clean[1])


def test_extract_keys_for_facts_records_position_mask() -> None:
    adapter = _make_fake_adapter(bos_id=None, neutral_prefix=None)
    facts = [
        Fact(fact_id="f0", relation="capital", subject="France", prompt="France has capital", answer="Paris"),
        Fact(fact_id="f1", relation="capital", subject="France", prompt="The capital of France is", answer="Paris"),
    ]
    extracted = extract_keys_for_facts(
        adapter, facts, name="tiny", layers=[1], show_progress=False, exclude_positions=(0,)
    )
    assert extracted.metadata["excluded_positions"] == [0]
    assert extracted.metadata["subject_positions"] == [0, 3]
    assert extracted.metadata["valid_position_mask"] == [False, True]


def test_fit_subject_space_map_audits_and_clamps_outliers() -> None:
    rng = np.random.default_rng(19)
    n, d = 120, 32
    base = rng.standard_normal((n, d))
    donor = base.copy()
    recip = base.copy()
    # Inject a single-coordinate spike into donor
    donor[:, 5] *= 25.0
    donor[10, 5] = 400.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _mp, metrics = fit_subject_space_map(
            donor.astype(np.float32),
            recip.astype(np.float32),
            clamp_outlier_dims=True,
            max_var_share=0.25,
            max_norm_ratio=100.0,
        )
    assert 5 in metrics["donor_outlier_dims"]
    assert metrics["donor_clamped_dims"] == [5]
