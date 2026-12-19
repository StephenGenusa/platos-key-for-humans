"""CPU-only unit and GPT-2 integration tests for SubjectDeltaBank (R7/R8)."""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

import platos_key as pk
from platos_key.cli import main as cli_main
from platos_key.model import _resolve_blocks, _resolve_hidden_size


class _TinyTokenizer:
    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = 1
        self.pad_token_id = 0
        self.bos_token_id = 2
        self.bos_token = "<bos>"
        self.chat_template = None
        self._vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1, "<bos>": 2}
        self._inv: dict[int, str] = {0: "<pad>", 1: "<eos>", 2: "<bos>"}

    def _id(self, tok: str) -> int:
        if tok not in self._vocab:
            idx = len(self._vocab)
            self._vocab[tok] = idx if idx < self.vocab_size else 3 + (hash(tok) % (self.vocab_size - 3))
            self._inv[self._vocab[tok]] = tok
        return self._vocab[tok]

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        ids: list[int] = [2] if add_special_tokens else []
        offsets: list[tuple[int, int]] = [(0, 0)] if add_special_tokens else []
        for m in re.finditer(r"\S+", text):
            ids.append(self._id(m.group(0)))
            offsets.append((m.start(), m.end()))
        out: dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def decode(self, ids: list[int], **_kwargs: Any) -> str:
        return " ".join(self._inv.get(int(i), f"t{i}") for i in ids if int(i) not in (0, 1, 2))


def _make_real_gpt2_adapter(*, n_layer: int = 2, n_embd: int = 32, seed: int = 0) -> pk.HFModelAdapter:
    torch.manual_seed(seed)
    cfg = GPT2Config(
        vocab_size=128,
        n_positions=128,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=4,
        eos_token_id=1,
        bos_token_id=2,
        pad_token_id=0,
    )
    model = GPT2LMHeadModel(cfg).eval()
    adapter = object.__new__(pk.HFModelAdapter)
    adapter.model_id = f"tiny-gpt2-{seed}"
    adapter.device = torch.device("cpu")
    adapter.dtype = torch.float32
    adapter.chat_mode = False
    adapter.system_prompt = None
    adapter.assistant_prefix = ""
    adapter.prompt_prefix = ""
    adapter.tokenizer = _TinyTokenizer()
    adapter.model = model
    adapter.blocks = _resolve_blocks(model)
    adapter.num_layers = len(adapter.blocks)
    adapter.hidden_size = _resolve_hidden_size(model)
    fwd_params = inspect.signature(model.forward).parameters
    adapter._cache_kwarg = "cache" if "cache" in fwd_params else "past_key_values"
    return adapter


def test_subject_delta_bank_build_quantize_and_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n, d_a, d_b = 48, 24, 20
    Z_a = rng.standard_normal((n, d_a))
    Z_b = rng.standard_normal((n, d_b))
    mp = pk.ProcrustesMap.fit(Z_a[:30], Z_b[:30])
    subjects = [f"Entity  {i}" if i % 5 == 0 else f"Entity {i}" for i in range(n)]

    bank_fp32 = pk.SubjectDeltaBank.build(
        subjects,
        Z_a,
        Z_b,
        mp,
        recipient_layer=8,
        donor_layer=9,
        storage="fp32",
        alpha=0.75,
        confidence_threshold=0.5,
        donor_model="mistralai/Mistral-7B-v0.1",
        recipient_model="Qwen/Qwen2.5-7B",
        metadata={"phase": "r8"},
    )
    assert len(bank_fp32) == n
    assert "Entity 0" in bank_fp32
    assert "Entity   0" in bank_fp32  # whitespace normalized
    assert bank_fp32.bytes_per_entry == 4 * d_b

    # Exact delta check
    expected_0 = (mp.transform(Z_a[0]) - Z_b[0]).astype(np.float32)
    got_0 = bank_fp32.lookup("Entity 0")
    assert got_0 is not None
    assert np.allclose(got_0, expected_0, atol=1e-5)

    # int8 quantization accuracy & byte size
    bank_int8 = bank_fp32.quantize("int8")
    assert bank_int8.bytes_per_entry == d_b + 4
    deltas_fp32 = bank_fp32.all_deltas()
    deltas_int8 = bank_int8.all_deltas()
    rel_err = np.linalg.norm(deltas_fp32 - deltas_int8) / np.linalg.norm(deltas_fp32)
    assert rel_err < 0.02

    # Save / load + hub detection round-trip
    saved_int8 = bank_int8.save(tmp_path / "bank_int8.npz")
    assert pk.detect_artifact_type(saved_int8) == "SubjectDeltaBank"
    reloaded = pk.load_artifact(saved_int8)
    assert isinstance(reloaded, pk.SubjectDeltaBank)
    assert reloaded.storage == "int8"
    assert reloaded.recipient_layer == 8
    assert reloaded.donor_layer == 9
    assert reloaded.alpha == pytest.approx(0.75)
    assert reloaded.confidence_threshold == pytest.approx(0.5)
    assert np.allclose(reloaded.all_deltas(), deltas_int8, atol=1e-6)

    # fp16 round-trip
    saved_fp16 = bank_fp32.quantize("fp16").save(tmp_path / "bank_fp16.npz")
    reloaded_fp16 = pk.SubjectDeltaBank.load(saved_fp16)
    assert reloaded_fp16.storage == "fp16"
    assert reloaded_fp16.bytes_per_entry == 2 * d_b
    assert np.allclose(reloaded_fp16.all_deltas(), deltas_fp32, atol=1e-2)

    # pca_fp16 fitted on training deltas only
    pca_mean, pca_comp = pk.SubjectDeltaBank.fit_pca_basis(deltas_fp32[:30], rank=8)
    bank_pca = bank_fp32.quantize("pca_fp16", pca_components=pca_comp, pca_mean=pca_mean)
    assert bank_pca.pca_rank == 8
    assert bank_pca.bytes_per_entry == 16
    saved_pca = bank_pca.save(tmp_path / "bank_pca.npz")
    reloaded_pca = pk.SubjectDeltaBank.load(saved_pca)
    assert reloaded_pca.storage == "pca_fp16"
    assert reloaded_pca.pca_rank == 8
    assert np.allclose(reloaded_pca.all_deltas(), bank_pca.all_deltas(), atol=1e-5)


def test_subject_delta_bank_deduplicates_subjects_and_handles_missing() -> None:
    deltas = np.array([[1.0, 3.0], [3.0, 5.0], [10.0, 20.0]], dtype=np.float32)
    bank = pk.SubjectDeltaBank.from_deltas(
        ["Paris", "  Paris  ", "Berlin"],
        deltas,
        recipient_layer=2,
        storage="fp32",
        confidence_threshold=None,
    )
    assert len(bank) == 2
    assert np.allclose(bank.lookup("Paris"), np.array([2.0, 4.0], dtype=np.float32))
    assert bank.lookup("Tokyo") is None

    found, batch = bank.lookup_many(["Berlin", "Tokyo", "Paris"])
    assert found.tolist() == [True, False, True]
    assert np.allclose(batch[0], [10.0, 20.0])
    assert np.allclose(batch[1], [0.0, 0.0])
    assert np.allclose(batch[2], [2.0, 4.0])


def test_subject_delta_bank_serve_batch_gating_on_tiny_gpt2() -> None:
    adapter = _make_real_gpt2_adapter(n_layer=2, n_embd=32, seed=4)
    subjects = ["France", "Germany"]
    states = pk.extract_subject_states(adapter, subjects, layers=[1], show_progress=False)
    assert states[1].shape == (2, 32)

    # Strong synthetic delta so injection deterministically changes output when triggered
    rng = np.random.default_rng(11)
    deltas = (rng.standard_normal((2, 32)) * 5.0).astype(np.float32)
    bank = pk.SubjectDeltaBank.from_deltas(
        subjects,
        deltas,
        recipient_layer=1,
        storage="int8",
        alpha=0.75,
        confidence_threshold=0.5,
    )

    prompts = ["Capital of France is", "Capital of Germany is", "Capital of Japan is"]
    prompt_subjs = ["France", "Germany", "Japan"]

    # High threshold (1.01) triggers every in-bank subject, skips unknown Japan
    res_all = bank.serve_batch(adapter, prompts, prompt_subjs, max_new_tokens=3, confidence_threshold=1.01)
    assert [r.in_bank for r in res_all] == [True, True, False]
    assert [r.injected for r in res_all] == [True, True, False]
    assert res_all[2].before == res_all[2].after

    # Zero threshold (-0.01) triggers nobody, even for in-bank subjects
    res_none = bank.serve_batch(adapter, prompts, prompt_subjs, max_new_tokens=3, confidence_threshold=-0.01)
    assert [r.injected for r in res_none] == [False, False, False]
    assert all(r.before == r.after for r in res_none)

    # confidence_threshold=None forces ungated serving for all banked subjects
    res_ungated = bank.serve_batch(adapter, prompts, prompt_subjs, max_new_tokens=3, confidence_threshold=None)
    assert [r.injected for r in res_ungated] == [True, True, False]

    # Single-prompt helper matches serve_batch
    one = bank.serve(adapter, prompts[0], prompt_subjs[0], max_new_tokens=3, confidence_threshold=None)
    assert one.injected is True and one.after == res_ungated[0].after


def test_cli_subject_bank_info_and_convert(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rng = np.random.default_rng(0)
    bank = pk.SubjectDeltaBank.from_deltas(
        ["Alice", "Bob", "Carol"],
        rng.standard_normal((3, 16)).astype(np.float32),
        recipient_layer=8,
        donor_layer=9,
        storage="fp32",
        donor_model="donor/m",
        recipient_model="recip/m",
    )
    src = bank.save(tmp_path / "src.npz")
    dst = tmp_path / "dst_int8.npz"

    cli_main(["subject-bank", "info", "--bank", str(src)])
    info: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert info["subjects"] == 3
    assert info["storage"] == "fp32"
    assert info["recipient_layer"] == 8

    cli_main(["subject-bank", "convert", "--bank", str(src), "--storage", "int8", "--out", str(dst)])
    conv: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert conv["storage"] == "int8"
    assert conv["bytes_per_entry"] == 20
    assert dst.exists()
