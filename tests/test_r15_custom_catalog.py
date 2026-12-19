"""Phase R15 tests: custom-catalog loaders, persisted aliases, q95 norm clipping, prebuilt bridges, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

import platos_key as pk
from platos_key.cli import build_parser


def _make_tiny_gpt2(
    *,
    model_id: str = "tiny-gpt2",
    n_layer: int = 3,
    n_embd: int = 24,
    seed: int = 0,
    chat_mode: bool = False,
    system_prompt: str | None = None,
) -> pk.HFModelAdapter:
    torch.manual_seed(seed)
    vocab_words = [
        "<pad>", "<eos>", "The", "is", "in", "of", "about", "describe", "known", "as",
        "Kopitar", "Jernej", "Silvela", "Francisco", "Yorkfield", "Intel", "France", "Germany",
        "Paris", "Berlin", "Entity0", "Entity1", "Entity2", "Entity3", "Entity4", "Entity5",
        "Entity6", "Entity7", "Entity8", "Entity9", "Entity10", "Entity11", "ProductAlpha",
        "AlphaProd", "BetaChip", "ChipB", "GammaOS", "System:", "User:", "Assistant:",
    ]
    vocab = {w: i for i, w in enumerate(vocab_words)}
    tok_raw = Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    tok_raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_raw,
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<eos>",
    )
    cfg = GPT2Config(
        vocab_size=len(vocab),
        n_positions=64,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=4,
    )
    model = GPT2LMHeadModel(cfg).eval()
    ad = pk.HFModelAdapter.__new__(pk.HFModelAdapter)
    ad.model_id = model_id
    ad.device = torch.device("cpu")
    ad.dtype = torch.float32
    ad.chat_mode = chat_mode
    ad.system_prompt = system_prompt
    ad.assistant_prefix = ""
    ad.prompt_prefix = ""
    ad.quantized = False
    ad.device_map = None
    ad.tokenizer = tok
    ad.model = model
    ad.blocks = model.transformer.h
    ad.num_layers = n_layer
    ad.base_hidden_size = n_embd
    ad.hc_count = 1
    ad.hidden_size = n_embd
    ad._cache_kwarg = "past_key_values"
    return ad


def test_load_subject_catalog_all_formats_and_aliases(tmp_path: Path) -> None:
    # 1. Pipe-delimited .txt
    txt_p = tmp_path / "domain.txt"
    txt_p.write_text(
        "# comment\n"
        "Jernej Kopitar | Kopitar | Bartholomaus Kopitar\n"
        "Francisco Silvela | Silvela\n"
        "Jernej Kopitar\n",
        encoding="utf-8",
    )
    cat_txt = pk.load_subject_catalog(txt_p)
    assert cat_txt.subjects == ["Jernej Kopitar", "Francisco Silvela"]
    assert cat_txt.aliases == {
        "Kopitar": "Jernej Kopitar",
        "Bartholomaus Kopitar": "Jernej Kopitar",
        "Silvela": "Francisco Silvela",
    }

    # 2. Tab-delimited .tsv
    tsv_p = tmp_path / "domain.tsv"
    tsv_p.write_text("ProductAlpha\tAlphaProd\tPA-1\nBetaChip\tChipB\n", encoding="utf-8")
    cat_tsv = pk.load_subject_catalog(tsv_p)
    assert cat_tsv.subjects == ["ProductAlpha", "BetaChip"]
    assert cat_tsv.aliases == {"AlphaProd": "ProductAlpha", "PA-1": "ProductAlpha", "ChipB": "BetaChip"}

    # 3. Headered .csv + headerless .csv
    csv_h = tmp_path / "header.csv"
    csv_h.write_text(
        "name,aliases,notes\n"
        "ProductAlpha,AlphaProd;PA-1,internal\n"
        "BetaChip,ChipB,v2\n",
        encoding="utf-8",
    )
    cat_csv = pk.load_subject_catalog(csv_h)
    assert cat_csv.subjects == ["ProductAlpha", "BetaChip"]
    assert cat_csv.aliases == {"AlphaProd": "ProductAlpha", "PA-1": "ProductAlpha", "ChipB": "BetaChip"}

    csv_nh = tmp_path / "noheader.csv"
    csv_nh.write_text("GammaOS,GOS;Gamma\n", encoding="utf-8")
    cat_nh = pk.load_subject_catalog(csv_nh)
    assert cat_nh.subjects == ["GammaOS"]
    assert cat_nh.aliases == {"GOS": "GammaOS", "Gamma": "GammaOS"}

    # 4. .jsonl
    jl_p = tmp_path / "domain.jsonl"
    jl_p.write_text(
        json.dumps({"subject": "Yorkfield", "aliases": ["Core 2 Quad Yorkfield"]}) + "\n"
        + json.dumps("Intel") + "\n",
        encoding="utf-8",
    )
    cat_jl = pk.load_subject_catalog(jl_p)
    assert cat_jl.subjects == ["Yorkfield", "Intel"]
    assert cat_jl.aliases == {"Core 2 Quad Yorkfield": "Yorkfield"}

    # 5. .json (object form with subjects + aliases)
    js_p = tmp_path / "domain.json"
    js_p.write_text(
        json.dumps({"subjects": ["France", "Germany"], "aliases": {"French Republic": "France", "Unknown": "Missing"}}),
        encoding="utf-8",
    )
    cat_js = pk.load_subject_catalog(js_p)
    assert cat_js.subjects == ["France", "Germany"]
    assert cat_js.aliases == {"French Republic": "France"}

    # Standalone alias file
    al_p = tmp_path / "aliases.json"
    al_p.write_text(json.dumps({"DE": "Germany", "FR": "France"}), encoding="utf-8")
    loaded_al = pk.load_aliases_file(al_p)
    assert loaded_al == {"DE": "Germany", "FR": "France"}
    merged = cat_js.merged_with(loaded_al)
    assert merged.aliases["DE"] == "Germany"

    # parse_donor_spec
    assert pk.parse_donor_spec("meta-llama/Llama-3.1-8B@11") == ("meta-llama/Llama-3.1-8B", 11)
    assert pk.parse_donor_spec("Qwen/Qwen4-35B-A3B") == ("Qwen/Qwen4-35B-A3B", None)


def test_bank_persisted_aliases_roundtrip_and_auto_serve(tmp_path: Path) -> None:
    ad = _make_tiny_gpt2(n_layer=2, n_embd=24, seed=7, chat_mode=True)
    rng = np.random.default_rng(7)
    deltas = rng.standard_normal((2, 24)).astype(np.float32) * 2.0
    bank = pk.SubjectDeltaBank.from_deltas(
        ["ProductAlpha", "BetaChip"],
        deltas,
        recipient_layer=1,
        storage="int8",
        alpha=0.80,
        recipient_model="tiny-gpt2",
    ).with_aliases({"AlphaProd": "ProductAlpha", "ChipB": "BetaChip"})

    assert bank.aliases == {"AlphaProd": "ProductAlpha", "ChipB": "BetaChip"}
    saved = bank.save(tmp_path / "aliased_bank.npz")
    reloaded = pk.SubjectDeltaBank.load(saved)
    assert reloaded.aliases == {"AlphaProd": "ProductAlpha", "ChipB": "BetaChip"}

    # serve_prompts() automatically uses persisted aliases with zero explicit matcher!
    res = reloaded.serve_prompts(
        ad,
        ["describe AlphaProd", "describe ChipB"],
        max_new_tokens=3,
        gate="none",
        return_before=True,
    )
    assert [r.in_bank for r in res] == [True, True]
    assert [r.injected for r in res] == [True, True]
    assert [r.subject for r in res] == ["ProductAlpha", "BetaChip"]
    assert [r.matched_span for r in res] == ["AlphaProd", "ChipB"]

    # merge() preserves persisted aliases
    merged = pk.SubjectDeltaBank.merge([reloaded, reloaded], mode="mean")
    assert merged.aliases == {"AlphaProd": "ProductAlpha", "ChipB": "BetaChip"}


def test_bank_delta_norm_clipping() -> None:
    rng = np.random.default_rng(11)
    raw = rng.standard_normal((20, 16)).astype(np.float32)
    raw[0] *= 100.0  # extreme outlier
    bank = pk.SubjectDeltaBank.from_deltas(
        [f"Ent{i}" for i in range(20)],
        raw,
        recipient_layer=1,
        storage="fp32",
    )
    ref = rng.standard_normal((50, 16)).astype(np.float32)
    clipped, cap = bank.clip_by_reference_quantile(ref, quantile=0.95)
    norms = np.linalg.norm(clipped.all_deltas(), axis=1)
    assert float(norms.max()) <= cap + 1e-4
    assert clipped.metadata["delta_norm_clip_quantile"] == 0.95
    with pytest.raises(ValueError):
        bank.clip_norms(0.0)


def test_distill_custom_catalog_with_aliases_q95_and_prebuilt_bridge(tmp_path: Path) -> None:
    specs = {
        "donor_a": (3, 32, 1),
        "donor_b": (3, 28, 2),
        "recip": (2, 24, 3),
    }

    def _factory(model_id: str, **kwargs: Any) -> pk.HFModelAdapter:
        nl, d, sd = specs[model_id]
        return _make_tiny_gpt2(
            model_id=model_id,
            n_layer=nl,
            n_embd=d,
            seed=sd,
            chat_mode=bool(kwargs.get("chat_mode", False)),
        )

    cal = [f"Entity{i}" for i in range(12)]
    tgt_cat = pk.SubjectCatalog(
        subjects=["ProductAlpha", "BetaChip", "GammaOS"],
        aliases={"AlphaProd": "ProductAlpha", "ChipB": "BetaChip"},
    )

    # 1. Multi-donor distill with catalog aliases + R12 q95 norm clipping
    cfg = pk.DistillConfig(
        donor_models=["donor_a", "donor_b"],
        recipient_model="recip",
        storage="int8",
        recipient_chat_mode=True,
        clip_quantile=0.95,
        batch_size=8,
    )
    bank, rep = pk.distill_subject_bank(
        cal,
        tgt_cat,
        cfg,
        adapter_factory=_factory,
        show_progress=False,
    )
    assert len(bank) == 3
    assert bank.aliases == {"AlphaProd": "ProductAlpha", "ChipB": "BetaChip"}
    assert rep["aliases_count"] == 2
    assert rep["clip_quantile"] == 0.95
    assert rep["clip_norm_cap"] is not None and rep["clip_norm_cap"] > 0.0

    # 2. Zero-calibration custom catalog distillation reusing a prebuilt Bridge .npz!
    rng = np.random.default_rng(42)
    z_a = rng.standard_normal((40, 32))
    z_b = rng.standard_normal((40, 24))
    mp = pk.ProcrustesMap.fit(z_a, z_b, scale_mode="projected_frobenius")
    bridge = pk.Bridge(
        donor_model_id="donor_a",
        recipient_model_id="recip",
        layer_a=2,
        layer_b=1,
        key_map=mp,
    )
    bridge_path = bridge.save(tmp_path / "prebuilt_bridge.npz")

    cfg_pb = pk.DistillConfig(
        donor_models=["donor_a"],
        recipient_model="recip",
        storage="int8",
        prebuilt_maps={"donor_a": bridge_path},
        clip_quantile=0.95,
        batch_size=8,
    )
    bank_pb, rep_pb = pk.distill_subject_bank(
        None,  # zero calibration subjects required!
        tgt_cat,
        cfg_pb,
        adapter_factory=_factory,
        show_progress=False,
    )
    assert len(bank_pb) == 3
    assert bank_pb.recipient_layer == 1
    assert bank_pb.donor_layer == 2
    assert bank_pb.aliases == {"AlphaProd": "ProductAlpha", "ChipB": "BetaChip"}
    assert rep_pb["calibration_subjects"] == 0
    assert rep_pb["donors"][0]["selected_metrics"]["prebuilt"] is True


def test_r15_cli_flags_parse(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "distill",
            "--donor", "meta-llama/Llama-3.1-8B@11",
            "--recipient", "Qwen/Qwen2.5-3B-Instruct",
            "--subjects", str(tmp_path / "products.csv"),
            "--aliases", str(tmp_path / "aliases.json"),
            "--bridge", str(tmp_path / "bridge.npz"),
            "--clip-quantile", "0.95",
            "--out", str(tmp_path / "bank.npz"),
            "--chat",
        ]
    )
    assert args.donor == ["meta-llama/Llama-3.1-8B@11"]
    assert args.calibration_subjects is None
    assert args.clip_quantile == 0.95
    assert args.bridge == [str(tmp_path / "bridge.npz")]

    sargs = parser.parse_args(
        [
            "subject-bank", "serve",
            "--bank", str(tmp_path / "bank.npz"),
            "--prompt", "Describe AlphaProd.",
            "--alpha-schedule", "power",
            "--alpha-gamma", "1.5",
            "--mention-policy", "all",
        ]
    )
    assert sargs.alpha_schedule == "power"
    assert sargs.alpha_gamma == 1.5
    assert sargs.mention_policy == "all"
