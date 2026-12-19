"""Demo 2: Distill a custom domain catalog with persisted aliases (`platos-key distill`, R15).

Mirrors README Quickstart #2. Demonstrates:
  - Loading `.txt`/`.tsv`/`.csv`/`.jsonl`/`.json` entity catalogs with inline aliases
    via `load_subject_catalog()` (`Canonical | Alias1 | Alias2`).
  - Persisting aliases inside a `SubjectDeltaBank` `.npz` so `SubjectMatcher` automatically
    matches aliases (e.g. `"Who was Silvela?"` -> `"Francisco Silvela"`).
  - R12 `q95` delta norm clipping (`clip_by_reference_quantile`) and pre-calibrated `--bridge`
    reuse for zero-calibration small catalogs.
  - Includes `--tiny-cpu` mode (zero HF downloads, runs in ~1s on CPU).

Run:
    uv run python examples/02_distill_custom_catalog.py --tiny-cpu
    uv run python examples/02_distill_custom_catalog.py --donor mistralai/Mistral-7B-v0.1 --recipient Qwen/Qwen2.5-3B-Instruct
"""

from __future__ import annotations

import argparse
import inspect
import tempfile
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

import platos_key as pk


def _tiny_gpt2(model_id: str, *, n_embd: int, seed: int) -> pk.HFModelAdapter:
    torch.manual_seed(seed)
    words = [
        "<pad>", "<eos>", "Who", "was", "Tell", "me", "about", "?", "is", "the", "of",
        "Francisco", "Silvela", "Jernej", "Kopitar", "Yorkfield", "Intel", "Prime", "Minister",
        "Entity0", "Entity1", "Entity2", "Entity3", "Entity4", "Entity5", "Entity6", "Entity7",
        "Entity8", "Entity9", "Entity10", "Entity11", "Entity12", "Entity13", "Entity14", "Entity15",
    ]
    vocab = {w: i for i, w in enumerate(words)}
    tok_raw = Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    tok_raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tok_raw, pad_token="<pad>", eos_token="<eos>", bos_token="<eos>")
    model = GPT2LMHeadModel(
        GPT2Config(vocab_size=len(vocab), n_positions=64, n_embd=n_embd, n_layer=3, n_head=4, bos_token_id=1, eos_token_id=1)
    ).eval()
    ad = pk.HFModelAdapter.__new__(pk.HFModelAdapter)
    ad.model_id = model_id
    ad.gguf_file = None
    ad.device = torch.device("cpu")
    ad.dtype = torch.float32
    ad.chat_mode = False
    ad.system_prompt = None
    ad.assistant_prefix = ""
    ad.prompt_prefix = ""
    ad.quantized = False
    ad.device_map = None
    ad.tokenizer = tok
    ad.model = model
    ad.blocks = model.transformer.h
    ad.num_layers = 3
    ad.base_hidden_size = n_embd
    ad.hc_count = 1
    ad.hidden_size = n_embd
    ad._cache_kwarg = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    return ad


def _run_tiny_cpu() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        cat_path = td / "entities.txt"
        cat_path.write_text(
            "# Domain catalog with inline aliases (Canonical | Alias1 | Alias2)\n"
            "Francisco Silvela | Silvela | Prime Minister Silvela\n"
            "Jernej Kopitar | Kopitar\n"
            "Yorkfield | Intel Yorkfield\n",
            encoding="utf-8",
        )
        catalog = pk.load_subject_catalog(cat_path)
        print(f"Loaded SubjectCatalog ({len(catalog.subjects)} subjects, {len(catalog.aliases)} aliases):")
        print(f"  subjects = {catalog.subjects}")
        print(f"  aliases  = {catalog.aliases}\n")

        donor = _tiny_gpt2("tiny-donor", n_embd=32, seed=0)
        recip = _tiny_gpt2("tiny-recip", n_embd=24, seed=1)

        # Fit Procrustes subject-space bridge on 16 calibration entities
        cal_subjs = [f"Entity{i}" for i in range(16)]
        d_cal = pk.extract_subject_states(donor, cal_subjs, layers=[2], batch_size=8)[2]
        r_cal = pk.extract_subject_states(recip, cal_subjs, layers=[2], batch_size=8)[2]
        key_map, stats = pk.fit_subject_space_map(d_cal, r_cal, scale_mode="projected_frobenius")
        print(
            f"Fitted Procrustes subject-space bridge (32 -> 24): "
            f"scale={key_map.scale:.3f}, val_top1={stats['val_retrieval_top1']:.2f}"
        )

        # Build int8 SubjectDeltaBank with persisted aliases + R12 q95 norm clipping
        d_tgt = pk.extract_subject_states(donor, catalog.subjects, layers=[2], batch_size=8)[2]
        r_tgt = pk.extract_subject_states(recip, catalog.subjects, layers=[2], batch_size=8)[2]
        bank = pk.SubjectDeltaBank.build(
            catalog.subjects,
            d_tgt,
            r_tgt,
            key_map,
            recipient_layer=2,
            donor_layer=2,
            storage="int8",
            alpha=0.80,
            confidence_threshold=0.99,
            donor_model=donor.model_id,
            recipient_model=recip.model_id,
            metadata={"aliases": catalog.aliases},
        )
        cal_deltas = key_map.transform(d_cal) - r_cal
        bank, _clip_stats = bank.clip_by_reference_quantile(cal_deltas, quantile=0.95)
        saved = bank.save(td / "domain_int8.npz")

        # Reload with donor completely absent — aliases load automatically!
        reloaded = pk.SubjectDeltaBank.load(saved)
        res = reloaded.serve_prompts(
            recip,
            ["Who was Silvela ?"],
            max_new_tokens=4,
            alpha_schedule="power",
            alpha_gamma=0.5,
        )[0]
        print(f"Saved & reloaded int8 bank ({saved.stat().st_size} bytes, aliases={len(reloaded.aliases)})")
        print(f"Alias query 'Who was Silvela ?' -> matched canonical subject={res.subject!r} (span={res.matched_span!r}, injected={res.injected})")


def main() -> None:
    p = argparse.ArgumentParser(description="Demo 2: Custom-catalog offline distillation & persisted aliases (R15)")
    p.add_argument("--tiny-cpu", action="store_true", help="Run zero-download synthetic CPU demo")
    p.add_argument("--donor", action="append", default=None, help="Donor HF model ID (optional @layer; repeatable)")
    p.add_argument("--recipient", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--subjects", default=None, help="Path to custom domain catalog (.txt/.tsv/.csv/.jsonl/.json)")
    p.add_argument("--calibration-subjects", default=None, help="Optional calibration subject list")
    p.add_argument("--bridge", default=None, help="Optional pre-calibrated Bridge .npz (skips calibration)")
    p.add_argument("--clip-quantile", type=float, default=0.95)
    p.add_argument("--out", default="runs/custom_domain_int8.npz")
    p.add_argument("--local-only", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    if args.tiny_cpu:
        _run_tiny_cpu()
        return

    if not args.subjects:
        raise SystemExit("Pass --tiny-cpu for an instant CPU walkthrough, or pass --subjects <catalog.txt> (plus --donor / --bridge).")

    donors_raw = args.donor or ["mistralai/Mistral-7B-v0.1"]
    parsed = [pk.parse_donor_spec(d) for d in donors_raw]
    donor_models = [m for m, _ in parsed]
    donor_layers = {m: dl for m, dl in parsed if dl is not None}

    tgt_cat = pk.load_subject_catalog(args.subjects)
    cal_cat = pk.load_subject_catalog(args.calibration_subjects) if args.calibration_subjects else (None if args.bridge else tgt_cat)
    prebuilt = {donor_models[0]: args.bridge} if args.bridge else None

    cfg = pk.DistillConfig(
        donor_models=donor_models,
        recipient_model=args.recipient,
        donor_layers=donor_layers or None,
        recipient_chat_mode=True,
        storage="int8",
        alpha=0.80,
        aliases=tgt_cat.aliases or None,
        clip_quantile=args.clip_quantile,
        prebuilt_maps=prebuilt,
        local_files_only=args.local_only,
    )
    bank, report = pk.distill_subject_bank(cal_cat, tgt_cat, cfg)
    saved = bank.save(args.out)
    print(f"Distilled {len(bank)} subjects ({len(bank.aliases)} aliases) -> {saved} ({saved.stat().st_size:,} bytes)")
    print(f"Summary: { {k: report[k] for k in ('recipient_layer', 'storage', 'bytes_per_entry') if k in report} }")
    # Quick sanity check that norms are finite
    assert np.isfinite(bank.all_deltas()).all()


if __name__ == "__main__":
    main()
