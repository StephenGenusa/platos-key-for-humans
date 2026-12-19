"""Demo 21: Complete v0.9.1 Winning-Recipe Long-Tail Pipeline (356K teacher_kl int4 Sidecar + 1-Pass Gate).

Demonstrates the complete end-to-end Phase R21-R22 winning recipe for zero-fine-tuning
long-tail entity grounding on a local chat LLM (`Qwen/Qwen2.5-3B-Instruct`), explaining
each stage and its measured advantages:

  1. Pure multi-word Title-Case long-tail curation (Wikimedia human pageviews [8, 20]/day,
     zero single-word English titles) -> 45.9x fewer surface collisions (`127 / 7,809` ARC/HS
     hits) and literal `+0.000%` general collateral across all 7,809 ARC/HellaSwag items.
  2. Modern 3-family base donor ensemble (`google/gemma-4-12B L22` + `meta-llama/Llama-3.1-8B L10`
     + `mistralai/Mistral-7B-v0.1 L12`) distilled into one recipient-space vector per entity;
     donors are completely unloaded before serving.
  3. Natural cross-family consensus pruning (`min_agreement=0.50`) -> automatically keeps
     high-consensus entities (`376,162 / 429,451 = 87.6%`) and drops noisy low-agreement stubs
     with zero artificial count cap.
  4. R12 `q95` norm clipping + group-64 `int4` storage -> `1,088 B/entity` (`338 MB` disk,
     `390 MB` RAM for 376K entities, `+0` extra prompt tokens).
  5. Tiered case-sensitivity (`tiered_case=True` / `--tiered-case`) -> rescues lowercase user
     queries ("who was philibert orry?") while ignoring common-word prose ("the box", "new world").
  6. True 1-pass `InHookUncertaintyGate` (`gate="inhook_probe"`) -> runs inside the `L12`
     prefill hook (`~6.6 ms/prompt` vs. `~13.2 ms/prompt` for 2-pass gating) so known facts
     pass through untouched while rare entities receive grounded deltas in a single forward pass.

Run:
    # Fast zero-download CPU walkthrough of the full build + matching + 1-pass gate stack (~1s):
    uv run python examples/21_winning_recipe_longtail_pipeline.py --tiny-cpu

    # Live GPU demo pulling the published 376K flagship int4 sidecar + 1-pass gate from HF Hub:
    uv run python examples/21_winning_recipe_longtail_pipeline.py
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np

import platos_key as pk

FLAGSHIP_BANK_HUB_FILE = (
    "subject_banks/longtail_ens3_gemma4_12b_llama31_mistral7b_to_qwen25_3b_it_L12_teacherkl_int4.npz"
)
FLAGSHIP_GATE_HUB_FILE = "gates/qwen25_3b_it_L12_inhook_gate.npz"
DEFAULT_RECIPIENT = "Qwen/Qwen2.5-3B-Instruct"


def _print_cli_recipes() -> None:
    print("=== Turnkey CLI Recipes (v0.9.1 Winning Pipeline) ===")
    print("1. Offline distill your own multi-donor consensus-pruned int4 sidecar (add --jepa-refine for PG-1):")
    print(
        "   platos-key distill \\\n"
        "     --donor google/gemma-4-12B@22 --donor meta-llama/Llama-3.1-8B@10 \\\n"
        "     --donor mistralai/Mistral-7B-v0.1@12 \\\n"
        "     --recipient Qwen/Qwen2.5-3B-Instruct --chat \\\n"
        "     --subjects my_longtail_entities.txt --calibration-subjects calibration.txt \\\n"
        "     --jepa-refine notes.jsonl --jepa-objective teacher_kl \\\n"
        "     --min-agreement 0.50 --clip-quantile 0.95 --storage int4 \\\n"
        "     --out my_longtail_int4.npz --local-only\n"
    )
    print("2. Serve the published 356K v0.9.1 flagship sidecar + 1-pass gate via OpenAI-compatible HTTP:")
    print(
        "   platos-key serve \\\n"
        f"     --bank-hub-file {FLAGSHIP_BANK_HUB_FILE} \\\n"
        f"     --inhook-gate-hub-file {FLAGSHIP_GATE_HUB_FILE} \\\n"
        "     --tiered-case --port 8080\n"
    )


def _run_tiny_cpu() -> None:
    print("=== Demo 21 (--tiny-cpu): Complete v0.9.1 Winning Pipeline Walkthrough ===\n")
    rng = np.random.default_rng(42)
    d = 128

    # Simulate 3 diverse donor families producing recipient-space deltas for 5 entities:
    # - 4 true long-tail entities where all 3 donors agree (high pairwise cosine >= 0.85)
    # - 1 noisy/ambiguous stub where donors point in conflicting directions (agreement < 0.0)
    subjects = [
        "Philibert Orry",
        "Lillian Lawrence",
        "Time After Time",
        "The Box",
        "Noisy Stub Entity",
    ]
    aliases = {"Orry": "Philibert Orry"}

    shared = rng.standard_normal((len(subjects), d)).astype(np.float32)
    d1 = shared + 0.12 * rng.standard_normal((len(subjects), d)).astype(np.float32)
    d2 = shared + 0.12 * rng.standard_normal((len(subjects), d)).astype(np.float32)
    d3 = shared + 0.12 * rng.standard_normal((len(subjects), d)).astype(np.float32)
    # Inject strong cross-family disagreement on the last stub so min_agreement=0.50 prunes it
    d1[-1] = rng.standard_normal(d).astype(np.float32)
    d2[-1] = -d1[-1] + 0.05 * rng.standard_normal(d).astype(np.float32)
    d3[-1] = rng.standard_normal(d).astype(np.float32)

    banks = [
        pk.SubjectDeltaBank.from_deltas(
            subjects,
            deltas,
            recipient_model="synthetic/qwen25-3b-it",
            recipient_layer=12,
            donor_model=name,
            donor_layer=layer,
            storage="fp32",
        ).with_aliases(aliases)
        for name, layer, deltas in (
            ("google/gemma-4-12B", 22, d1),
            ("meta-llama/Llama-3.1-8B", 10, d2),
            ("mistralai/Mistral-7B-v0.1", 12, d3),
        )
    ]

    print("Step 1. Multi-donor merge + natural consensus pruning (min_agreement=0.50) + int4 packing:")
    merged = pk.SubjectDeltaBank.merge(
        banks,
        mode="norm_matched",
        min_agreement=0.50,
        storage="int4",
    )
    pruning = merged.metadata["consensus_pruning"]
    print(
        f"  Kept {pruning['kept_entities']}/{pruning['input_entities']} entities "
        f"(pruned {pruning['pruned_entities']}, mean_agree_kept={pruning['mean_agreement_kept']:.3f})"
    )
    assert "Philibert Orry" in merged and "Noisy Stub Entity" not in merged

    print("\nStep 2. Tiered case-sensitivity matcher (lowercase rescue + prose collision defense):")
    matcher = merged.build_matcher(tiered_case=True)
    stats = merged.entity_stats(matcher)
    print(
        f"  storage={stats['storage']} ({stats['bytes_per_entry']} B/entity) | "
        f"loaded={stats['loaded_entities']} | aliases={stats['aliases']}"
    )
    probes = [
        ("Tell me about philibert orry.", "Philibert Orry"),
        ("Who was lillian lawrence?", "Lillian Lawrence"),
        ("He carried the box into the room.", None),
        ("Time after time, she checked the clock.", None),
        ('Have you seen the 1979 film "Time After Time"?', "Time After Time"),
    ]
    for text, expected in probes:
        hits = [m.subject for m in matcher.find_all(text)]
        got = hits[0] if hits else None
        status = "OK" if got == expected else f"MISMATCH (expected {expected!r})"
        print(f"  [{status:2s}] {text!r:52s} -> {hits}")
        assert got == expected, f"Expected {expected!r} for {text!r}, got {got!r}"

    print("\nStep 3. True 1-pass InHookUncertaintyGate calibration & Hub-compatible artifact round-trip:")
    h_last = rng.standard_normal((40, d)).astype(np.float32)
    h_subj = rng.standard_normal((40, d)).astype(np.float32)
    # Synthetic linear relationship between hidden state and model confidence p1
    w_true = rng.standard_normal(d).astype(np.float32) / np.sqrt(d)
    y_p1 = np.clip(0.5 + 0.25 * (h_last @ w_true), 0.05, 0.98).astype(np.float32)
    gate = pk.InHookUncertaintyGate.fit(h_last, h_subj, y_p1, layer=12, ridge_lambda=10.0)
    with tempfile.TemporaryDirectory() as tmp:
        gate_path = gate.save(Path(tmp) / "inhook_gate.npz")
        assert pk.detect_artifact_type(gate_path) == "InHookUncertaintyGate"
        reloaded = pk.load_artifact(gate_path)
        assert isinstance(reloaded, pk.InHookUncertaintyGate)
        preds = reloaded.predict_p1(h_last[:4], h_subj[:4])
        print(f"  Saved & reloaded via load_artifact(): layer=L{reloaded.layer}, sample p1_hat={np.round(preds, 3).tolist()}")

    print()
    _print_cli_recipes()
    print("Done (--tiny-cpu walkthrough passed all assertions).")


def _run_live_gpu(args: argparse.Namespace) -> None:
    print("=== Demo 21: v0.9.1 Winning-Recipe 356K teacher_kl Sidecar + 1-Pass Gate (Live GPU) ===\n")

    t0 = time.perf_counter()
    if args.bank:
        print(f"Loading local flagship sidecar: {args.bank} ...")
        bank = pk.SubjectDeltaBank.load(args.bank)
    else:
        print(f"Pulling flagship sidecar from HF Hub: {args.hub_repo}/{args.bank_hub_file} ...")
        art = pk.from_hub(args.hub_repo, args.bank_hub_file, local_files_only=args.hub_local_only)
        if not isinstance(art, pk.SubjectDeltaBank):
            raise TypeError(f"Expected SubjectDeltaBank, got {type(art).__name__}")
        bank = art
    t_bank = time.perf_counter() - t0

    if args.inhook_gate:
        gate = pk.InHookUncertaintyGate.load(args.inhook_gate)
    else:
        print(f"Pulling 1-pass InHookUncertaintyGate from HF Hub: {args.hub_repo}/{args.gate_hub_file} ...")
        gart = pk.from_hub(args.hub_repo, args.gate_hub_file, local_files_only=args.hub_local_only)
        if not isinstance(gart, pk.InHookUncertaintyGate):
            raise TypeError(f"Expected InHookUncertaintyGate, got {type(gart).__name__}")
        gate = gart

    t_m0 = time.perf_counter()
    matcher = bank.build_matcher(tiered_case=True)
    t_match = time.perf_counter() - t_m0

    estats = bank.entity_stats(matcher)
    mstats = matcher.stats()
    cp = bank.metadata.get("consensus_pruning", {})
    print("\n=== Step 1. Flagship Bank Telemetry & Consensus Provenance ===")
    print(
        f"  Loaded {estats['loaded_entities']:,} entities in {t_bank:.1f}s | "
        f"storage={estats['storage']} ({estats['bytes_per_entry']} B/entity) | "
        f"RAM={estats['ram_mb']:.1f} MB | L{bank.recipient_layer}"
    )
    if cp:
        print(
            f"  Consensus pruning (donor_agree >= {cp.get('min_agreement')}): "
            f"kept {cp.get('kept_entities', 0):,}/{cp.get('input_entities', 0):,} "
            f"({100.0 * float(cp.get('kept_frac', 0.0)):.2f}%, mean_agree={cp.get('mean_agreement_kept', 0.0):.4f})"
        )
    print(
        f"  Tiered-case Aho-Corasick trie built in {t_match:.2f}s: "
        f"{mstats['case_insensitive_patterns']:,} lowercase-rescuable proper names, "
        f"{mstats['case_sensitive_patterns']:,} exact-case protected titles"
    )

    print("\n=== Step 2. Everyday Prose Collision Defense vs. Lowercase Rescue (--tiered-case) ===")
    for text in [
        "He put the box on the kitchen table.",
        "She felt like she had stepped into a new world.",
        "Time after time, the sensor reported normal readings.",
        "Who was philibert orry?",
        "Briefly describe lillian lawrence in two sentences.",
    ]:
        hits = [m.subject for m in matcher.find_all(text)]
        print(f"  {text!r:56s} -> matched={hits}")

    model_id = args.model or bank.recipient_model or DEFAULT_RECIPIENT
    recip = pk.HFModelAdapter(
        model_id,
        chat_mode=True,
        system_prompt="You are a knowledgeable, concise assistant.",
        local_files_only=args.local_only,
    )
    try:
        print("\n=== Step 3. Live Ultra-Rare Long-Tail Biographies (Title-Case & Lowercase Rescue) ===")
        bio_prompts = [
            "Briefly describe Philibert Orry in 2 to 3 sentences.",
            "Briefly describe Lillian Lawrence in 2 to 3 sentences.",
            "Briefly describe lillian lawrence in 2 to 3 sentences.",
            "Briefly describe Time After Time in 2 to 3 sentences.",
        ]
        for prompt in bio_prompts:
            r = bank.serve_prompts(
                recip,
                [prompt],
                matcher=matcher,
                max_new_tokens=96,
                alpha=0.80,
                gate="nll_or_refusal",
                confidence_threshold=0.35,
                mention_policy="all",
            )[0]
            print(f"Prompt:  {prompt}")
            print(f"Matched: {r.subject!r} | injected={r.injected}")
            print(f"Before:  {r.before}")
            print(f"After:   {r.after}\n")

        print("=== Step 4. True 1-Pass InHookUncertaintyGate vs. 2-Pass Power Gating (Speed & Output) ===")
        recip.system_prompt = (
            "You are a concise factual assistant. Answer with only the missing name, place, or short phrase."
        )
        qa_prompts = [
            "What is the capital of France?",
            "What was Philibert Orry's occupation?",
            "What was Lillian Lawrence's occupation?",
            "What genre is the 1979 film Time After Time?",
            "What was lillian lawrence's occupation?",
        ]
        blank_subjs = [""] * len(qa_prompts)
        # Warm up GPU kernels so latency numbers reflect steady-state serving
        _ = recip.run_batch(qa_prompts[:1], [""], max_new_tokens=4, position="last")

        t_u0 = time.perf_counter()
        base_runs = recip.run_batch(qa_prompts, blank_subjs, max_new_tokens=16, position="last")
        ms_base = 1000.0 * (time.perf_counter() - t_u0) / len(qa_prompts)

        t_1p0 = time.perf_counter()
        res_1p = bank.serve_prompts(
            recip,
            qa_prompts,
            matcher=matcher,
            max_new_tokens=16,
            alpha=0.90,
            gate="inhook_probe",
            inhook_gate=gate,
            alpha_schedule="power",
            alpha_gamma=0.5,
        )
        ms_1p = 1000.0 * (time.perf_counter() - t_1p0) / len(qa_prompts)

        t_2p0 = time.perf_counter()
        res_2p = bank.serve_prompts(
            recip,
            qa_prompts,
            matcher=matcher,
            max_new_tokens=16,
            alpha=0.90,
            gate="first_token_prob",
            alpha_schedule="power",
            alpha_gamma=0.5,
        )
        ms_2p = 1000.0 * (time.perf_counter() - t_2p0) / len(qa_prompts)

        print(
            f"  Latency: unsteered={ms_base:.1f} ms/p | "
            f"1-pass inhook_probe={ms_1p:.1f} ms/p | 2-pass power={ms_2p:.1f} ms/p "
            f"({ms_2p / max(ms_1p, 1e-6):.2f}x speedup over 2-pass)"
        )
        for prompt, b_run, r1, r2 in zip(qa_prompts, base_runs, res_1p, res_2p, strict=True):
            print(f"  Q: {prompt}")
            print(
                f"     unsteered: {b_run.text.strip()!r}\n"
                f"     1-pass:    {r1.after!r}  (matched={r1.subject!r}, p1_hat={r1.first_token_prob:.2f}, alpha={r1.alpha:.2f})\n"
                f"     2-pass:    {r2.after!r}  (p1={r2.first_token_prob:.2f}, alpha={r2.alpha:.2f})"
            )
        print()
        _print_cli_recipes()
    finally:
        recip.unload()


def main() -> None:
    p = argparse.ArgumentParser(
        description="Demo 21: Complete v0.9.1 winning-recipe long-tail sidecar + 1-pass gate pipeline"
    )
    p.add_argument("--tiny-cpu", action="store_true", help="Run fast zero-download CPU walkthrough (~1s)")
    p.add_argument("--bank", default=None, help="Optional local SubjectDeltaBank .npz override")
    p.add_argument("--inhook-gate", default=None, help="Optional local InHookUncertaintyGate .npz override")
    p.add_argument("--hub-repo", default=pk.DEFAULT_HUB_REPO)
    p.add_argument("--bank-hub-file", default=FLAGSHIP_BANK_HUB_FILE)
    p.add_argument("--gate-hub-file", default=FLAGSHIP_GATE_HUB_FILE)
    p.add_argument("--model", default=None, help="Optional recipient HF model ID override")
    p.add_argument("--local-only", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--hub-local-only", action="store_true", help="Only read Hub artifacts from local cache")
    args = p.parse_args()

    if args.tiny_cpu:
        _run_tiny_cpu()
    else:
        _run_live_gpu(args)


if __name__ == "__main__":
    main()
