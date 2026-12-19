"""Demo 1: Attach a pre-built entity-memory sidecar from Hugging Face Hub (zero extraction).

Mirrors README Quickstart #1 and supports all 6 confirmed `int8` sidecars hosted on
`StephenGenusa/platos-key-maps` (`1B -> 7B`, across `Qwen2.5`, `Llama-3`, and `Mistral`):

  1. Open-ended biography (`nll_or_refusal` gating on `Francisco Silvela`)
  2. Single-pass multi-entity grounding (`mention_policy="all"` comparing two entities)
  3. Zero-shot cross-lingual grounding (English-built bank firing on a French prompt, R8)
  4. Confidence gating in action (`France` vs. `Yorkfield` under `alpha_schedule="power"`)
  5. Multi-turn 2-turn coreference (`Yorkfield` mentioned ONLY in Turn 1, pronoun in Turn 2)

Run:
    uv run python examples/01_hub_sidecar_quickstart.py --preset qwen-3b
    uv run python examples/01_hub_sidecar_quickstart.py --preset qwen-7b
    uv run python examples/01_hub_sidecar_quickstart.py --list-presets
"""

from __future__ import annotations

import argparse

import platos_key as pk

PRESETS: dict[str, dict[str, object]] = {
    "qwen-1.5b": {
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "hub_file": "subject_banks/mlama_ens2_llama31_mistral7b_to_qwen25_15b_it_L7_int8.npz",
        "chat": True,
        "alpha": 0.80,
    },
    "llama-1b": {
        "model": "meta-llama/Llama-3.2-1B-Instruct",
        "hub_file": "subject_banks/mlama_ens2_mistral7b_qwen14b_to_llama32_1b_it_L8_int8.npz",
        "chat": True,
        "alpha": 0.80,
    },
    "qwen-3b": {
        "model": "Qwen/Qwen2.5-3B-Instruct",
        "hub_file": "subject_banks/mlama_ens2_llama31_mistral7b_to_qwen25_3b_it_L12_int8.npz",
        "chat": True,
        "alpha": 0.80,
    },
    "qwen-7b": {
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "hub_file": "subject_banks/mlama_ens4_qwen4_gemma27b_llama31_mistral7b_to_qwen25_7b_it_L9_int8.npz",
        "chat": True,
        "alpha": 0.80,
    },
    "mistral-7b": {
        "model": "unsloth/mistral-7b-instruct-v0.3",
        "hub_file": "subject_banks/mlama_llama31_to_mistral7b_it_L11_int8.npz",
        "chat": True,
        "alpha": 1.10,
    },
    "qwen-7b-base": {
        "model": "Qwen/Qwen2.5-7B",
        "hub_file": "subject_banks/mlama_mistral7b_to_qwen25_7b_L8_int8.npz",
        "chat": False,
        "alpha": 0.75,
    },
}


def main() -> None:
    p = argparse.ArgumentParser(description="Demo 1: Pre-built Hugging Face Hub entity-memory sidecars")
    p.add_argument("--preset", choices=sorted(PRESETS), default="qwen-3b", help="Confirmed Hub sidecar preset")
    p.add_argument("--list-presets", action="store_true", help="Print all 6 Hub presets and exit")
    p.add_argument("--hub-repo", default=pk.DEFAULT_HUB_REPO)
    p.add_argument("--gguf-file", default=None, help="Optional .gguf filename if loading a GGUF repo")
    p.add_argument("--local-only", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    if args.list_presets:
        for name, spec in PRESETS.items():
            print(f"  {name:14s} -> {spec['model']}  ({spec['hub_file']})")
        return

    spec = PRESETS[args.preset]
    print(f"Loading Hub sidecar {args.hub_repo}/{spec['hub_file']} ...")
    bank = pk.from_hub(args.hub_repo, str(spec["hub_file"]))
    print(
        f"Loaded SubjectDeltaBank: {len(bank):,} entities, L{bank.recipient_layer}, "
        f"storage={bank.storage} ({bank.bytes_per_entry} B/entity)\n"
    )

    chat_mode = bool(spec["chat"])
    recip = pk.HFModelAdapter(
        str(spec["model"]),
        chat_mode=chat_mode,
        system_prompt="You are a knowledgeable, concise assistant." if chat_mode else None,
        prompt_prefix="" if chat_mode else pk.DEFAULT_COMPLETION_PREFIX,
        gguf_file=args.gguf_file,
        local_files_only=args.local_only,
    )
    try:
        if chat_mode:
            print("=== A. Open-Ended Bio, Multi-Entity ('all'), & Cross-Lingual (French, R8) ===")
            for prompt in [
                "Briefly describe Francisco Silvela in 2 to 3 sentences.",
                "Briefly compare Jernej Kopitar and Francisco Silvela.",
                "Décris brièvement Francisco Silvela en deux phrases.",
            ]:
                r = bank.serve_prompts(
                    recip,
                    [prompt],
                    max_new_tokens=96,
                    alpha=float(spec["alpha"]),
                    gate="nll_or_refusal",
                    confidence_threshold=0.35,
                    mention_policy="all",
                )[0]
                print(f"Prompt:  {prompt}")
                print(f"Matched: {r.subject!r} | injected={r.injected}")
                print(f"Before:  {r.before}")
                print(f"After:   {r.after}\n")

            print("=== B. Confidence Gating in Action (Banked Known vs. Rare, alpha_schedule='power') ===")
            recip.system_prompt = (
                "You are a concise factual assistant. Answer with only the missing name, place, or short phrase."
            )
            for prompt in [
                "Fill in the blank with the exact missing name, place, or word:\nThe capital of Japan is ___.",
                "Fill in the blank with the exact missing name, place, or word:\nNikolaus Dumba was born in ___.",
                "Fill in the blank with the exact missing name, place, or word:\nJohn Sheahan was born in ___.",
            ]:
                r = bank.serve_prompts(
                    recip,
                    [prompt],
                    max_new_tokens=20,
                    alpha=0.90,
                    alpha_schedule="power",
                    alpha_gamma=0.5,
                )[0]
                print(
                    f"  {r.subject:18s} | p1={r.first_token_prob:.2f} | alpha={r.alpha:.2f} | "
                    f"{r.before!r} --> {r.after!r}"
                )

            print("\n=== C. Multi-Turn Coreference (Entity ONLY in Turn 1) ===")
            svc = pk.SidecarService(
                recip,
                bank,
                config=pk.SidecarConfig(alpha=0.90, alpha_schedule="power", alpha_gamma=0.5, default_max_tokens=20),
            )
            for subj, t2 in [
                ("Yorkfield", "It is developed by ___."),
                ("Coronation Island", "It is located in ___."),
            ]:
                msgs = [
                    {"role": "system", "content": recip.system_prompt},
                    {"role": "user", "content": f"I'm looking up information about {subj}."},
                    {"role": "assistant", "content": "Sure, what would you like to know?"},
                    {
                        "role": "user",
                        "content": f"Fill in the blank with the exact missing name, place, or word:\n{t2}",
                    },
                ]
                before = svc.complete_chat(msgs, platos_key_overrides={"bypass_bank": True})
                after = svc.complete_chat(msgs)
                print(
                    f"  [{subj}] Before: {before['choices'][0]['message']['content']!r}  -->  "
                    f"After: {after['choices'][0]['message']['content']!r} "
                    f"(matched={after['platos_key']['matched_subjects']})"
                )
        else:
            print("=== Base Completion Mode (R7/R8) ===")
            for prompt in ["The capital of France is", "Yorkfield is developed by"]:
                r = bank.serve_prompts(recip, [prompt], max_new_tokens=12, alpha=float(spec["alpha"]))[0]
                print(f"  {prompt!r} -> before={r.before!r} | after={r.after!r} (injected={r.injected})")
    finally:
        recip.unload()


if __name__ == "__main__":
    main()
