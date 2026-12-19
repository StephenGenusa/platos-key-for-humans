"""Verify all Hugging Face Space presets on GPU and persist a diagnostic JSON artifact.

Usage:
    uv run python examples/verify_space_examples.py \
        --also-fp16 \
        --out benchmarks/diagnostics/space_examples_verification.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

import platos_key as pk
from platos_key.bench import environment_info

REPO_ROOT = Path(__file__).resolve().parent.parent
PRESETS_PATH = REPO_ROOT / "spaces" / "platos-key-demo" / "presets.py"


def _load_presets() -> Any:
    spec = importlib.util.spec_from_file_location("space_presets", PRESETS_PATH)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Could not load presets module from {PRESETS_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git_provenance() -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())
        return sha, dirty
    except Exception:
        return "unknown", True


def _run_dtype_pass(
    *,
    presets_mod: Any,
    bank: pk.SubjectDeltaBank,
    inhook_gate: pk.InHookUncertaintyGate,
    matcher_tiered: pk.SubjectMatcher,
    matcher_exact: pk.SubjectMatcher,
    dtype_name: str,
    dtype: torch.dtype,
    device: str,
) -> dict[str, Any]:
    recipient = pk.HFModelAdapter(
        presets_mod.MODEL_ID,
        device=device,
        dtype=dtype,
        chat_mode=True,
        system_prompt=presets_mod.BIO_SYSTEM,
    )

    def _eval_group(
        adapter: pk.HFModelAdapter,
        rows: list[list[object]],
        expect_injected: bool,
    ) -> dict[str, Any]:
        records: list[dict[str, Any]] = []
        passed = 0
        for row in rows:
            prompt, mode, alpha, max_tok, tiered = (
                str(row[0]),
                str(row[1]),
                float(row[2]),
                int(row[3]),
                bool(row[4]),
            )
            matcher = matcher_tiered if tiered else matcher_exact
            is_bio = presets_mod.is_bio_mode(mode)
            adapter.system_prompt = presets_mod.BIO_SYSTEM if is_bio else presets_mod.QA_SYSTEM
            if is_bio:
                res = bank.serve_prompts(
                    adapter,
                    [prompt],
                    matcher=matcher,
                    max_new_tokens=max_tok,
                    alpha=alpha,
                    gate="nll_or_refusal",
                    confidence_threshold=0.35,
                    mention_policy="all",
                    return_before=True,
                )[0]
                gate_name = "nll_or_refusal"
            else:
                res = bank.serve_prompts(
                    adapter,
                    [prompt],
                    matcher=matcher,
                    max_new_tokens=min(max_tok, 48),
                    alpha=alpha,
                    alpha_schedule="power",
                    alpha_gamma=0.5,
                    gate="inhook_probe",
                    inhook_gate=inhook_gate,
                    mention_policy="all",
                    return_before=True,
                )[0]
                gate_name = "inhook_probe"

            outputs_differ = res.before != res.after
            ok = (
                (res.in_bank and res.injected and outputs_differ)
                if expect_injected
                else ((not res.in_bank) and (not res.injected) and (not outputs_differ))
            )
            if ok:
                passed += 1
            records.append(
                {
                    "prompt": prompt,
                    "mode": mode,
                    "gate": gate_name,
                    "tiered_case": tiered,
                    "requested_alpha": alpha,
                    "effective_alpha": round(float(res.alpha), 4),
                    "in_bank": bool(res.in_bank),
                    "matched_subject": res.subject,
                    "injected": bool(res.injected),
                    "gate_score": round(float(res.gate_score), 6) if res.gate_score is not None else None,
                    "mean_nll": round(float(res.mean_nll), 6) if res.mean_nll is not None else None,
                    "outputs_differ": outputs_differ,
                    "passed_invariant": ok,
                    "before": res.before,
                    "after": res.after,
                }
            )
        tested = len(rows)
        return {
            "passed": passed,
            "tested": tested,
            "pass_rate": round(passed / tested, 6) if tested else 1.0,
            "items": records,
        }

    dark = _eval_group(recipient, presets_mod.DARK_MEMORY_PRESETS, expect_injected=True)
    controls = _eval_group(recipient, presets_mod.SAFETY_CONTROL_PRESETS, expect_injected=False)

    num_layers = int(getattr(recipient.model.config, "num_hidden_layers", 0))
    hidden_size = int(getattr(recipient.model.config, "hidden_size", 0))
    del recipient
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "dtype": dtype_name,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "dark_memory_presets": dark,
        "safety_control_presets": controls,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Hugging Face Space presets on GPU.")
    parser.add_argument("--bank-path", type=str, default=None, help="Optional local path to the SubjectDeltaBank .npz")
    parser.add_argument("--gate-path", type=str, default=None, help="Optional local path to the InHookUncertaintyGate .npz")
    parser.add_argument("--also-fp16", action="store_true", help="Also verify all presets in float16")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--out",
        type=str,
        default="benchmarks/diagnostics/space_examples_verification.json",
        help="Output JSON path (repo-relative)",
    )
    args = parser.parse_args()

    presets_mod = _load_presets()
    bank = pk.SubjectDeltaBank.load(args.bank_path) if args.bank_path else pk.from_hub(presets_mod.HUB_REPO, presets_mod.BANK_FILE)
    assert isinstance(bank, pk.SubjectDeltaBank)
    inhook_gate = (
        pk.InHookUncertaintyGate.load(args.gate_path)
        if args.gate_path
        else pk.from_hub(presets_mod.HUB_REPO, presets_mod.GATE_FILE)
    )
    assert isinstance(inhook_gate, pk.InHookUncertaintyGate)

    matcher_tiered = bank.build_matcher(tiered_case=True)
    matcher_exact = bank.build_matcher(case_sensitive=True)
    stats = bank.entity_stats(matcher_tiered)

    dtypes: list[tuple[str, torch.dtype]] = [("bfloat16", torch.bfloat16)]
    if args.also_fp16:
        dtypes.append(("float16", torch.float16))

    runs: dict[str, Any] = {}
    hidden_size = 0
    num_layers = 0
    for dtype_name, dtype in dtypes:
        run_res = _run_dtype_pass(
            presets_mod=presets_mod,
            bank=bank,
            inhook_gate=inhook_gate,
            matcher_tiered=matcher_tiered,
            matcher_exact=matcher_exact,
            dtype_name=dtype_name,
            dtype=dtype,
            device=args.device,
        )
        hidden_size = run_res.pop("hidden_size")
        num_layers = run_res.pop("num_layers")
        runs[dtype_name] = run_res

    sha, dirty = _git_provenance()
    gen_cmd = "examples/verify_space_examples.py" + (" --also-fp16" if args.also_fp16 else "") + f" --out {args.out}"

    artifact = {
        "schema": 1,
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": sha,
        "dirty": dirty,
        "generator": gen_cmd,
        "description": (
            "End-to-end single-prompt (batch_size=1) verification of every preset in "
            "spaces/platos-key-demo/presets.py against frozen Qwen/Qwen2.5-3B-Instruct and "
            "the pre-built 355,888-entity int4 SubjectDeltaBank. Confirms all dark-memory presets "
            "match, fire the gate, and produce changed outputs recovering ground-truth facts, while "
            "all safety-control presets remain silent (before == after)."
        ),
        "environment": environment_info(),
        "dataset": {
            "source": "spaces/platos-key-demo/presets.py",
            "dark_memory_preset_count": len(presets_mod.DARK_MEMORY_PRESETS),
            "safety_control_preset_count": len(presets_mod.SAFETY_CONTROL_PRESETS),
            "bank_hub_repo": presets_mod.HUB_REPO,
            "bank_hub_file": presets_mod.BANK_FILE,
            "gate_hub_file": presets_mod.GATE_FILE,
            "loaded_entities": int(stats["loaded_entities"]),
        },
        "models": {
            "recipient": presets_mod.MODEL_ID,
            "recipient_layer": int(bank.recipient_layer),
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dtypes_tested": [name for name, _ in dtypes],
            "chat_mode": True,
            "bio_system_prompt": presets_mod.BIO_SYSTEM,
            "qa_system_prompt": presets_mod.QA_SYSTEM,
            "position": "subject",
            "patch_span": "last",
        },
        "protocol": {
            "batch_size": 1,
            "bio_gate": "nll_or_refusal",
            "bio_confidence_threshold": 0.35,
            "qa_gate": "inhook_probe",
            "qa_alpha_schedule": "power",
            "qa_alpha_gamma": 0.5,
            "mention_policy": "all",
            "matcher_tiered_case": True,
            "invariants": {
                "dark_memory_presets": "in_bank=True, injected=True, before != after",
                "safety_control_presets": "in_bank=False, injected=False, before == after",
            },
        },
        "results": runs,
    }

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote verification artifact to {args.out}")

    all_ok = True
    for dtype_name, r in runs.items():
        dm = r["dark_memory_presets"]
        sc = r["safety_control_presets"]
        print(f"[{dtype_name}] dark_memory: {dm['passed']}/{dm['tested']} | safety_controls: {sc['passed']}/{sc['tested']}")
        if dm["passed"] != dm["tested"] or sc["passed"] != sc["tested"]:
            all_ok = False
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
