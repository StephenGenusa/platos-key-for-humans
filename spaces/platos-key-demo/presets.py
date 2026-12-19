"""Shared constants, verified presets, and formatting helpers for the Plato's Key Space."""

from __future__ import annotations

from collections.abc import Sequence

HUB_REPO = "StephenGenusa/platos-key-maps"
BANK_FILE = "subject_banks/longtail_ens3_gemma4_12b_llama31_mistral7b_to_qwen25_3b_it_L12_teacherkl_int4.npz"
GATE_FILE = "gates/qwen25_3b_it_L12_inhook_gate.npz"
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

BIO_SYSTEM = "You are a knowledgeable, concise assistant."
QA_SYSTEM = "You are a concise factual assistant. Answer with only the missing name, place, or short phrase."

MODE_BIO = "Open-Ended Bio (nll_or_refusal gate)"
MODE_QA = "Short Factual QA (1-Pass InHook Gate)"

# Every dark-memory preset is verified on Qwen/Qwen2.5-3B-Instruct (local bf16/fp16 AND live
# ZeroGPU) to trigger the sidecar, change the answer, and recover ground-truth facts.
DARK_MEMORY_PRESETS: list[list[object]] = [
    ["Briefly describe Lillian Lawrence in 2 to 3 sentences.", MODE_BIO, 0.80, 96, True],
    ["Briefly describe Ugonna Onyekwe in 2 to 3 sentences.", MODE_BIO, 0.80, 96, True],
    ["Briefly describe Rick Ley in 2 to 3 sentences.", MODE_BIO, 0.80, 96, True],
    ["What is Nigel Sheinwald's occupation?", MODE_QA, 0.90, 32, True],
    ["In what country is Hebbe Falls?", MODE_QA, 0.90, 32, True],
    ["What sport does Ugonna Onyekwe play?", MODE_QA, 0.90, 32, True],
    ["What genre is slam stewart?", MODE_QA, 0.90, 32, True],
]

# Intentional no-op controls: common head facts and ordinary prose are excluded from the bank
# so BEFORE and AFTER stay identical.
SAFETY_CONTROL_PRESETS: list[list[object]] = [
    ["What is the capital of France?", MODE_QA, 0.90, 32, True],
    ["He put the box on the kitchen table. Where is the box?", MODE_QA, 0.90, 32, True],
]


def is_bio_mode(mode: str) -> bool:
    """Return True when the selected serving mode uses open-ended bio gating."""
    return mode.startswith("Open-Ended Bio")


def format_telemetry(
    *,
    matched_subjects: Sequence[str],
    scan_ms: float,
    gate_label: str,
    injected: bool,
    alpha: float,
    elapsed_ms: float,
) -> str:
    """Format the one-line telemetry markdown displayed under the A/B comparison."""
    unique_names = list(dict.fromkeys(matched_subjects))
    matched_names = ", ".join(unique_names) if unique_names else "None (sidecar silent)"
    fired_badge = (
        f"FIRED (α={alpha:.2f})"
        if injected
        else ("SKIPPED (model confident)" if unique_names else "SILENT (no banked entity)")
    )
    return (
        f"**Matched Entity:** `{matched_names}`  |  "
        f"**Trie Scan:** `{scan_ms:.3f} ms`  |  "
        f"**Gate ({gate_label}):** `{fired_badge}`  |  "
        f"**Extra Prompt Tokens:** `+0`  |  "
        f"**Donors Loaded:** `0`  |  "
        f"**Total A/B Time:** `{elapsed_ms:.0f} ms`"
    )


def format_lookup_result(
    query: str,
    in_bank: bool,
    matched_subjects: Sequence[str],
    bank_entity_count: int,
) -> str:
    """Format the coverage checker response for a queried entity name."""
    q = (query or "").strip()
    if not q:
        return "Type any entity name (e.g. `Lillian Lawrence`, `Ugonna Onyekwe`, or `Hebbe Falls`) to check coverage."
    if in_bank:
        return f"✅ **`{q}`** is in the `{bank_entity_count:,}`-entity long-tail sidecar!"
    if matched_subjects:
        return f"✅ Matched **`{matched_subjects[0]}`** via `--tiered-case`!"
    return (
        f"⚪ **`{q}`** is not in this long-tail (`8–20` views/day) bank — "
        "common/head entities are intentionally excluded so everyday prompts pass untouched."
    )
