"""Plato's Key — Interactive ZeroGPU Gradio Space.

Compares frozen Qwen/Qwen2.5-3B-Instruct side-by-side with the pre-built
355,888-entity int4 long-tail SubjectDeltaBank (+0 prompt tokens, 0 weights
modified, 0 donor models loaded at serving time).
"""

from __future__ import annotations

import os
import time
from typing import Any

# On Hugging Face ZeroGPU Spaces, `spaces` must be imported before torch CUDA init.
try:
    import spaces  # type: ignore[import-not-found]

    _HAS_SPACES = True
except Exception:
    _HAS_SPACES = False

import gradio as gr
import torch

import platos_key as pk
from presets import (
    BANK_FILE,
    BIO_SYSTEM,
    DARK_MEMORY_PRESETS,
    GATE_FILE,
    HUB_REPO,
    MODE_BIO,
    MODE_QA,
    MODEL_ID,
    QA_SYSTEM,
    SAFETY_CONTROL_PRESETS,
    format_lookup_result,
    format_telemetry,
    is_bio_mode,
)

# Load CPU-only sidecar artifacts once at startup (~3s, ~370 MB RAM).
print("[platos-key-demo] Loading 356K int4 entity sidecar + 1-pass gate from HF Hub...")
_t0 = time.perf_counter()
BANK = pk.from_hub(HUB_REPO, BANK_FILE)
assert isinstance(BANK, pk.SubjectDeltaBank)
INHOOK_GATE = pk.from_hub(HUB_REPO, GATE_FILE)
assert isinstance(INHOOK_GATE, pk.InHookUncertaintyGate)
MATCHER_TIERED = BANK.build_matcher(tiered_case=True)
MATCHER_EXACT = BANK.build_matcher(case_sensitive=True)
BANK_STATS = BANK.entity_stats(MATCHER_TIERED)
print(
    f"[platos-key-demo] Loaded {BANK_STATS['loaded_entities']:,} entities "
    f"({BANK_STATS['ram_mb']:.1f} MB RAM) in {time.perf_counter() - _t0:.1f}s"
)

# Load frozen recipient weights onto CPU at startup so ZeroGPU workers never initialize CUDA
# in the parent process; moved to CUDA lazily inside the @spaces.GPU handler.
_MODEL_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
if _HAS_SPACES:
    # ZeroGPU hosts H200 / A10G (native bf16)
    _MODEL_DTYPE = torch.bfloat16

print(f"[platos-key-demo] Preloading {MODEL_ID} weights on CPU ({_MODEL_DTYPE})...")
RECIPIENT = pk.HFModelAdapter(
    MODEL_ID,
    device="cpu",
    dtype=_MODEL_DTYPE if (_HAS_SPACES or torch.cuda.is_available()) else torch.float32,
    chat_mode=True,
    system_prompt=BIO_SYSTEM,
)
print("[platos-key-demo] Ready.")


def _gpu_decorator(fn: Any) -> Any:
    if _HAS_SPACES:
        return spaces.GPU(duration=60)(fn)
    return fn


def _ensure_device() -> torch.device:
    target = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if RECIPIENT.device != target:
        RECIPIENT.model.to(target)
        RECIPIENT.device = target
    return target


@_gpu_decorator
def compare_outputs(
    prompt: str,
    mode: str,
    alpha: float,
    max_new_tokens: int,
    tiered_case: bool,
) -> tuple[str, str, str]:
    prompt = (prompt or "").strip()
    if not prompt:
        return "Enter a prompt above.", "Enter a prompt above.", ""

    _ensure_device()
    matcher = MATCHER_TIERED if tiered_case else MATCHER_EXACT

    t_scan0 = time.perf_counter()
    matches = matcher.find_all(prompt)
    scan_ms = 1000.0 * (time.perf_counter() - t_scan0)

    is_bio = is_bio_mode(mode)
    RECIPIENT.system_prompt = BIO_SYSTEM if is_bio else QA_SYSTEM

    t_run0 = time.perf_counter()
    if is_bio:
        res = BANK.serve_prompts(
            RECIPIENT,
            [prompt],
            matcher=matcher,
            max_new_tokens=int(max_new_tokens),
            alpha=float(alpha),
            gate="nll_or_refusal",
            confidence_threshold=0.35,
            mention_policy="all",
            return_before=True,
        )[0]
        gate_label = "nll_or_refusal"
    else:
        res = BANK.serve_prompts(
            RECIPIENT,
            [prompt],
            matcher=matcher,
            max_new_tokens=int(min(max_new_tokens, 48)),
            alpha=float(alpha),
            alpha_schedule="power",
            alpha_gamma=0.5,
            gate="inhook_probe",
            inhook_gate=INHOOK_GATE,
            mention_policy="all",
            return_before=True,
        )[0]
        gate_label = "1-pass InHookUncertaintyGate"
    elapsed_ms = 1000.0 * (time.perf_counter() - t_run0)

    telemetry = format_telemetry(
        matched_subjects=[m.subject for m in matches],
        scan_ms=scan_ms,
        gate_label=gate_label,
        injected=res.injected,
        alpha=res.alpha,
        elapsed_ms=elapsed_ms,
    )
    return res.before, res.after, telemetry


def lookup_entity(query: str) -> str:
    q = (query or "").strip()
    hits = [m.subject for m in MATCHER_TIERED.find_all(q)] if q else []
    return format_lookup_result(q, q in BANK, hits, BANK_STATS["loaded_entities"])


CUSTOM_CSS = """
.hero-banner {
    background: linear-gradient(135deg, #0b1020 0%, #0f1c2e 60%, #0c2224 100%);
    border: 1px solid #1e293b;
    border-radius: 14px;
    padding: 20px 24px;
    color: #f8fafc;
    margin-bottom: 12px;
}
.hero-banner h1 { margin: 0 0 6px 0; font-size: 1.75rem; color: #f8fafc; }
.hero-banner p { margin: 0 0 12px 0; color: #cbd5e1; font-size: 0.98rem; }
.pill-row { display: flex; flex-wrap: wrap; gap: 8px; }
.pill {
    background: #111c33;
    border: 1px solid #334155;
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 0.82rem;
    font-weight: 700;
    color: #7dd3fc;
}
.pill-green { border-color: #10b981; color: #6ee7b7; }
"""

with gr.Blocks(title="Plato's Key — Donor-Absent Entity Sidecar Demo", css=CUSTOM_CSS, theme=gr.themes.Soft()) as demo:
    gr.HTML(
        f"""
        <div class="hero-banner">
          <h1>🔑 Plato’s Key — Donor-Absent Entity Sidecar Demo</h1>
          <p>
            Frozen <b>Qwen/Qwen2.5-3B-Instruct</b> paired with a pre-built
            <b>{BANK_STATS['loaded_entities']:,}-entity</b> <code>int4</code> long-tail
            <code>SubjectDeltaBank</code> sidecar distilled offline from Gemma-4-12B, Llama-3.1-8B,
            and Mistral-7B. All donor models are completely unloaded at serving time.
          </p>
          <div class="pill-row">
            <span class="pill">{BANK_STATS['loaded_entities']:,} Entities</span>
            <span class="pill pill-green">321 MB int4</span>
            <span class="pill">+0 Prompt Tokens</span>
            <span class="pill">0 Weights Edited</span>
            <span class="pill pill-green">ARC/HellaSwag (7,809): +0.01% (1W/0L)</span>
          </div>
        </div>
        """
    )

    with gr.Row():
        prompt_in = gr.Textbox(
            label="Prompt",
            value=str(DARK_MEMORY_PRESETS[0][0]),
            placeholder="Ask about a rare entity (e.g., Jernej Kopitar, Ugonna Onyekwe, Hebbe Falls, Nigel Sheinwald)...",
            lines=2,
            scale=4,
        )
        mode_in = gr.Radio(
            label="Serving Mode",
            choices=[MODE_BIO, MODE_QA],
            value=MODE_BIO,
            scale=2,
        )

    with gr.Row():
        run_btn = gr.Button("Compare Before vs. After", variant="primary", scale=2)
        with gr.Accordion("Advanced Controls", open=False):
            alpha_in = gr.Slider(0.2, 1.2, value=0.80, step=0.05, label="Injection Strength (α)")
            max_tok_in = gr.Slider(16, 160, value=96, step=8, label="Max New Tokens")
            tiered_in = gr.Checkbox(value=True, label="Tiered Case Matching (--tiered-case: lowercase rescue + prose defense)")

    telemetry_out = gr.Markdown(
        "*Click **Compare Before vs. After** or pick any example below to run live inference.*"
    )

    with gr.Row():
        before_out = gr.Textbox(
            label="BEFORE · Base Qwen2.5-3B-Instruct (Unsteered)",
            lines=6,
            interactive=False,
        )
        after_out = gr.Textbox(
            label="AFTER · Qwen2.5-3B-Instruct + 356K Sidecar (+0 Prompt Tokens)",
            lines=6,
            interactive=False,
        )

    gr.Examples(
        label="Dark Memory Recovery Examples (Verified: Sidecar Fires & Recovers Ground Truth — Bio, Short QA & Lowercase Rescue)",
        examples=DARK_MEMORY_PRESETS,
        inputs=[prompt_in, mode_in, alpha_in, max_tok_in, tiered_in],
        outputs=[before_out, after_out, telemetry_out],
        fn=compare_outputs,
        cache_examples=False,
        examples_per_page=10,
    )

    gr.Examples(
        label="Safety Controls (Expected Identical Output — Sidecar Stays Silent on Common Facts & Ordinary Prose)",
        examples=SAFETY_CONTROL_PRESETS,
        inputs=[prompt_in, mode_in, alpha_in, max_tok_in, tiered_in],
        outputs=[before_out, after_out, telemetry_out],
        fn=compare_outputs,
        cache_examples=False,
        examples_per_page=10,
    )

    with gr.Accordion(f"Check if an entity is in the {BANK_STATS['loaded_entities']:,}-entity sidecar", open=False):
        with gr.Row():
            check_in = gr.Textbox(label="Entity Name", placeholder="e.g. Jernej Kopitar, Ugonna Onyekwe, Hebbe Falls, Slam Stewart")
            check_btn = gr.Button("Check Bank Coverage")
        check_out = gr.Markdown()
        check_btn.click(lookup_entity, inputs=check_in, outputs=check_out)
        check_in.submit(lookup_entity, inputs=check_in, outputs=check_out)

    gr.Markdown(
        "---\n"
        "📦 **Install locally:** `pip install platos-key-for-humans` · "
        "💻 **GitHub:** [StephenGenusa/platos-key-for-humans](https://github.com/StephenGenusa/platos-key-for-humans) · "
        "🤗 **Pre-built Sidecars:** [StephenGenusa/platos-key-maps](https://huggingface.co/datasets/StephenGenusa/platos-key-maps)"
    )

    run_btn.click(
        compare_outputs,
        inputs=[prompt_in, mode_in, alpha_in, max_tok_in, tiered_in],
        outputs=[before_out, after_out, telemetry_out],
    )
    prompt_in.submit(
        compare_outputs,
        inputs=[prompt_in, mode_in, alpha_in, max_tok_in, tiered_in],
        outputs=[before_out, after_out, telemetry_out],
    )

if __name__ == "__main__":
    demo.queue(max_size=16).launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
    )
