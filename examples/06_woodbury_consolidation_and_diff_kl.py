"""Demo 6: Permanent donor-free weight consolidation (Woodbury null-space & Next-Token Diff KL).

Demonstrates:
  - Detecting Post-MLP-LayerNorm architectures (`detect_post_mlp_layernorm`, e.g., OLMo-2)
    where direct linear MLP writes should fall back to Next-Token Diff KL.
  - Closed-form Woodbury null-space weight solve (`solve_woodbury_nullspace_update`)
    showing background-key preservation alongside edit delivery.
  - Sequential layer-by-layer MLP `down_proj` consolidation (`consolidate_trajectory_woodbury`,
    `dry_run=True` vs. live update with zero runtime hooks afterward).
  - Cross-family / Post-MLP-LN fallback via `extract_next_token_diffs` and
    `apply_next_token_diff_kl` (`alpha=0.0` identity, `alpha=+1.0` transfer, `alpha=-1.0` inversion).

Run:
    uv run python examples/06_woodbury_consolidation_and_diff_kl.py --tiny-cpu
    uv run python examples/06_woodbury_consolidation_and_diff_kl.py --model Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np
import torch

import platos_key as pk


class _ToyMLPBlock(torch.nn.Module):
    def __init__(self, d_model: int, d_mlp: int, *, post_mlp_ln: bool = False) -> None:
        super().__init__()
        self.mlp = torch.nn.Module()
        self.mlp.up_proj = torch.nn.Linear(d_model, d_mlp, bias=False)
        self.mlp.down_proj = torch.nn.Linear(d_mlp, d_model, bias=False)
        if post_mlp_ln:
            self.post_feedforward_layernorm = torch.nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.mlp.down_proj(torch.relu(self.mlp.up_proj(x)))
        if hasattr(self, "post_feedforward_layernorm"):
            out = self.post_feedforward_layernorm(out)
        return x + out


class _ToyLM(torch.nn.Module):
    def __init__(self, vocab: int = 48, d_model: int = 20, d_mlp: int = 40, n_layers: int = 3) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, d_model)
        self.blocks = torch.nn.ModuleList([_ToyMLPBlock(d_model, d_mlp) for _ in range(n_layers)])
        self.head = torch.nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.emb(input_ids)
        for blk in self.blocks:
            h = blk(h)
        return SimpleNamespace(logits=self.head(h))


class _ToyTokenizer:
    def __call__(self, text: str, add_special_tokens: bool = True, return_tensors: str | None = None):
        words = text.split()
        ids = [1] if add_special_tokens else []
        for w in words:
            ids.append(2 + (sum(ord(c) * (idx + 1) for idx, c in enumerate(w)) % 44))
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}


def _make_toy_adapter(seed: int) -> pk.HFModelAdapter:
    torch.manual_seed(seed)
    model = _ToyLM()
    tok = _ToyTokenizer()
    adapter = pk.HFModelAdapter.__new__(pk.HFModelAdapter)
    adapter.model = model
    adapter.tokenizer = tok
    adapter.blocks = list(model.blocks)
    adapter.num_layers = len(model.blocks)
    adapter.hidden_size = 20
    adapter.device = torch.device("cpu")
    adapter.dtype = torch.float32
    adapter.chat_mode = False
    adapter.prompt_prefix = ""
    adapter.assistant_prefix = ""
    adapter.system_prompt = None
    adapter.model_id = f"toy_lm_{seed}"

    def _encode_span(prompt: str, subject: str):
        ids = tok(prompt, add_special_tokens=True)["input_ids"]
        words = prompt.split()
        pos = len(ids) - 1
        for i, w in enumerate(words):
            if subject.lower() in w.lower():
                pos = i + 1
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}, (pos, pos)

    def _run(prompt: str, subject: str, *, max_new_tokens: int = 0, extract_layers=None, **kwargs):
        enc, (_s0, pos) = _encode_span(prompt, subject)
        captured: dict[int, np.ndarray] = {}
        handles = []
        if extract_layers:
            for ly in extract_layers:
                def _hook(_m, _i, out, _ly=ly):
                    captured[_ly] = out[0, pos].detach().numpy().astype(np.float32)
                handles.append(adapter.blocks[ly - 1].register_forward_hook(_hook))
        try:
            with torch.inference_mode():
                model(enc["input_ids"])
        finally:
            for h in handles:
                h.remove()
        return SimpleNamespace(text="", keys=captured)

    adapter.encode_with_subject_span = _encode_span
    adapter.run = _run
    return adapter


def _run_tiny_cpu(seed: int) -> None:
    rng = np.random.default_rng(seed)

    print("=== 1. Post-MLP-LayerNorm Detector ===")
    pre_ln_model = _ToyLM()
    post_ln_model = torch.nn.Sequential(_ToyMLPBlock(20, 40, post_mlp_ln=True))
    print(f"  Standard Pre-LN model  : {pk.detect_post_mlp_layernorm(pre_ln_model)}")
    print(f"  OLMo-2 Post-MLP-LN     : {pk.detect_post_mlp_layernorm(post_ln_model)}")

    print("\n=== 2. Closed-Form Woodbury Null-Space Update ===")
    K_edit = rng.standard_normal((6, 40))
    R_delta = rng.standard_normal((6, 20))
    B_bg = rng.standard_normal((80, 40))
    dW = pk.solve_woodbury_nullspace_update(K_edit, R_delta, B_bg, bg_weight=5.0)
    edit_rms = float(np.sqrt(np.mean((K_edit @ dW.T) ** 2)))
    bg_rms = float(np.sqrt(np.mean((B_bg @ dW.T) ** 2)))
    print(f"  edit output RMS : {edit_rms:.4f}  vs  background drift RMS : {bg_rms:.4f}")

    print("\n=== 3. Sequential Trajectory Woodbury Consolidation (Donor-OFF) ===")
    adapter = _make_toy_adapter(seed)
    edit_prompts = [("capital of alpha is", "alpha"), ("capital of beta is", "beta")]
    bg_prompts = [(f"unrelated sentence number {i}", "number") for i in range(12)]
    targets_by_layer = {
        ly: np.stack(
            [adapter.run(p, s, extract_layers=[ly]).keys[ly] + rng.standard_normal(20) * 0.6 for p, s in edit_prompts]
        )
        for ly in (1, 2, 3)
    }

    err_before = float(
        np.linalg.norm(
            np.stack([adapter.run(p, s, extract_layers=[3]).keys[3] for p, s in edit_prompts])
            - targets_by_layer[3]
        )
    )
    rep = pk.consolidate_trajectory_woodbury(
        adapter,
        edit_prompts=edit_prompts,
        targets_by_layer=targets_by_layer,
        bg_prompts=bg_prompts,
        beta=0.8,
        bg_weight=1.0,
    )
    err_after = float(
        np.linalg.norm(
            np.stack([adapter.run(p, s, extract_layers=[3]).keys[3] for p, s in edit_prompts])
            - targets_by_layer[3]
        )
    )
    print(f"  layers updated          : {rep.layers_updated}")
    print(f"  layer-3 target gap norm : {err_before:.4f} -> {err_after:.4f} (donor OFF)")

    print("\n=== 4. Next-Token Diff KL Transfer (alpha=0, +1, -1) ===")
    donor_orig = _make_toy_adapter(seed + 1)
    donor_edit = _make_toy_adapter(seed + 1)
    texts = ["alpha beta gamma delta", "one two three four"]
    with torch.no_grad():
        ids0 = donor_orig.tokenizer(texts[0], add_special_tokens=True)["input_ids"]
        h = donor_orig.model.emb(torch.tensor([ids0], dtype=torch.long))
        for blk in donor_orig.model.blocks:
            h = blk(h)
        dir_last = h[0, -1] / h[0, -1].norm().clamp_min(1e-6)
        donor_edit.model.head.weight[5] += 4.0 * dir_last

    diffs = pk.extract_next_token_diffs(donor_orig, donor_edit, texts, top_k=8)
    inp0 = torch.tensor([diffs[0].input_ids], dtype=torch.long)

    s0 = _make_toy_adapter(seed + 2)
    s_pos = _make_toy_adapter(seed + 2)
    s_neg = _make_toy_adapter(seed + 2)
    with torch.inference_mode():
        lp_base = torch.log_softmax(s0.model(inp0).logits[0, -1], dim=-1)[5].item()
    pk.apply_next_token_diff_kl(s0.model, diffs, alpha=0.0, steps=5, lr=1e-2)
    pk.apply_next_token_diff_kl(s_pos.model, diffs, alpha=1.0, steps=15, lr=5e-2)
    pk.apply_next_token_diff_kl(s_neg.model, diffs, alpha=-1.0, steps=15, lr=5e-2)
    with torch.inference_mode():
        lp_zero = torch.log_softmax(s0.model(inp0).logits[0, -1], dim=-1)[5].item()
        lp_pos = torch.log_softmax(s_pos.model(inp0).logits[0, -1], dim=-1)[5].item()
        lp_neg = torch.log_softmax(s_neg.model(inp0).logits[0, -1], dim=-1)[5].item()
    print(f"  logp(tok 5): base={lp_base:.3f}  alpha=0:{lp_zero:.3f}  alpha=+1:{lp_pos:.3f}  alpha=-1:{lp_neg:.3f}")


def _run_live(model_id: str, local_only: bool) -> None:
    adapter = pk.HFModelAdapter(
        model_id, dtype=torch.bfloat16, neutral_prefix="auto", local_files_only=local_only
    )
    flagged, mods = pk.detect_post_mlp_layernorm(adapter.model)
    print(f"Model {model_id}: post_mlp_layernorm={flagged} ({mods})")
    edit_prompts = [("The capital city of France is", "France")]
    bg_prompts = [("The capital city of Japan is", "Japan"), ("The capital city of Italy is", "Italy")]
    ly = adapter.num_layers // 3
    target = adapter.run(*edit_prompts[0], max_new_tokens=0, extract_layers=[ly]).keys[ly][None, :]
    rep = pk.consolidate_trajectory_woodbury(
        adapter,
        edit_prompts=edit_prompts,
        targets_by_layer={ly: target},
        bg_prompts=bg_prompts,
        dry_run=True,
    )
    print(f"Dry-run Woodbury report at L{ly}: rel_update={rep.per_layer_rel_update}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Woodbury null-space consolidation and Next-Token Diff KL demo")
    parser.add_argument("--tiny-cpu", action="store_true")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    if args.tiny_cpu:
        _run_tiny_cpu(args.seed)
    else:
        _run_live(args.model, args.local_files_only)


if __name__ == "__main__":
    main()
