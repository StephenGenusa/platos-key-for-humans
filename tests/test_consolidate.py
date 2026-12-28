"""Unit tests for sequential Woodbury null-space weight consolidation and Next-Token Diff KL transfer."""

from __future__ import annotations

import numpy as np
import torch

from platos_key.consolidate import (
    ConsolidationReport,
    NextTokenDiffRecord,
    apply_next_token_diff_kl,
    consolidate_trajectory_woodbury,
    detect_post_mlp_layernorm,
    extract_next_token_diffs,
    solve_woodbury_nullspace_update,
)
from platos_key.model import HFModelAdapter


class _StandardBlock(torch.nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.input_layernorm = torch.nn.LayerNorm(d)
        self.post_attention_layernorm = torch.nn.LayerNorm(d)
        self.mlp = torch.nn.Module()
        self.mlp.up_proj = torch.nn.Linear(d, d_ff, bias=False)
        self.mlp.down_proj = torch.nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.mlp.down_proj(torch.nn.functional.gelu(self.mlp.up_proj(self.post_attention_layernorm(x))))
        return x + h


class _PostMlpLnBlock(_StandardBlock):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__(d, d_ff)
        self.post_feedforward_layernorm = torch.nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.mlp.down_proj(torch.nn.functional.gelu(self.mlp.up_proj(x)))
        return x + self.post_feedforward_layernorm(h)


class _ToyMLPModel(torch.nn.Module):
    def __init__(self, vocab: int = 32, d: int = 16, d_ff: int = 48, n_layers: int = 3, post_ln: bool = False) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(vocab, d)
        blk_cls = _PostMlpLnBlock if post_ln else _StandardBlock
        self.blocks = torch.nn.ModuleList([blk_cls(d, d_ff) for _ in range(n_layers)])
        self.head = torch.nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False, **_kwargs):
        h = self.emb(input_ids)
        for blk in self.blocks:
            h = blk(h)
        return type("Out", (), {"logits": self.head(h), "past_key_values": None})()


class _ToyTokenizer:
    def __init__(self) -> None:
        self.bos_token_id = 1
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.chat_template = None
        self._vocab: dict[str, int] = {}

    def __call__(self, text: str, *, add_special_tokens: bool = True, return_offsets_mapping: bool = False):
        words = text.split(" ")
        ids = [1] if add_special_tokens else []
        offsets = [(0, 0)] if add_special_tokens else []
        cur = 0
        for i, w in enumerate(words):
            if i > 0:
                cur += 1
            if w not in self._vocab:
                self._vocab[w] = 3 + (len(self._vocab) % 28)
            ids.append(self._vocab[w])
            offsets.append((cur, cur + len(w)))
            cur += len(w)
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


def _make_toy_adapter(post_ln: bool = False, seed: int = 0) -> HFModelAdapter:
    torch.manual_seed(seed)
    model = _ToyMLPModel(post_ln=post_ln)
    adapter = object.__new__(HFModelAdapter)
    adapter.model_id = "toy-mlp"
    adapter.gguf_file = None
    adapter.chat_mode = False
    adapter.system_prompt = None
    adapter.assistant_prefix = ""
    adapter.prompt_prefix = ""
    adapter.tokenizer = _ToyTokenizer()
    adapter.model = model
    adapter.blocks = model.blocks
    adapter.num_layers = len(model.blocks)
    adapter.orig_num_layers = adapter.num_layers
    adapter.base_hidden_size = 16
    adapter.hc_count = 1
    adapter.hidden_size = 16
    adapter.device = torch.device("cpu")
    adapter.dtype = torch.float32
    adapter._cache_kwarg = "past_key_values"
    return adapter


def test_woodbury_matches_dense_normal_equations_and_preserves_bg_nullspace() -> None:
    rng = np.random.default_rng(17)
    d_in, d_out = 96, 24
    n_edit, n_bg = 12, 60
    # Construct near-orthogonal edit vs background subspaces to verify null-space protection
    Q = np.linalg.qr(rng.standard_normal((d_in, d_in)))[0]
    K_edit = rng.standard_normal((n_edit, 20)) @ Q[:, :20].T  # (n_edit, d_in)
    B_bg = rng.standard_normal((n_bg, 60)) @ Q[:, 20:80].T  # (n_bg, d_in)
    R_delta = rng.standard_normal((n_edit, d_out)) * 2.0

    lam = 5.0
    mu = 0.25
    dW_woodbury = solve_woodbury_nullspace_update(K_edit, R_delta, B_bg, bg_weight=lam, ridge=mu)
    assert dW_woodbury.shape == (d_out, d_in)

    # Dense exact normal equations: dW = R_delta^T K_edit (K_edit^T K_edit + lam B_bg^T B_bg + mu I)^{-1}
    G = K_edit.T @ K_edit + lam * (B_bg.T @ B_bg) + mu * np.eye(d_in)
    dW_dense = np.linalg.solve(G, K_edit.T @ R_delta).T
    assert np.allclose(dW_woodbury, dW_dense, atol=1e-10)

    # Background drift must be tiny relative to edit achievement
    bg_drift = np.linalg.norm(B_bg @ dW_woodbury.T) / np.linalg.norm(B_bg)
    edit_effect = np.linalg.norm(K_edit @ dW_woodbury.T) / np.linalg.norm(K_edit)
    assert bg_drift < 0.05 * edit_effect


def test_detect_post_mlp_layernorm_flags_olmo2_style_blocks() -> None:
    std_model = _ToyMLPModel(post_ln=False)
    olmo_model = _ToyMLPModel(post_ln=True)

    has_std, names_std = detect_post_mlp_layernorm(std_model)
    has_olmo, names_olmo = detect_post_mlp_layernorm(olmo_model)
    assert has_std is False and names_std == []
    assert has_olmo is True and len(names_olmo) == 3


def test_consolidate_trajectory_woodbury_sequential_reduces_error_and_respects_dry_run() -> None:
    adapter = _make_toy_adapter(post_ln=False)
    edit_prompts = [("The capital of France is", "France"), ("The capital of Japan is", "Japan")]
    bg_prompts = [("Water boils at sea level", "Water"), ("Dogs are domestic animals", "Dogs")]

    # Build synthetic target residual shifts at layers 1, 2, 3
    rng = np.random.default_rng(4)
    targets_by_layer: dict[int, np.ndarray] = {}
    for l_idx in (1, 2, 3):
        base_vecs = np.stack(
            [adapter.run(p, s, max_new_tokens=0, extract_layers=[l_idx]).keys[l_idx] for p, s in edit_prompts],
            axis=0,
        )
        targets_by_layer[l_idx] = base_vecs + 0.5 * rng.standard_normal(base_vecs.shape)

    orig_w = [blk.mlp.down_proj.weight.detach().clone() for blk in adapter.blocks]

    # dry_run leaves weights bit-identical
    rep_dry = consolidate_trajectory_woodbury(
        adapter,
        edit_prompts=edit_prompts,
        targets_by_layer=targets_by_layer,
        bg_prompts=bg_prompts,
        beta=0.8,
        bg_weight=5.0,
        dry_run=True,
    )
    assert isinstance(rep_dry, ConsolidationReport)
    for blk, w0 in zip(adapter.blocks, orig_w):
        assert torch.equal(blk.mlp.down_proj.weight, w0)

    # Real sequential update reduces residual gap at final target layer
    err_before = np.linalg.norm(
        np.stack([adapter.run(p, s, max_new_tokens=0, extract_layers=[3]).keys[3] for p, s in edit_prompts], axis=0)
        - targets_by_layer[3]
    )
    rep = consolidate_trajectory_woodbury(
        adapter,
        edit_prompts=edit_prompts,
        targets_by_layer=targets_by_layer,
        bg_prompts=bg_prompts,
        beta=0.8,
        bg_weight=0.5,
        dry_run=False,
    )
    err_after = np.linalg.norm(
        np.stack([adapter.run(p, s, max_new_tokens=0, extract_layers=[3]).keys[3] for p, s in edit_prompts], axis=0)
        - targets_by_layer[3]
    )
    assert rep.layers_updated == [1, 2, 3]
    assert err_after < 0.7 * err_before


def test_next_token_diff_alpha_zero_identity_and_sign_inversion() -> None:
    orig_donor = _make_toy_adapter(seed=1)
    edited_donor = _make_toy_adapter(seed=1)
    texts = ["alpha beta gamma delta", "one two three four"]
    # Perturb edited donor's head aligned with the actual hidden state so token 5 strictly increases
    with torch.no_grad():
        ids0 = orig_donor.tokenizer(texts[0], add_special_tokens=True)["input_ids"]
        h = orig_donor.model.emb(torch.tensor([ids0], dtype=torch.long))
        for blk in orig_donor.model.blocks:
            h = blk(h)
        dir_last = h[0, -1] / h[0, -1].norm().clamp_min(1e-6)
        edited_donor.model.head.weight[5] += 4.0 * dir_last
    diffs = extract_next_token_diffs(orig_donor, edited_donor, texts, top_k=8)
    assert len(diffs) == 2
    assert isinstance(diffs[0], NextTokenDiffRecord)

    # alpha=0.0 must be an exact identity control (zero weight change)
    student_zero = _make_toy_adapter(seed=2)
    w_before = student_zero.model.head.weight.detach().clone()
    res_zero = apply_next_token_diff_kl(student_zero.model, diffs, alpha=0.0, steps=5, lr=1e-2)
    assert torch.allclose(student_zero.model.head.weight, w_before, atol=1e-7)
    assert res_zero["final_kl"] < 1e-6

    # alpha=+1.0 increases logp(token 5); alpha=-1.0 decreases logp(token 5)
    student_pos = _make_toy_adapter(seed=2)
    student_neg = _make_toy_adapter(seed=2)
    inp = torch.tensor([diffs[0].input_ids], dtype=torch.long)
    with torch.inference_mode():
        base_lp5 = torch.log_softmax(student_pos.model(inp).logits[0, -1], dim=-1)[5].item()

    apply_next_token_diff_kl(student_pos.model, diffs, alpha=1.0, steps=15, lr=5e-2)
    apply_next_token_diff_kl(student_neg.model, diffs, alpha=-1.0, steps=15, lr=5e-2)
    with torch.inference_mode():
        pos_lp5 = torch.log_softmax(student_pos.model(inp).logits[0, -1], dim=-1)[5].item()
        neg_lp5 = torch.log_softmax(student_neg.model(inp).logits[0, -1], dim=-1)[5].item()

    assert pos_lp5 > base_lp5 + 0.1
    assert neg_lp5 < base_lp5 - 0.1


def test_next_token_diff_kl_bf16_fp32_attention_guard() -> None:
    """Regression test: fp32_attention=True on a bfloat16 model must cast attention inputs/outputs cleanly."""

    class _BF16AttnToyLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(32, 16)
            self.self_attn = torch.nn.Linear(16, 16)
            self.head = torch.nn.Linear(16, 32, bias=False)

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            h = self.emb(input_ids)
            h = h + self.self_attn(h)
            return type("Out", (), {"logits": self.head(h)})()

    torch.manual_seed(7)
    model = _BF16AttnToyLM().to(torch.bfloat16)
    rec = NextTokenDiffRecord(
        text="toy",
        input_ids=[1, 2, 3, 4],
        token_indices=np.tile(np.arange(6, dtype=np.int64), (4, 1)),
        delta_logprobs=np.full((4, 6), 0.25, dtype=np.float32),
    )
    res = apply_next_token_diff_kl(model, [rec], alpha=1.0, steps=3, lr=1e-2, fp32_attention=True)
    assert res["final_kl"] < res["initial_kl"]
    # Attention parameters must be restored cleanly back to bfloat16 after training
    assert model.self_attn.weight.dtype == torch.bfloat16
