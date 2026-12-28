"""Closed-form sequential null-space weight consolidation and Next-Token Diff transfer."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray

from platos_key.model import HFModelAdapter, resolve_block_sublayer

FloatArray = NDArray[np.float64]

_POST_MLP_LN_ATTRS: tuple[str, ...] = (
    "post_feedforward_layernorm",
    "post_mlp_layernorm",
    "post_ffn_layernorm",
    "ffn_norm_post",
)


def detect_post_mlp_layernorm(model: torch.nn.Module) -> tuple[bool, list[str]]:
    """Detect blocks that normalize MLP outputs before residual addition (e.g. OLMo-2 / Gemma-2).

    Direct linear writes into ``mlp.down_proj`` have reduced effective ``R^2`` on
    Post-MLP-LayerNorm architectures; prefer Next-Token Diff transfer when detected.
    """
    flagged: list[str] = []
    for name, mod in model.named_modules():
        for attr in _POST_MLP_LN_ATTRS:
            sub = getattr(mod, attr, None)
            if isinstance(sub, torch.nn.Module):
                flagged.append(f"{name}.{attr}" if name else attr)
                break
    return bool(flagged), flagged


def _resolve_down_proj(block: torch.nn.Module) -> torch.nn.Linear:
    mlp = resolve_block_sublayer(block, "ffn_out")
    for attr in ("down_proj", "w2", "c_proj", "fc2", "dense_4h_to_h", "out_proj"):
        proj = getattr(mlp, attr, None)
        if isinstance(proj, torch.nn.Linear):
            return proj
    raise AttributeError(
        f"Could not locate MLP down-projection Linear layer on {type(mlp).__name__}"
    )


def solve_woodbury_nullspace_update(
    K_edit: ArrayLike,
    R_delta: ArrayLike,
    B_bg: ArrayLike | None = None,
    *,
    bg_weight: float = 2.0,
    ridge: float | None = None,
) -> FloatArray:
    """Solve exact closed-form null-space-constrained MLP update via the Woodbury identity.

    Minimizes ``||K_edit @ dW^T - R_delta||_F^2 + bg_weight * ||B_bg @ dW^T||_F^2 + ridge * ||dW||_F^2``
    solving only an ``(n_edit + n_bg) x (n_edit + n_bg)`` float64 linear system regardless
    of MLP intermediate width ``d_in``.

    Args:
        K_edit: Edit MLP input keys of shape ``(n_edit, d_in)``.
        R_delta: Target residual deltas of shape ``(n_edit, d_out)``.
        B_bg: Optional background MLP input keys of shape ``(n_bg, d_in)``.
        bg_weight: Non-negative penalty ``lambda`` protecting background keys.
        ridge: Positive L2 floor ``mu`` (defaults to ``0.05 * mean(diag(K^T K / n))``).

    Returns:
        Weight update ``dW`` of shape ``(d_out, d_in)`` in float64.
    """
    K = np.asarray(K_edit, dtype=np.float64)
    R = np.asarray(R_delta, dtype=np.float64)
    if K.ndim != 2 or R.ndim != 2:
        raise ValueError(f"K_edit and R_delta must be 2D, got {K.shape} and {R.shape}")
    if K.shape[0] != R.shape[0] or K.shape[0] < 1:
        raise ValueError(f"Row mismatch between K_edit ({K.shape[0]}) and R_delta ({R.shape[0]})")
    if float(bg_weight) < 0.0:
        raise ValueError(f"bg_weight must be non-negative, got {bg_weight}")

    if B_bg is not None and float(bg_weight) > 0.0:
        B = np.asarray(B_bg, dtype=np.float64)
        if B.ndim != 2 or B.shape[1] != K.shape[1]:
            raise ValueError(f"B_bg must have shape (n_bg, {K.shape[1]}), got {B.shape}")
        A = np.vstack([K, np.sqrt(float(bg_weight)) * B])
    else:
        A = K

    if ridge is None:
        mean_energy = float(np.sum(K * K) / max(1, K.size))
        mu = max(0.05 * mean_energy * K.shape[0], 1e-6)
    else:
        mu = float(ridge)
        if mu <= 0.0:
            raise ValueError(f"ridge must be positive, got {ridge}")

    # Woodbury: (A^T A + mu I)^{-1} K^T = (1/mu) [K^T - A^T (mu I + A A^T)^{-1} (A K^T)]
    m = A.shape[0]
    gram = A @ A.T + mu * np.eye(m, dtype=np.float64)
    rhs = A @ K.T  # (m, n_edit)
    solved = np.linalg.solve(gram, rhs)  # (m, n_edit)
    inv_kt = (K.T - A.T @ solved) / mu  # (d_in, n_edit)
    dW = R.T @ inv_kt.T  # (d_out, d_in)
    return dW.astype(np.float64)


@dataclass
class ConsolidationReport:
    """Summary of sequential Woodbury weight consolidation."""

    layers_updated: list[int]
    per_layer_rel_update: dict[int, float]
    per_layer_gap_norm: dict[int, float]
    post_mlp_layernorm_detected: bool
    post_mlp_layernorm_modules: list[str]
    dry_run: bool
    metadata: dict[str, Any] = field(default_factory=dict)


@torch.inference_mode()
def _extract_down_proj_keys_and_resid(
    adapter: HFModelAdapter,
    prompts_and_subjects: Sequence[tuple[str, str]],
    layer_idx: int,
) -> tuple[FloatArray, FloatArray]:
    """Capture both ``down_proj`` input keys and block residual outputs at each subject's last token."""
    block = adapter.blocks[layer_idx - 1]
    down_proj = _resolve_down_proj(block)
    keys_list: list[FloatArray] = []
    resid_list: list[FloatArray] = []

    for prompt, subject in prompts_and_subjects:
        enc, (_st, pos) = adapter.encode_with_subject_span(prompt, subject)
        cap_k: list[FloatArray] = []
        cap_h: list[FloatArray] = []

        def _pre_hook(_mod: torch.nn.Module, inp: Any) -> None:
            x = inp[0] if isinstance(inp, tuple) else inp
            cap_k.append(x[0, pos].detach().to(torch.float64).cpu().numpy())

        def _post_hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            cap_h.append(h[0, pos].detach().to(torch.float64).cpu().numpy())

        h1 = down_proj.register_forward_pre_hook(_pre_hook)
        h2 = block.register_forward_hook(_post_hook)
        try:
            adapter.model(**enc, use_cache=False)
        finally:
            h1.remove()
            h2.remove()

        keys_list.append(cap_k[0])
        resid_list.append(cap_h[0])

    return np.stack(keys_list, axis=0), np.stack(resid_list, axis=0)


def consolidate_trajectory_woodbury(
    adapter: HFModelAdapter,
    *,
    edit_prompts: Sequence[tuple[str, str]],
    targets_by_layer: Mapping[int, ArrayLike],
    bg_prompts: Sequence[tuple[str, str]] | None = None,
    bg_keys_by_layer: Mapping[int, ArrayLike] | None = None,
    beta: float = 0.8,
    bg_weight: float = 2.0,
    ridge: float | None = None,
    dry_run: bool = False,
) -> ConsolidationReport:
    """Sequentially imprint aligned donor trajectory targets into recipient MLP ``down_proj`` weights.

    Processes layers in ascending order and re-extracts both edit keys and current
    residual states after each layer's ``dW`` update so downstream keys reflect
    earlier weight edits.
    """
    if not (0.0 < float(beta) <= 1.0):
        raise ValueError(f"beta must be in (0, 1], got {beta}")
    if not targets_by_layer:
        raise ValueError("targets_by_layer must be non-empty.")

    has_post_ln, post_ln_mods = detect_post_mlp_layernorm(adapter.model)
    if has_post_ln:
        warnings.warn(
            f"Detected Post-MLP LayerNorm modules ({post_ln_mods[:3]}...); direct MLP down_proj "
            "consolidation may have reduced transfer fidelity. Consider apply_next_token_diff_kl().",
            UserWarning,
            stacklevel=2,
        )

    layers = sorted(int(l) for l in targets_by_layer.keys())
    rel_updates: dict[int, float] = {}
    gap_norms: dict[int, float] = {}

    for l_idx in layers:
        K_edit, H_curr = _extract_down_proj_keys_and_resid(adapter, edit_prompts, l_idx)
        H_tgt = np.asarray(targets_by_layer[l_idx], dtype=np.float64)
        if H_tgt.shape != H_curr.shape:
            raise ValueError(f"Layer {l_idx} target shape {H_tgt.shape} != residual shape {H_curr.shape}")

        R_delta = float(beta) * (H_tgt - H_curr)
        gap_norms[l_idx] = float(np.linalg.norm(H_tgt - H_curr))

        B_bg: FloatArray | None = None
        if bg_keys_by_layer is not None and l_idx in bg_keys_by_layer:
            B_bg = np.asarray(bg_keys_by_layer[l_idx], dtype=np.float64)
        elif bg_prompts:
            B_bg, _ = _extract_down_proj_keys_and_resid(adapter, bg_prompts, l_idx)

        dW = solve_woodbury_nullspace_update(
            K_edit, R_delta, B_bg, bg_weight=bg_weight, ridge=ridge
        )
        down_proj = _resolve_down_proj(adapter.blocks[l_idx - 1])
        w_norm = float(torch.linalg.norm(down_proj.weight.detach().float()).item())
        rel_updates[l_idx] = float(np.linalg.norm(dW) / max(w_norm, 1e-12))

        if not dry_run:
            with torch.no_grad():
                delta_t = torch.as_tensor(dW, device=down_proj.weight.device, dtype=down_proj.weight.dtype)
                down_proj.weight.add_(delta_t)

    return ConsolidationReport(
        layers_updated=layers,
        per_layer_rel_update=rel_updates,
        per_layer_gap_norm=gap_norms,
        post_mlp_layernorm_detected=has_post_ln,
        post_mlp_layernorm_modules=post_ln_mods,
        dry_run=dry_run,
        metadata={"beta": float(beta), "bg_weight": float(bg_weight), "n_edit": len(edit_prompts)},
    )


@dataclass(frozen=True)
class NextTokenDiffRecord:
    """Compact top-K next-token log-probability shift ``log p_edited - log p_orig`` for one sequence."""

    text: str
    input_ids: list[int]
    token_indices: NDArray[np.int64]  # shape (seq_len, k_union)
    delta_logprobs: NDArray[np.float32]  # shape (seq_len, k_union)


@torch.inference_mode()
def extract_next_token_diffs(
    orig_adapter: HFModelAdapter,
    edited_adapter: HFModelAdapter,
    texts: Sequence[str],
    *,
    top_k: int = 20,
) -> list[NextTokenDiffRecord]:
    """Record union top-K ``log p_edited - log p_orig`` shifts over plain texts."""
    if int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    records: list[NextTokenDiffRecord] = []
    for text in texts:
        formatted = orig_adapter.format_prompt(text)
        add_sp = orig_adapter._add_special_tokens_for_formatted(formatted)
        ids = [int(x) for x in orig_adapter.tokenizer(formatted, add_special_tokens=add_sp)["input_ids"]]
        inp_orig = torch.tensor([ids], device=orig_adapter.device, dtype=torch.long)
        inp_edit = torch.tensor([ids], device=edited_adapter.device, dtype=torch.long)

        lp_orig = torch.log_softmax(orig_adapter.model(inp_orig, use_cache=False).logits[0].float(), dim=-1).cpu()
        lp_edit = torch.log_softmax(edited_adapter.model(inp_edit, use_cache=False).logits[0].float(), dim=-1).cpu()
        vocab = lp_orig.shape[-1]
        k = min(int(top_k), vocab)

        seq_len = lp_orig.shape[0]
        idx_rows: list[NDArray[np.int64]] = []
        diff_rows: list[NDArray[np.float32]] = []
        max_union = min(2 * k, vocab)
        for t in range(seq_len):
            top_o = torch.topk(lp_orig[t], k).indices.tolist()
            top_e = torch.topk(lp_edit[t], k).indices.tolist()
            union = list(dict.fromkeys(top_e + top_o))
            # Pad union to fixed width max_union with non-overlapping tokens if needed
            if len(union) < max_union:
                used = set(union)
                for cand in range(vocab):
                    if cand not in used:
                        union.append(cand)
                        if len(union) == max_union:
                            break
            u_t = torch.tensor(union, dtype=torch.long)
            diff_t = (lp_edit[t, u_t] - lp_orig[t, u_t]).numpy().astype(np.float32)
            idx_rows.append(np.asarray(union, dtype=np.int64))
            diff_rows.append(diff_t)

        records.append(
            NextTokenDiffRecord(
                text=text,
                input_ids=ids,
                token_indices=np.stack(idx_rows, axis=0),
                delta_logprobs=np.stack(diff_rows, axis=0),
            )
        )
    return records


def apply_next_token_diff_kl(
    model: torch.nn.Module,
    diff_records: Sequence[NextTokenDiffRecord],
    *,
    alpha: float = 1.0,
    steps: int = 30,
    lr: float = 1e-5,
    fp32_attention: bool = True,
) -> dict[str, Any]:
    """Train ``model`` via KL toward ``q*(y|x) proportional to q_0(y|x) * exp(alpha * delta_lp)``.

    Supports ``alpha=0.0`` as an exact identity control and ``alpha<0`` for behavior
    sign-inversion. Automatically guards bfloat16 attention layers in float32 when
    ``fp32_attention=True`` to prevent NaN gradients.
    """
    if not diff_records:
        raise ValueError("diff_records must be non-empty.")
    if int(steps) < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if float(alpha) == 0.0:
        return {
            "alpha": 0.0,
            "steps": 0,
            "initial_kl": 0.0,
            "final_kl": 0.0,
            "history": [0.0],
        }

    device = next(model.parameters()).device
    # Cache frozen student base log-probs q_0 on union tokens and remainder mass
    targets: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    model.eval()
    with torch.no_grad():
        for rec in diff_records:
            inp = torch.tensor([rec.input_ids], device=device, dtype=torch.long)
            u_idx = torch.as_tensor(rec.token_indices, device=device, dtype=torch.long)  # (T, K)
            delta = torch.as_tensor(rec.delta_logprobs, device=device, dtype=torch.float32)  # (T, K)
            lp0_full = torch.log_softmax(model(inp, use_cache=False).logits[0].float(), dim=-1)  # (T, V)
            lp0_u = lp0_full.gather(1, u_idx)  # (T, K)
            p0_u = torch.exp(lp0_u)
            p0_rem = (1.0 - p0_u.sum(dim=-1, keepdim=True)).clamp_min(1e-12)
            lp0_rem = torch.log(p0_rem)

            # Target log-probs on U union {rem}
            shifted_u = lp0_u + float(alpha) * delta
            cat_logits = torch.cat([shifted_u, lp0_rem], dim=-1)
            q_star = torch.softmax(cat_logits, dim=-1)  # (T, K+1)
            targets.append((inp, u_idx, q_star.detach()))

    def _cast_floating(obj: Any, dtype: torch.dtype) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.to(dtype) if obj.is_floating_point() else obj
        if isinstance(obj, tuple):
            return tuple(_cast_floating(x, dtype) for x in obj)
        if isinstance(obj, list):
            return [_cast_floating(x, dtype) for x in obj]
        if isinstance(obj, dict):
            return {k: _cast_floating(v, dtype) for k, v in obj.items()}
        return obj

    # Optional fp32 guard for bf16 attention modules (with automatic boundary dtype casting)
    casted_attn: list[tuple[torch.nn.Module, torch.dtype]] = []
    attn_hooks: list[torch.utils.hooks.RemovableHandle] = []
    if fp32_attention:
        for name, mod in model.named_modules():
            if "attn" in name.lower():
                params = list(mod.parameters(recurse=False))
                if params and params[0].dtype == torch.bfloat16:
                    orig_dt = params[0].dtype
                    casted_attn.append((mod, orig_dt))
                    mod.to(torch.float32)

                    def _pre(_m: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
                        return _cast_floating(args, torch.float32), _cast_floating(
                            kwargs, torch.float32
                        )

                    def _post(
                        _m: torch.nn.Module,
                        _args: tuple[Any, ...],
                        output: Any,
                        _orig_dt: torch.dtype = orig_dt,
                    ) -> Any:
                        return _cast_floating(output, _orig_dt)

                    attn_hooks.append(mod.register_forward_pre_hook(_pre, with_kwargs=True))
                    attn_hooks.append(mod.register_forward_hook(_post))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(lr),
        weight_decay=0.0,
    )
    history: list[float] = []
    model.train()
    try:
        for _step in range(int(steps)):
            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), device=device, dtype=torch.float32)
            for inp, u_idx, q_star in targets:
                lp_full = torch.log_softmax(model(inp, use_cache=False).logits[0].float(), dim=-1)
                lp_u = lp_full.gather(1, u_idx)
                p_u = torch.exp(lp_u)
                lp_rem = torch.log((1.0 - p_u.sum(dim=-1, keepdim=True)).clamp_min(1e-12))
                log_p = torch.cat([lp_u, lp_rem], dim=-1)
                # KL(q_star || p) = sum q_star * (log q_star - log p)
                log_q = torch.log(q_star.clamp_min(1e-12))
                kl = torch.sum(q_star * (log_q - log_p), dim=-1).mean()
                total_loss = total_loss + kl
            loss = total_loss / float(len(targets))
            loss.backward()
            optimizer.step()
            history.append(float(loss.detach().item()))
    finally:
        for h in attn_hooks:
            h.remove()
        for mod, orig_dt in casted_attn:
            mod.to(orig_dt)
        model.eval()

    return {
        "alpha": float(alpha),
        "steps": int(steps),
        "initial_kl": history[0],
        "final_kl": history[-1],
        "history": history,
    }
