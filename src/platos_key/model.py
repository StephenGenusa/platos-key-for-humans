"""Multi-architecture Hugging Face causal-LM wrapper for key extraction and patching."""

from __future__ import annotations

import inspect
import json
import math
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch
import transformers
from numpy.typing import ArrayLike, NDArray
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from platos_key.datasets import Fact, fact_matches, is_answer_settled


def _dtype_kwarg_for_transformers(version_str: str | None = None) -> str:
    """Return 'dtype' for transformers >= 4.56 (incl. 5.x), else legacy 'torch_dtype'."""
    ver = version_str if version_str is not None else getattr(transformers, "__version__", "5.0.0")
    parts = []
    for token in ver.split(".")[:2]:
        digits = "".join(ch for ch in token if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 2:
        parts.append(0)
    return "dtype" if (parts[0], parts[1]) >= (4, 56) else "torch_dtype"


def _eos_token_ids(tokenizer: Any, model: Any = None) -> set[int]:
    """Return normalized set of EOS token IDs from tokenizer, model.config, and generation_config."""
    ids: set[int] = set()
    sources = [getattr(tokenizer, "eos_token_id", None)]
    if model is not None:
        cfg = getattr(model, "config", None)
        if cfg is not None:
            sources.append(getattr(cfg, "eos_token_id", None))
        gcfg = getattr(model, "generation_config", None)
        if gcfg is not None:
            sources.append(getattr(gcfg, "eos_token_id", None))
    for eos in sources:
        if eos is None:
            continue
        if isinstance(eos, (list, tuple, set)):
            ids.update(int(x) for x in eos if x is not None)
        else:
            ids.add(int(eos))
    return ids


def _resolve_blocks(model: torch.nn.Module) -> torch.nn.ModuleList:
    """Locate transformer decoder blocks across HF architectures.

    Handles Llama, Qwen2/2.5/3/3.5, Mistral, Falcon, Granite, DeepSeek, GLM,
    Gemma2/3/4 (including multimodal ``model.language_model.layers``), GPT-2,
    and GPT-NeoX.
    """
    candidates = [
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("transformer", "h"),
        ("transformer", "encoder", "layers"),
        ("gpt_neox", "layers"),
    ]
    for path in candidates:
        obj: Any = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, torch.nn.ModuleList) and len(obj) > 0:
            return obj
    raise AttributeError(
        f"Could not locate transformer layer ModuleList on {type(model).__name__}"
    )


def _resolve_base_hidden_size_and_hc(model: torch.nn.Module) -> tuple[int, int]:
    """Return ``(base_hidden_size, hc_count)`` for standard and hyper-connected architectures."""
    cfg = model.config
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "hidden_size") and text_cfg.hidden_size is not None:
        base = int(text_cfg.hidden_size)
    elif hasattr(cfg, "hidden_size") and cfg.hidden_size is not None:
        base = int(cfg.hidden_size)
    elif hasattr(cfg, "n_embd") and cfg.n_embd is not None:
        base = int(cfg.n_embd)
    else:
        raise AttributeError(f"Could not determine hidden_size from config {type(cfg).__name__}")
    hc_raw = None
    if text_cfg is not None:
        hc_raw = getattr(text_cfg, "hc_count", None)
        if hc_raw is None:
            hc_raw = getattr(text_cfg, "hc_mult", None)
    if hc_raw is None:
        hc_raw = getattr(cfg, "hc_count", None)
    if hc_raw is None:
        hc_raw = getattr(cfg, "hc_mult", None)
    hc_count = max(1, int(hc_raw)) if hc_raw is not None else 1
    return base, hc_count


def _resolve_hidden_size(model: torch.nn.Module) -> int:
    """Return the effective residual stream width emitted by each decoder block."""
    base, hc_count = _resolve_base_hidden_size_and_hc(model)
    return base * hc_count


PatchPosition = Literal["subject", "last"]
WriteLocus = Literal["bundle", "ffn_out", "x_in"]


def hc_geometry(model_or_config: Any) -> dict[str, Any]:
    """Inspect hyper-connection, PLE, and QSA geometry from a model, HF config, or dict.

    ``ple_layer_ids`` follows the Hugging Face 0-indexed convention; ``first_layer_after_ple``
    is returned as a 1-indexed ``platos_key`` layer index (the earliest safe layer strictly
    after PLE lookup completes).
    """
    cfg = getattr(model_or_config, "config", model_or_config)

    def _get(obj: Any, key: str, default: Any = None) -> Any:
        if obj is None:
            return default
        if isinstance(obj, Mapping):
            return obj.get(key, default)
        return getattr(obj, key, default)

    tc = _get(cfg, "text_config") or cfg
    hc_val = _get(tc, "hc_count", _get(tc, "hc_mult", _get(cfg, "hc_count", _get(cfg, "hc_mult", 1))))
    hc = max(1, int(hc_val or 1))
    d = _get(tc, "hidden_size", _get(cfg, "hidden_size", _get(cfg, "n_embd")))
    if d is None:
        raise AttributeError(f"Could not determine hidden_size from {type(model_or_config).__name__}")
    stream_dim = int(d)
    n_layers_raw = _get(tc, "num_hidden_layers", _get(cfg, "num_hidden_layers", _get(cfg, "n_layer")))
    n_layers = int(n_layers_raw) if n_layers_raw is not None else 0
    ple_raw = _get(tc, "ple_layer_ids", _get(cfg, "ple_layer_ids")) or []
    ple_ids = [int(i) for i in ple_raw]
    engram_raw = _get(tc, "engram_layer_ids", _get(cfg, "engram_layer_ids")) or []
    engram_ids = [int(i) for i in engram_raw]
    qsa_block = max(1, int(_get(tc, "qsa_index_block", _get(cfg, "qsa_index_block", 4)) or 4))
    # HF ple_layer_ids / engram_layer_ids are 0-indexed; in 1-indexed platos_key layers,
    # layer i is layer i+1, so the first layer strictly after lookup is max(ids) + 2.
    first_after_ple = (max(ple_ids) + 2) if ple_ids else 1
    first_after_engram = (max(engram_ids) + 2) if engram_ids else 1
    return {
        "hc_count": hc,
        "stream_dim": stream_dim,
        "unfolded_dim": hc * stream_dim,
        "ple_layer_ids": ple_ids,
        "first_layer_after_ple": first_after_ple,
        "engram_layer_ids": engram_ids,
        "first_layer_after_engram": first_after_engram,
        "qsa_block": qsa_block,
        "num_hidden_layers": n_layers,
    }


def guard_injection_layer(layer: int, geo: Mapping[str, Any]) -> int:
    """Validate that a 1-indexed injection ``layer`` lies after any PLE layers and within model depth."""
    layer_i = int(layer)
    if layer_i < 1:
        raise ValueError(f"Injection layer must be >= 1 (1-indexed), got {layer_i}")
    n_layers = int(geo.get("num_hidden_layers", 0) or 0)
    if n_layers > 0 and layer_i > n_layers:
        raise ValueError(f"Injection layer {layer_i} exceeds num_hidden_layers={n_layers}")
    ple_ids = list(geo.get("ple_layer_ids") or [])
    first_safe = int(geo.get("first_layer_after_ple", 1) or 1)
    if ple_ids and layer_i < first_safe:
        raise ValueError(
            f"Injection layer {layer_i} (1-indexed) overlaps or precedes PLE layers {ple_ids} (0-indexed); "
            f"use layer >= {first_safe} so the text lane completes PLE lookup first."
        )
    return layer_i


def resolve_block_sublayer(block: torch.nn.Module, locus: WriteLocus) -> torch.nn.Module:
    """Resolve the target module on a transformer decoder ``block`` for a given ``WriteLocus``.

    - ``"bundle"`` / ``"x_in"``: the decoder block itself (post-hook vs. pre-hook).
    - ``"ffn_out"``: the block's FFN / MLP / MoE sub-module (``mlp``, ``feed_forward``,
      ``block_sparse_moe``, or ``experts``).
    """
    if locus in ("bundle", "x_in"):
        return block
    if locus == "ffn_out":
        for attr in ("mlp", "feed_forward", "block_sparse_moe", "experts", "ffn"):
            sub = getattr(block, attr, None)
            if isinstance(sub, torch.nn.Module):
                return sub
        children = [name for name, _ in block.named_children()]
        raise AttributeError(
            f"Could not locate FFN/MLP sublayer on {type(block).__name__} (children={children})"
        )
    raise ValueError(f"Unknown write_locus: {locus!r}; expected 'bundle', 'ffn_out', or 'x_in'.")


def _normalize_patch(patch: Any) -> list[tuple[int, Any]]:
    """Return ``patch`` (``None``, one ``(layer, vectors)`` or a sequence of them) as a list of pairs."""
    if patch is None:
        return []
    if len(patch) == 2 and isinstance(patch[0], (int, np.integer)):
        return [(int(patch[0]), patch[1])]
    return [(int(layer), vecs) for layer, vecs in patch]


class _EarlyStopForward(Exception):
    """Internal control-flow signal to skip layers above max(extract_layers) during prefill-only extraction."""


def _resolve_input_device(model: torch.nn.Module, fallback: torch.device) -> torch.device:
    """Return the device holding the input embedding table (handles device_map='auto')."""
    try:
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            dev = emb.weight.device
            if dev.type != "meta":
                return dev
    except Exception:
        pass
    try:
        for p in model.parameters():
            if p.device.type != "meta":
                return p.device
    except Exception:
        pass
    return fallback


@dataclass
class RunResult:
    """Output of a single forward + greedy generation pass."""

    text: str
    token_ids: list[int]
    first_token_id: int
    keys: dict[int, NDArray[np.float32]] | None = None
    first_token_prob: float | None = None  # softmax probability of the first generated token (a confidence signal)
    mean_nll: float | None = None  # mean negative log-prob across generated tokens (chat uncertainty signal)


def _resolve_gguf_target(model_id: str, gguf_file: str | None) -> tuple[str, str | None]:
    """Resolve direct ``/path/to/model.gguf`` paths or explicit ``(repo_or_dir, gguf_file)`` pairs."""
    if gguf_file is not None:
        return model_id, str(gguf_file)
    if model_id.lower().endswith(".gguf"):
        p = Path(model_id)
        parent = str(p.parent) if str(p.parent) else "."
        return parent, p.name
    return model_id, None


def _load_tokenizer_with_compat_fallback(model_id: str, **tok_kwargs: Any) -> Any:
    """Load an HF tokenizer, falling back to ``subfolder='tokenizer-compat'`` when needed.

    Newer checkpoints such as ``Qwen/Qwen4-35B-A3B`` ship a custom remote-code tokenizer at
    repo root alongside a standard ``transformers`` Rust ``tokenizer.json`` under
    ``tokenizer-compat/``. Falling back avoids requiring ``trust_remote_code=True`` or
    optional third-party packages like ``xgrammar``.
    """
    try:
        return AutoTokenizer.from_pretrained(model_id, **tok_kwargs)
    except ValueError as exc:
        if "backend tokenizer" not in str(exc).lower() or "subfolder" in tok_kwargs:
            raise
        try:
            return AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer-compat", **tok_kwargs)
        except Exception:
            raise exc


def needs_neutral_prefix(tokenizer: Any) -> bool:
    """Return True when ``tokenizer`` does not prepend a BOS token automatically.

    Probes tokenization of a benign probe word with and without special tokens
    so models like Qwen2.5/Granite/Gemma-4 (which omit auto-BOS) are reliably
    detected without touching model weights.
    """
    try:
        with_sp = list(tokenizer("hello", add_special_tokens=True)["input_ids"])
        without_sp = list(tokenizer("hello", add_special_tokens=False)["input_ids"])
    except Exception:
        return getattr(tokenizer, "bos_token_id", None) is None
    if not with_sp:
        return True
    if with_sp == without_sp:
        return True
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is not None and with_sp[0] == int(bos_id):
        return False
    return len(with_sp) <= len(without_sp)


def resolve_neutral_prefix(
    tokenizer: Any,
    *,
    prompt_prefix: str = "",
    neutral_prefix: str | Literal["auto"] | None = None,
) -> str:
    """Resolve safe prompt prefix for attention-sink decoupling on no-BOS models.

    Uses ``"\\n"`` when ``neutral_prefix="auto"`` and ``needs_neutral_prefix(tokenizer)``
    is True, avoiding ``<|endoftext|>``/EOS prefixes that corrupt recall on models
    such as Qwen2.5-3B (emitting a UserWarning if an EOS prefix is explicitly passed).
    """
    eos_tok = getattr(tokenizer, "eos_token", None)
    if prompt_prefix:
        if eos_tok and prompt_prefix.startswith(str(eos_tok)):
            warnings.warn(
                f"prompt_prefix starts with eos_token ({eos_tok!r}), which can degrade recall and "
                "representation geometry on no-BOS models (e.g. Qwen2.5); prefer neutral_prefix='auto' ('\\n').",
                UserWarning,
                stacklevel=2,
            )
        return prompt_prefix

    if neutral_prefix is None or neutral_prefix == "":
        return ""
    if neutral_prefix == "auto":
        return "\n" if needs_neutral_prefix(tokenizer) else ""
    if eos_tok and str(neutral_prefix).startswith(str(eos_tok)):
        warnings.warn(
            f"neutral_prefix starts with eos_token ({eos_tok!r}); prefer '\\n' for attention-sink decoupling.",
            UserWarning,
            stacklevel=2,
        )
    return str(neutral_prefix)


class HFModelAdapter:
    """Wrapper around a frozen HF AutoModelForCausalLM for Plato's Key operations."""

    def __init__(
        self,
        model_id: str,
        *,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        local_files_only: bool = False,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        device_map: str | dict[str, Any] | None = None,
        max_memory: dict[Any, Any] | None = None,
        max_loaded_layers: int | None = None,
        gguf_file: str | None = None,
        chat_mode: bool = False,
        system_prompt: str | None = None,
        assistant_prefix: str = "",
        prompt_prefix: str = "",
        neutral_prefix: str | Literal["auto"] | None = None,
    ) -> None:
        resolved_model_id, resolved_gguf = _resolve_gguf_target(model_id, gguf_file)
        self.model_id = model_id
        self.gguf_file = resolved_gguf
        self.chat_mode = chat_mode
        self.system_prompt = system_prompt
        self.assistant_prefix = assistant_prefix
        self.prompt_prefix = prompt_prefix
        self._requested_neutral_prefix = neutral_prefix
        self.quantized = bool(load_in_4bit or load_in_8bit or resolved_gguf is not None)
        self.device_map = device_map

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if dtype is None:
            if self.device.type == "cuda":
                self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                self.dtype = torch.float32
        elif isinstance(dtype, str):
            _dtype_map = {
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float16": torch.float16,
                "fp16": torch.float16,
                "float32": torch.float32,
                "fp32": torch.float32,
            }
            key = dtype.strip().lower()
            if key not in _dtype_map:
                raise ValueError(f"Unsupported string dtype {dtype!r}; expected a torch.dtype or one of {sorted(_dtype_map)}")
            self.dtype = _dtype_map[key]
        else:
            self.dtype = dtype

        tok_kwargs: dict[str, Any] = {"local_files_only": local_files_only}
        load_kwargs: dict[str, Any] = {"local_files_only": local_files_only}
        if resolved_gguf is not None:
            try:
                import gguf as _gguf  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "GGUF loading requires the `gguf` package. Install with: pip install gguf"
                ) from exc
            tok_kwargs["gguf_file"] = resolved_gguf
            load_kwargs["gguf_file"] = resolved_gguf

        self.tokenizer = _load_tokenizer_with_compat_fallback(resolved_model_id, **tok_kwargs)
        self.prompt_prefix = resolve_neutral_prefix(
            self.tokenizer,
            prompt_prefix=self.prompt_prefix,
            neutral_prefix=self._requested_neutral_prefix,
        )

        if max_memory is not None:
            load_kwargs["max_memory"] = max_memory
        orig_num_layers: int | None = None
        if max_loaded_layers is not None:
            if max_loaded_layers < 1:
                raise ValueError(f"max_loaded_layers must be >= 1, got {max_loaded_layers}")
            cfg = AutoConfig.from_pretrained(resolved_model_id, **tok_kwargs)
            text_cfg = getattr(cfg, "text_config", None)
            target_cfg = text_cfg if text_cfg is not None else cfg
            # Skip pre-load truncation for packed-PLE models (Gemma-4 E2B/E4B) and looped
            # architectures (e.g. Inkling-2-Mini loop_num_passes > 1) whose execution depends on full depth.
            ple_dim = int(getattr(target_cfg, "hidden_size_per_layer_input", 0) or 0)
            loop_passes = int(getattr(target_cfg, "loop_num_passes", 1) or 1)
            if ple_dim == 0 and loop_passes <= 1:
                for attr in ("num_hidden_layers", "n_layer"):
                    if hasattr(target_cfg, attr) and getattr(target_cfg, attr) is not None:
                        orig_layers = int(getattr(target_cfg, attr))
                        orig_num_layers = orig_layers
                        n_trunc = min(int(max_loaded_layers), orig_layers)
                        setattr(target_cfg, attr, n_trunc)
                        if hasattr(target_cfg, "layer_types") and isinstance(target_cfg.layer_types, list):
                            target_cfg.layer_types = target_cfg.layer_types[:n_trunc]
                        if (
                            hasattr(target_cfg, "num_kv_shared_layers")
                            and getattr(target_cfg, "num_kv_shared_layers") is not None
                        ):
                            orig_kv = int(getattr(target_cfg, "num_kv_shared_layers"))
                            non_shared = max(0, orig_layers - orig_kv)
                            target_cfg.num_kv_shared_layers = max(0, n_trunc - non_shared)
                        break
                if text_cfg is not None:
                    mapped_cls = AutoModelForCausalLM._model_mapping.get(type(cfg), None)
                    cls_cfg = getattr(mapped_cls, "config_class", None)
                    load_kwargs["config"] = text_cfg if cls_cfg is type(text_cfg) else cfg
                else:
                    load_kwargs["config"] = cfg

        def _load_pretrained(**kw: Any) -> torch.nn.Module:
            try:
                return AutoModelForCausalLM.from_pretrained(resolved_model_id, **kw)
            except ValueError as exc:
                if "Unrecognized configuration class" not in str(exc):
                    raise
                from transformers import AutoModelForImageTextToText

                return AutoModelForImageTextToText.from_pretrained(resolved_model_id, **kw)

        if load_in_4bit or load_in_8bit:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise ImportError(
                    "4-bit / 8-bit loading requires `bitsandbytes`. Install with: pip install bitsandbytes"
                ) from exc
            if load_in_4bit:
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=self.dtype,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
            else:
                load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            load_kwargs["device_map"] = "auto" if device_map is None else device_map
            self.model = _load_pretrained(**load_kwargs)
            self.device = _resolve_input_device(self.model, self.device)
        elif device_map is not None:
            dtype_kw = _dtype_kwarg_for_transformers()
            load_kwargs["device_map"] = device_map
            self.model = _load_pretrained(**{dtype_kw: self.dtype}, **load_kwargs)
            self.device = _resolve_input_device(self.model, self.device)
        else:
            dtype_kw = _dtype_kwarg_for_transformers()
            self.model = _load_pretrained(**{dtype_kw: self.dtype}, **load_kwargs).to(self.device)
        self.model.eval()

        self.blocks = _resolve_blocks(self.model)
        self.num_layers = len(self.blocks)
        self.orig_num_layers = int(orig_num_layers) if orig_num_layers is not None else self.num_layers
        self.base_hidden_size, self.hc_count = _resolve_base_hidden_size_and_hc(self.model)
        self.hidden_size = self.base_hidden_size * self.hc_count
        fwd_params = inspect.signature(self.model.forward).parameters
        self._cache_kwarg = "cache" if "cache" in fwd_params else "past_key_values"

    def format_prompt(self, prompt: str) -> str:
        """Apply ``prompt_prefix`` (and chat template when ``chat_mode=True``)."""
        prefix = getattr(self, "prompt_prefix", "") or ""
        full_prompt = f"{prefix}{prompt}" if prefix else prompt
        if not self.chat_mode:
            return full_prompt
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": full_prompt})
        if getattr(self.tokenizer, "chat_template", None):
            formatted = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            return str(formatted) + self.assistant_prefix
        sys_prefix = f"System: {self.system_prompt}\n" if self.system_prompt else ""
        return f"{sys_prefix}User: {full_prompt}\nAssistant: {self.assistant_prefix}"

    def candidate_layers(
        self,
        *,
        low_frac: float = 0.22,
        high_frac: float = 0.38,
    ) -> list[int]:
        """1-indexed block numbers spanning Plato's Key's peak transfer window."""
        lo = max(1, math.ceil(low_frac * self.num_layers))
        hi = min(self.num_layers, math.floor(high_frac * self.num_layers))
        if hi < lo:
            hi = lo
        return list(range(lo, hi + 1))

    def all_layers(self) -> list[int]:
        return list(range(1, self.num_layers + 1))

    def answer_token_ids(self, answer: str) -> list[int]:
        """Token IDs of ``' ' + answer`` without special tokens."""
        ids = self.tokenizer(" " + answer.strip(), add_special_tokens=False)["input_ids"]
        if not ids:
            ids = self.tokenizer(answer.strip(), add_special_tokens=False)["input_ids"]
        return list(ids)

    def steps_for(self, answer: str, *, extra: int = 2, max_steps: int = 12) -> int:
        return min(len(self.answer_token_ids(answer)) + extra, max_steps)

    def _pad_token_id(self) -> int:
        if self.tokenizer.pad_token_id is not None:
            return int(self.tokenizer.pad_token_id)
        if self.tokenizer.eos_token_id is not None:
            return int(self.tokenizer.eos_token_id)
        return 0

    @property
    def eos_token_ids(self) -> set[int]:
        """Normalized set of EOS token IDs from tokenizer and model config."""
        return _eos_token_ids(self.tokenizer, self.model)

    def _add_special_tokens_for_formatted(self, formatted: str = "") -> bool:
        """Avoid double-BOS when ``formatted`` already begins with BOS or ``chat_mode=True`` emitted it."""
        bos_tok = getattr(self.tokenizer, "bos_token", None)
        if bos_tok and formatted.startswith(bos_tok):
            return False
        if not (self.chat_mode and bool(getattr(self.tokenizer, "chat_template", None))):
            return True
        if not bos_tok:
            return False
        return bos_tok not in formatted

    def _tokenize_with_subject_span_ids(self, prompt: str, subject: str) -> tuple[list[int], int, int]:
        """Return ``(token_ids, subject_start_tok_idx, subject_end_tok_idx)`` (inclusive)."""
        formatted = self.format_prompt(prompt)
        sub_start = formatted.rfind(subject)
        if sub_start < 0:
            raise ValueError(f"Subject {subject!r} not found in prompt {formatted!r}")
        sub_end = sub_start + len(subject)
        add_special = self._add_special_tokens_for_formatted(formatted)

        try:
            enc = self.tokenizer(formatted, add_special_tokens=add_special, return_offsets_mapping=True)
            ids = list(enc["input_ids"])
            offsets = enc["offset_mapping"]
            # Tokens overlapping [sub_start, sub_end)
            span = [i for i, (a, b) in enumerate(offsets) if b > sub_start and a < sub_end and a < b]
            if not span:
                matching = [i for i, (a, b) in enumerate(offsets) if a < b <= sub_end]
                end_pos = max(matching) if matching else len(ids) - 1
                start_pos = end_pos
            else:
                start_pos, end_pos = min(span), max(span)
        except (NotImplementedError, KeyError, TypeError):
            ids = list(self.tokenizer(formatted, add_special_tokens=add_special)["input_ids"])
            end_prefix = self.tokenizer(formatted[:sub_end], add_special_tokens=add_special)["input_ids"]
            start_prefix = self.tokenizer(formatted[:sub_start], add_special_tokens=add_special)["input_ids"]
            end_pos = min(len(end_prefix) - 1, len(ids) - 1)
            start_pos = min(len(start_prefix), end_pos)
        return ids, int(start_pos), int(end_pos)

    def _tokenize_with_subject_pos_ids(self, prompt: str, subject: str) -> tuple[list[int], int]:
        """Return ``(token_ids, last_subject_token_index)`` as plain Python lists/ints."""
        ids, _start, end = self._tokenize_with_subject_span_ids(prompt, subject)
        return ids, end

    def tokenize_span(self, prompt: str, substring: str) -> tuple[list[int], int, int]:
        """Return ``(token_ids, start_tok_idx, end_tok_idx)`` (inclusive) for ``substring`` in ``prompt``."""
        return self._tokenize_with_subject_span_ids(prompt, substring)

    def encode_with_subject_span(
        self, prompt: str, subject: str
    ) -> tuple[dict[str, torch.Tensor], tuple[int, int]]:
        """Tokenize ``prompt`` and return ``(inputs_on_device, (start_tok_idx, end_tok_idx))``."""
        ids, start_pos, end_pos = self._tokenize_with_subject_span_ids(prompt, subject)
        enc_dev = {
            "input_ids": torch.tensor([ids], device=self.device, dtype=torch.long),
            "attention_mask": torch.ones((1, len(ids)), device=self.device, dtype=torch.long),
        }
        return enc_dev, (start_pos, end_pos)

    def encode_with_subject_pos(self, prompt: str, subject: str) -> tuple[dict[str, torch.Tensor], int]:
        """Tokenize ``prompt`` and return ``(inputs_on_device, last_subject_token_index)``."""
        enc_dev, (_start, end_pos) = self.encode_with_subject_span(prompt, subject)
        return enc_dev, end_pos

    def _greedy_decode_single(
        self,
        prefill_out: Any,
        *,
        max_new_tokens: int,
        early_stop_answer: str | None = None,
        keys: dict[int, NDArray[np.float32]] | None = None,
    ) -> RunResult:
        """Shared single-sequence greedy decode from a prefill output."""
        if max_new_tokens <= 0:
            return RunResult(text="", token_ids=[], first_token_id=-1, keys=keys)

        first_tok = int(prefill_out.logits[0, -1].argmax().item())
        first_log_probs = torch.log_softmax(prefill_out.logits[0, -1].float(), dim=-1)
        first_logp = float(first_log_probs[first_tok].item())
        first_prob = float(math.exp(first_logp))
        nlls = [-first_logp]
        ids = [first_tok]
        eos_ids = self.eos_token_ids
        pkv = getattr(prefill_out, self._cache_kwarg, None) if max_new_tokens > 1 else None

        if max_new_tokens > 1 and first_tok not in eos_ids:
            if early_stop_answer is not None:
                text_so_far = self.tokenizer.decode(
                    ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                if is_answer_settled(text_so_far, early_stop_answer) is not None:
                    return RunResult(
                        text=text_so_far,
                        token_ids=ids,
                        first_token_id=first_tok,
                        first_token_prob=first_prob,
                        mean_nll=float(sum(nlls) / len(nlls)),
                        keys=keys,
                    )

            for _ in range(max_new_tokens - 1):
                step_in = torch.tensor([[ids[-1]]], device=self.device, dtype=torch.long)
                step_out = self.model(
                    input_ids=step_in, use_cache=True, **{self._cache_kwarg: pkv}
                )
                pkv = getattr(step_out, self._cache_kwarg, None)
                step_logits = step_out.logits[0, -1]
                next_id = int(step_logits.argmax().item())
                step_logp = float(torch.log_softmax(step_logits.float(), dim=-1)[next_id].item())
                ids.append(next_id)
                if next_id in eos_ids:
                    break
                nlls.append(-step_logp)
                if early_stop_answer is not None:
                    text_so_far = self.tokenizer.decode(
                        ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                    )
                    if is_answer_settled(text_so_far, early_stop_answer) is not None:
                        return RunResult(
                            text=text_so_far,
                            token_ids=ids,
                            first_token_id=first_tok,
                            first_token_prob=first_prob,
                            mean_nll=float(sum(nlls) / len(nlls)),
                            keys=keys,
                        )

        text = self.tokenizer.decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return RunResult(
            text=text,
            token_ids=ids,
            first_token_id=first_tok,
            first_token_prob=first_prob,
            mean_nll=float(sum(nlls) / len(nlls)),
            keys=keys,
        )

    def _greedy_decode_batch(
        self,
        prefill_out: Any,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        early_stop_answers: Sequence[str] | None = None,
        include_eos_token: bool = True,
    ) -> tuple[list[list[int]], list[float], list[float]]:
        """Shared left-padded batched greedy decode from a prefill output."""
        bsz = int(attention_mask.shape[0])
        logits_0 = prefill_out.logits[:, -1]
        next_tok = logits_0.argmax(dim=-1)
        first_logp = (
            torch.log_softmax(logits_0.float(), dim=-1)
            .gather(1, next_tok.unsqueeze(1))
            .squeeze(1)
            .tolist()
        )
        first_probs = [float(math.exp(lp)) for lp in first_logp]
        nll_sums = [-float(lp) for lp in first_logp]
        nll_counts = [1 for _ in range(bsz)]
        gen_ids: list[list[int]] = [[int(t)] for t in next_tok.tolist()]
        eos_ids = self.eos_token_ids
        pkv = getattr(prefill_out, self._cache_kwarg, None) if max_new_tokens > 1 else None

        if max_new_tokens > 1:
            settled = [gen_ids[b][0] in eos_ids for b in range(bsz)]
            if early_stop_answers is not None:
                for b in range(bsz):
                    if settled[b]:
                        continue
                    txt = self.tokenizer.decode(
                        gen_ids[b], skip_special_tokens=True, clean_up_tokenization_spaces=False
                    )
                    if is_answer_settled(txt, early_stop_answers[b]) is not None:
                        settled[b] = True

            ones = torch.ones((bsz, 1), device=self.device, dtype=torch.long)
            next_pos = position_ids[:, -1:] + 1
            cur_mask = attention_mask
            for _ in range(max_new_tokens - 1):
                if all(settled):
                    break
                cur_mask = torch.cat([cur_mask, ones], dim=1)
                step_out = self.model(
                    input_ids=next_tok.to(self.device).unsqueeze(1),
                    attention_mask=cur_mask,
                    position_ids=next_pos,
                    use_cache=True,
                    **{self._cache_kwarg: pkv},
                )
                next_pos = next_pos + 1
                pkv = getattr(step_out, self._cache_kwarg, None)
                step_logits = step_out.logits[:, -1]
                next_tok = step_logits.argmax(dim=-1)
                step_logp = (
                    torch.log_softmax(step_logits.float(), dim=-1)
                    .gather(1, next_tok.unsqueeze(1))
                    .squeeze(1)
                    .tolist()
                )
                for b, (tid, lp) in enumerate(zip(next_tok.tolist(), step_logp)):
                    if not settled[b]:
                        tid_i = int(tid)
                        if tid_i in eos_ids:
                            if include_eos_token:
                                gen_ids[b].append(tid_i)
                            settled[b] = True
                        else:
                            gen_ids[b].append(tid_i)
                            nll_sums[b] += -float(lp)
                            nll_counts[b] += 1
                            if early_stop_answers is not None:
                                txt = self.tokenizer.decode(
                                    gen_ids[b], skip_special_tokens=True, clean_up_tokenization_spaces=False
                                )
                                if is_answer_settled(txt, early_stop_answers[b]) is not None:
                                    settled[b] = True

        mean_nlls = [float(nll_sums[b] / nll_counts[b]) for b in range(bsz)]
        return gen_ids, first_probs, mean_nlls

    @torch.inference_mode()
    def run(
        self,
        prompt: str,
        subject: str,
        *,
        max_new_tokens: int = 8,
        extract_layers: Sequence[int] | None = None,
        patch: tuple[int, ArrayLike] | Sequence[tuple[int, ArrayLike]] | None = None,
        patch_span: Literal["last", "all"] = "last",
        early_stop_answer: str | None = None,
        position: PatchPosition = "subject",
        last_patch: tuple[int, ArrayLike] | Sequence[tuple[int, ArrayLike]] | None = None,
        mask_earlier_subject_tokens: bool = False,
    ) -> RunResult:
        """Run prompt prefill (optionally extracting/patching residual states) + greedy decode.

        Args:
            prompt: Factual prompt string ending before the answer.
            subject: Subject substring whose final token (or full span) is extracted/patched.
            max_new_tokens: Maximum greedy decoding steps (0 = prefill-only extraction).
            extract_layers: 1-indexed block numbers to capture at the last subject token.
            patch: Optional single ``(layer_1idx, vector)`` OR sequence of
                ``[(layer_1idx, vector), ...]`` for multi-layer patching.
            patch_span: ``"last"`` (default, final subject token) or ``"all"``
                (every token in the subject substring span).
            early_stop_answer: If provided, stops greedy decoding as soon as
                ``matches_answer(text, early_stop_answer)`` is definitively settled.
            position: Where ``extract_layers`` and ``patch`` act: ``"subject"``
                (last subject token, the entity key) or ``"last"`` (last prompt
                token, where the answer is read out).
            last_patch: Extra ``(layer_1idx, vector)`` patch(es) applied at the
                last prompt token, to combine with a subject-token ``patch``.
        """
        enc, (start_pos, pos) = self.encode_with_subject_span(prompt, subject)
        seq_len = int(enc["input_ids"].shape[1])
        last_pos = seq_len - 1
        if position == "last":
            start_pos = pos = last_pos
        elif position != "subject":
            raise ValueError(f"Unknown position: {position!r}")

        if mask_earlier_subject_tokens:
            # Compute unmodified RoPE position_ids before masking earlier subject tokens.
            enc = dict(enc)
            if "attention_mask" not in enc or enc["attention_mask"] is None:
                enc["attention_mask"] = torch.ones((1, seq_len), device=self.device, dtype=torch.long)
            else:
                enc["attention_mask"] = enc["attention_mask"].clone()
            enc["position_ids"] = torch.arange(seq_len, device=enc["input_ids"].device, dtype=torch.long).unsqueeze(0)
            m_start = max(1, start_pos)
            if m_start < pos:
                enc["attention_mask"][0, m_start:pos] = 0
        handles: list[torch.utils.hooks.RemovableHandle] = []
        captured: dict[int, NDArray[np.float32]] = {}

        if patch is not None:
            if len(patch) == 2 and isinstance(patch[0], (int, np.integer)):
                patch_items: list[tuple[int, ArrayLike]] = [(int(patch[0]), patch[1])]
            else:
                patch_items = [(int(l_idx), vec) for l_idx, vec in patch]  # type: ignore[misc]

            for patch_layer, patch_vec in patch_items:
                if not (1 <= patch_layer <= self.num_layers):
                    raise ValueError(f"patch layer {patch_layer} out of [1, {self.num_layers}]")
                vec_t = torch.as_tensor(
                    np.asarray(patch_vec, dtype=np.float32),
                    device=self.device,
                    dtype=self.dtype,
                )

                def _make_patch_hook(vt: torch.Tensor):
                    def _patch_hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> Any:
                        h = (out[0] if isinstance(out, tuple) else out).clone()
                        vt_d = vt.to(device=h.device, dtype=h.dtype)
                        if patch_span == "all":
                            h[0, start_pos : pos + 1] = vt_d
                        else:
                            h[0, pos] = vt_d
                        return (h,) + out[1:] if isinstance(out, tuple) else h

                    return _patch_hook

                handles.append(self.blocks[patch_layer - 1].register_forward_hook(_make_patch_hook(vec_t)))

        for lp_layer, lp_vec in _normalize_patch(last_patch):
            if not (1 <= lp_layer <= self.num_layers):
                raise ValueError(f"patch layer {lp_layer} out of [1, {self.num_layers}]")
            lp_t = torch.as_tensor(np.asarray(lp_vec, dtype=np.float32), device=self.device, dtype=self.dtype)

            def _make_last_hook(vt: torch.Tensor):
                def _last_hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> Any:
                    h = (out[0] if isinstance(out, tuple) else out).clone()
                    h[0, last_pos] = vt.to(device=h.device, dtype=h.dtype)
                    return (h,) + out[1:] if isinstance(out, tuple) else h

                return _last_hook

            handles.append(self.blocks[lp_layer - 1].register_forward_hook(_make_last_hook(lp_t)))

        if extract_layers:
            for layer_idx in extract_layers:
                if not (1 <= layer_idx <= self.num_layers):
                    raise ValueError(f"extract layer {layer_idx} out of [1, {self.num_layers}]")

                def _make_capture(l_num: int):
                    def _cap_hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
                        h = out[0] if isinstance(out, tuple) else out
                        captured[l_num] = h[0, pos].detach().to(torch.float32).cpu().numpy()

                    return _cap_hook

                handles.append(self.blocks[layer_idx - 1].register_forward_hook(_make_capture(layer_idx)))

            if max_new_tokens <= 0 and patch is None and last_patch is None:
                stop_layer = max(extract_layers)
                if stop_layer < self.num_layers:
                    def _stop_hook(_mod: torch.nn.Module, _inp: Any, _out: Any) -> None:
                        raise _EarlyStopForward()

                    handles.append(self.blocks[stop_layer - 1].register_forward_hook(_stop_hook))

        out: Any = None
        try:
            out = self.model(**enc, use_cache=(max_new_tokens > 1))
        except _EarlyStopForward:
            pass
        finally:
            for h in handles:
                h.remove()

        if max_new_tokens <= 0:
            return RunResult(
                text="",
                token_ids=[],
                first_token_id=-1,
                keys=captured if extract_layers else None,
            )

        return self._greedy_decode_single(
            out,
            max_new_tokens=max_new_tokens,
            early_stop_answer=early_stop_answer,
            keys=captured if extract_layers else None,
        )

    @torch.inference_mode()
    def run_with_token_patches(
        self,
        prompt: str,
        *,
        layer: int,
        positions: Sequence[int],
        vectors: ArrayLike,
        max_new_tokens: int = 8,
        early_stop_answer: str | None = None,
        input_ids: Sequence[int] | None = None,
    ) -> RunResult:
        """Replace multiple token positions with per-position vectors at ``layer`` and decode.

        Supports multi-token latent message passing (replacing ``k`` placeholder token
        slots with ``k`` mapped donor states of shape ``(k, hidden_size)``).
        """
        if not (1 <= layer <= self.num_layers):
            raise ValueError(f"patch layer {layer} out of [1, {self.num_layers}]")
        if input_ids is not None:
            ids_in = [int(x) for x in input_ids]
        else:
            formatted = self.format_prompt(prompt)
            add_special = self._add_special_tokens_for_formatted(formatted)
            ids_in = list(self.tokenizer(formatted, add_special_tokens=add_special)["input_ids"])

        pos_list = [int(p) for p in positions]
        vecs = np.asarray(vectors, dtype=np.float32)
        if vecs.ndim == 1:
            vecs = vecs[None, :]
        if vecs.shape[0] != len(pos_list):
            raise ValueError(f"positions length ({len(pos_list)}) != vectors rows ({vecs.shape[0]})")
        seq_len = len(ids_in)
        for p in pos_list:
            if not (0 <= p < seq_len):
                raise ValueError(f"patch position {p} out of [0, {seq_len})")

        enc = {
            "input_ids": torch.tensor([ids_in], device=self.device, dtype=torch.long),
            "attention_mask": torch.ones((1, seq_len), device=self.device, dtype=torch.long),
        }
        vecs_t = torch.as_tensor(vecs, device=self.device, dtype=self.dtype)
        pos_t = torch.tensor(pos_list, device=self.device, dtype=torch.long)

        def _multi_patch_hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> Any:
            h = (out[0] if isinstance(out, tuple) else out).clone()
            if len(pos_list) > 0:
                h[0, pos_t] = vecs_t
            return (h,) + out[1:] if isinstance(out, tuple) else h

        handle = self.blocks[layer - 1].register_forward_hook(_multi_patch_hook)
        try:
            out = self.model(**enc, use_cache=(max_new_tokens > 1))
        finally:
            handle.remove()

        return self._greedy_decode_single(
            out,
            max_new_tokens=max_new_tokens,
            early_stop_answer=early_stop_answer,
            keys=None,
        )

    @staticmethod
    def _resolve_entity_patch_spans(
        formatted: str,
        prompt: str,
        offsets: Sequence[tuple[int, int]],
        ents: Sequence[tuple[Any, ...]],
    ) -> list[tuple[int, int, NDArray[np.float32]]]:
        """Resolve per-mention token spans, honoring explicit ``(surface, vec, start, end)`` spans."""
        p_patches: list[tuple[int, int, NDArray[np.float32]]] = []
        p_base = formatted.rfind(prompt)
        if p_base < 0:
            p_base = 0
        cursor_by_surface: dict[str, int] = {}
        for item in ents:
            surface = item[0]
            vec = item[1]
            if not surface:
                continue
            if len(item) >= 4 and item[2] is not None and item[3] is not None:
                c0 = p_base + int(item[2])
                c1 = p_base + int(item[3])
            else:
                search_from = cursor_by_surface.get(surface, p_base)
                pos_c = formatted.find(surface, search_from)
                if pos_c < 0:
                    pos_c = formatted.find(surface, p_base)
                if pos_c < 0:
                    pos_c = formatted.rfind(surface)
                if pos_c < 0:
                    continue
                c0, c1 = pos_c, pos_c + len(surface)
                cursor_by_surface[surface] = c1
            tok_hits = [k for k, (a, b_o) in enumerate(offsets) if b_o > c0 and a < c1]
            if tok_hits:
                p_patches.append((tok_hits[0], tok_hits[-1], np.asarray(vec, dtype=np.float32)))
        return p_patches

    @torch.inference_mode()
    def run_batch_multi_entity_add(
        self,
        prompts: Sequence[str],
        entity_patches: Sequence[Sequence[tuple[str, ArrayLike] | tuple[str, ArrayLike, int, int]]],
        *,
        layer: int,
        max_new_tokens: int = 8,
        patch_span: Literal["last", "all"] = "last",
        prefix_mask: bool = False,
    ) -> list[RunResult]:
        """Inject multiple entity deltas at their respective subject spans in one forward pass.

        Each entry ``entity_patches[b]`` is a sequence of ``(surface_substring, delta_vector)``
        or ``(surface_substring, delta_vector, char_start, char_end)`` tuples for ``prompts[b]``.
        Every matched mention's ``delta_vector`` is added at its own span's last token
        (``patch_span="last"``) or every token (``patch_span="all"``, R22a) at ``layer``
        simultaneously before greedy decoding.
        """
        if len(prompts) != len(entity_patches):
            raise ValueError(f"prompts ({len(prompts)}) and entity_patches ({len(entity_patches)}) length mismatch.")
        if not (1 <= layer <= self.num_layers):
            raise ValueError(f"layer {layer} out of [1, {self.num_layers}]")
        if patch_span not in ("last", "all"):
            raise ValueError(f"Unknown patch_span: {patch_span!r}; expected 'last' or 'all'.")
        bsz = len(prompts)
        if bsz == 0:
            return []

        tok_lists: list[list[int]] = []
        raw_patches: list[list[tuple[int, int, NDArray[np.float32]]]] = []
        for p, ents in zip(prompts, entity_patches):
            formatted = self.format_prompt(p)
            add_sp = self._add_special_tokens_for_formatted(formatted)
            enc = self.tokenizer(formatted, add_special_tokens=add_sp, return_offsets_mapping=True)
            ids_i = [int(x) for x in enc["input_ids"]]
            offsets = enc["offset_mapping"]
            tok_lists.append(ids_i)
            raw_patches.append(self._resolve_entity_patch_spans(formatted, p, offsets, ents))

        max_len = max(len(t) for t in tok_lists)
        pad_id = self._pad_token_id()
        input_ids = torch.full((bsz, max_len), pad_id, device=self.device, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), device=self.device, dtype=torch.long)
        padded_patches: list[tuple[int, int, int, torch.Tensor]] = []
        for b, (t, plist) in enumerate(zip(tok_lists, raw_patches)):
            pad_len = max_len - len(t)
            input_ids[b, pad_len:] = torch.tensor(t, device=self.device, dtype=torch.long)
            attention_mask[b, pad_len:] = 1
            for t0, t1, vec in plist:
                padded_patches.append(
                    (b, pad_len + t0, pad_len + t1, torch.as_tensor(vec, device=self.device, dtype=self.dtype))
                )

        position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
        fwd_mask = attention_mask
        if prefix_mask:
            fwd_mask = attention_mask.clone()
            for b_idx, t0, t1, _vt in padded_patches:
                fwd_mask[b_idx, max(1, t0) : t1] = 0

        def _multi_ent_hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> Any:
            h = (out[0] if isinstance(out, tuple) else out).clone()
            for b_idx, t0, t1, vt in padded_patches:
                vt_d = vt.to(device=h.device, dtype=h.dtype)
                if patch_span == "all":
                    h[b_idx, t0 : t1 + 1] += vt_d
                else:
                    h[b_idx, t1] += vt_d
            return (h,) + out[1:] if isinstance(out, tuple) else h

        handle = self.blocks[layer - 1].register_forward_hook(_multi_ent_hook)
        try:
            out = self.model(
                input_ids=input_ids,
                attention_mask=fwd_mask,
                position_ids=position_ids,
                use_cache=(max_new_tokens > 1),
            )
        finally:
            handle.remove()

        if max_new_tokens <= 0:
            return [RunResult(text="", token_ids=[], first_token_id=-1) for _ in range(bsz)]

        gen_ids, first_probs, mean_nlls = self._greedy_decode_batch(
            out,
            fwd_mask,
            position_ids,
            max_new_tokens=max_new_tokens,
            include_eos_token=True,
        )
        return [
            RunResult(
                text=self.tokenizer.decode(
                    gen_ids[b], skip_special_tokens=True, clean_up_tokenization_spaces=False
                ),
                token_ids=gen_ids[b],
                first_token_id=gen_ids[b][0],
                first_token_prob=float(first_probs[b]),
                mean_nll=float(mean_nlls[b]),
            )
            for b in range(bsz)
        ]

    @torch.inference_mode()
    def run_batch_inhook_gated(
        self,
        prompts: Sequence[str],
        entity_patches: Sequence[Sequence[tuple[str, ArrayLike] | tuple[str, ArrayLike, int, int]]],
        *,
        layer: int,
        w_last: ArrayLike,
        w_subj: ArrayLike,
        bias: float,
        alpha: float = 0.90,
        alpha_schedule: Literal["fixed", "power", "linear", "sigmoid"] = "power",
        alpha_gamma: float = 0.5,
        confidence_threshold: float | None = 0.5,
        patch_span: Literal["last", "all"] = "last",
        max_new_tokens: int = 8,
    ) -> tuple[list[RunResult], list[float], list[float]]:
        """True 1-pass in-hook uncertainty-gated injection (R22b).

        Predicts the recipient's answer-token confidence directly inside the ``layer``
        prefill forward hook from ``[h_last, h_subj]``, computes the per-item injection
        strength ``alpha_b`` on the fly, and injects ``alpha_b * delta`` without a second
        forward pass.

        Returns ``(run_results, predicted_p1_list, applied_alpha_list)``.
        """
        if len(prompts) != len(entity_patches):
            raise ValueError(f"prompts ({len(prompts)}) and entity_patches ({len(entity_patches)}) length mismatch.")
        if not (1 <= layer <= self.num_layers):
            raise ValueError(f"layer {layer} out of [1, {self.num_layers}]")
        if patch_span not in ("last", "all"):
            raise ValueError(f"Unknown patch_span: {patch_span!r}; expected 'last' or 'all'.")
        bsz = len(prompts)
        if bsz == 0:
            return [], [], []

        tok_lists: list[list[int]] = []
        raw_patches: list[list[tuple[int, int, NDArray[np.float32]]]] = []
        for p, ents in zip(prompts, entity_patches):
            formatted = self.format_prompt(p)
            add_sp = self._add_special_tokens_for_formatted(formatted)
            enc = self.tokenizer(formatted, add_special_tokens=add_sp, return_offsets_mapping=True)
            ids_i = [int(x) for x in enc["input_ids"]]
            offsets = enc["offset_mapping"]
            tok_lists.append(ids_i)
            raw_patches.append(self._resolve_entity_patch_spans(formatted, p, offsets, ents))

        max_len = max(len(t) for t in tok_lists)
        pad_id = self._pad_token_id()
        input_ids = torch.full((bsz, max_len), pad_id, device=self.device, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), device=self.device, dtype=torch.long)
        per_item_patches: list[list[tuple[int, int, torch.Tensor]]] = []
        for b, (t, plist) in enumerate(zip(tok_lists, raw_patches)):
            pad_len = max_len - len(t)
            input_ids[b, pad_len:] = torch.tensor(t, device=self.device, dtype=torch.long)
            attention_mask[b, pad_len:] = 1
            per_item_patches.append(
                [
                    (pad_len + t0, pad_len + t1, torch.as_tensor(vec, device=self.device, dtype=self.dtype))
                    for t0, t1, vec in plist
                ]
            )

        position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
        wl_t = torch.as_tensor(np.asarray(w_last, dtype=np.float32), device=self.device, dtype=torch.float32)
        ws_t = torch.as_tensor(np.asarray(w_subj, dtype=np.float32), device=self.device, dtype=torch.float32)
        bias_f = float(bias)
        pred_p1s = [0.0] * bsz
        applied_alphas = [0.0] * bsz

        def _inhook_gate_hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> Any:
            h = (out[0] if isinstance(out, tuple) else out).clone()
            wl_d = wl_t.to(device=h.device)
            ws_d = ws_t.to(device=h.device)
            h_last_f = h[:, -1, :].to(torch.float32)
            for b_idx, plist in enumerate(per_item_patches):
                if not plist:
                    continue
                ref_pos = plist[-1][1]
                h_subj_f = h[b_idx, ref_pos, :].to(torch.float32)
                p_hat = float(torch.dot(h_last_f[b_idx], wl_d).item() + torch.dot(h_subj_f, ws_d).item() + bias_f)
                p_hat = float(np.clip(p_hat, 0.0, 1.0))
                pred_p1s[b_idx] = p_hat
                if alpha_schedule == "fixed":
                    eff_a = float(alpha) if (confidence_threshold is None or p_hat < float(confidence_threshold)) else 0.0
                else:
                    u = float(np.clip(1.0 - p_hat, 0.0, 1.0))
                    if alpha_schedule == "power":
                        eff_a = float(alpha * (u ** float(alpha_gamma)))
                    elif alpha_schedule == "linear":
                        eff_a = float(alpha * u)
                    else:
                        mid = 0.5 if confidence_threshold is None else float(confidence_threshold)
                        x = float(np.clip(8.0 * (mid - p_hat), -30.0, 30.0))
                        eff_a = float(alpha / (1.0 + np.exp(-x)))
                if eff_a <= 1e-4:
                    continue
                applied_alphas[b_idx] = eff_a
                for t0, t1, vt in plist:
                    vt_d = (eff_a * vt.to(device=h.device, dtype=h.dtype))
                    if patch_span == "all":
                        h[b_idx, t0 : t1 + 1] += vt_d
                    else:
                        h[b_idx, t1] += vt_d
            return (h,) + out[1:] if isinstance(out, tuple) else h

        handle = self.blocks[layer - 1].register_forward_hook(_inhook_gate_hook)
        try:
            out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=(max_new_tokens > 1),
            )
        finally:
            handle.remove()

        if max_new_tokens <= 0:
            return (
                [RunResult(text="", token_ids=[], first_token_id=-1) for _ in range(bsz)],
                pred_p1s,
                applied_alphas,
            )

        gen_ids, first_probs, mean_nlls = self._greedy_decode_batch(
            out,
            attention_mask,
            position_ids,
            max_new_tokens=max_new_tokens,
            include_eos_token=True,
        )
        results = [
            RunResult(
                text=self.tokenizer.decode(
                    gen_ids[b], skip_special_tokens=True, clean_up_tokenization_spaces=False
                ),
                token_ids=gen_ids[b],
                first_token_id=gen_ids[b][0],
                first_token_prob=float(first_probs[b]),
                mean_nll=float(mean_nlls[b]),
            )
            for b in range(bsz)
        ]
        return results, pred_p1s, applied_alphas

    @torch.inference_mode()
    def run_batch(
        self,
        prompts: Sequence[str],
        subjects: Sequence[str],
        *,
        max_new_tokens: int = 8,
        extract_layers: Sequence[int] | None = None,
        patch: tuple[int, ArrayLike] | Sequence[tuple[int, ArrayLike]] | None = None,
        patch_span: Literal["last", "all"] = "last",
        early_stop_answers: Sequence[str] | None = None,
        position: PatchPosition = "subject",
        last_patch: tuple[int, ArrayLike] | Sequence[tuple[int, ArrayLike]] | None = None,
        prefix_mask: bool = False,
        mask_earlier_subject_tokens: bool = False,
        patch_mode: Literal["replace", "add", "blend"] = "replace",
        patch_alpha: float = 1.0,
    ) -> list[RunResult]:
        """Batched left-padded prefill (extracting and/or patching subject-token keys) + greedy decode.

        When ``patch=(layer_1idx, vectors)`` is provided, ``vectors`` has shape
        ``(B, hidden_size)`` and replaces each item's residual state at its own
        last subject token (``patch_span="last"``) or every token in the subject
        span (``patch_span="all"``) after block ``layer_1idx`` on the prompt pass.
        A sequence ``[(layer_1idx, vectors), ...]`` patches several layers in
        the same pass (one ``(B, hidden_size)`` array per layer).

        ``prefix_mask=True`` zeroes attention over the earlier subject tokens
        (``[subject_start, last_subject_token)``) so upper heads cannot read the
        unpatched subject prefix from the KV cache. ``position_ids`` are computed
        from the unmasked padding mask, so rotary positions are unchanged, and
        position 0 is never masked. The masked mask is carried through decode.

        ``patch_mode="add"`` adds the patch vectors to the existing residual
        states instead of replacing them (the stored-bank additive arm).
        ``patch_mode="blend"`` interpolates ``(1 - patch_alpha) * h + patch_alpha * vec``
        with ``patch_alpha in [0, 1]``; the default ``"replace"`` is unchanged.

        ``position="last"`` moves extraction and ``patch`` from the last subject
        token to the last prompt token. ``last_patch`` adds patches at the last
        prompt token on top of a subject-token ``patch``.
        """
        if patch_span not in ("last", "all"):
            raise ValueError(f"Unknown patch_span: {patch_span!r}; expected 'last' or 'all'.")
        if patch_mode not in ("replace", "add", "blend"):
            raise ValueError(f"Unknown patch_mode: {patch_mode!r}; expected 'replace', 'add', or 'blend'.")
        prefix_mask = bool(prefix_mask or mask_earlier_subject_tokens)
        if patch_mode == "blend" and not (0.0 <= patch_alpha <= 1.0):
            raise ValueError(f"patch_alpha must be in [0, 1] for patch_mode='blend', got {patch_alpha}")
        bsz = len(prompts)
        if bsz == 0:
            return []
        if bsz == 1 and not prefix_mask and patch_mode == "replace":
            single_patch = [
                (p_layer, np.asarray(p_vecs)[0] if np.asarray(p_vecs).ndim == 2 else np.asarray(p_vecs))
                for p_layer, p_vecs in _normalize_patch(patch)
            ] or None
            single_last = [
                (p_layer, np.asarray(p_vecs)[0] if np.asarray(p_vecs).ndim == 2 else np.asarray(p_vecs))
                for p_layer, p_vecs in _normalize_patch(last_patch)
            ] or None
            return [
                self.run(
                    prompts[0],
                    subjects[0],
                    max_new_tokens=max_new_tokens,
                    extract_layers=extract_layers,
                    patch=single_patch,
                    patch_span=patch_span,
                    early_stop_answer=early_stop_answers[0] if early_stop_answers else None,
                    position=position,
                    last_patch=single_last,
                )
            ]
        if position not in ("subject", "last"):
            raise ValueError(f"Unknown position: {position!r}")

        tok_lists: list[list[int]] = []
        raw_spans: list[tuple[int, int]] = []
        for p, s in zip(prompts, subjects):
            ids_i, st_i, en_i = self._tokenize_with_subject_span_ids(p, s)
            tok_lists.append(ids_i)
            if position == "last":
                last_i = len(ids_i) - 1
                raw_spans.append((last_i, last_i))
            else:
                raw_spans.append((st_i, en_i))

        max_len = max(len(t) for t in tok_lists)
        pad_id = self._pad_token_id()
        input_ids = torch.full((bsz, max_len), pad_id, device=self.device, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), device=self.device, dtype=torch.long)
        padded_pos = torch.zeros(bsz, device=self.device, dtype=torch.long)
        padded_spans: list[tuple[int, int]] = []
        for b, (t, (rs, re_pos)) in enumerate(zip(tok_lists, raw_spans)):
            pad_len = max_len - len(t)
            input_ids[b, pad_len:] = torch.tensor(t, device=self.device, dtype=torch.long)
            attention_mask[b, pad_len:] = 1
            padded_pos[b] = pad_len + re_pos
            padded_spans.append((pad_len + rs, pad_len + re_pos))

        batch_arange = torch.arange(bsz, device=self.device, dtype=torch.long)
        handles: list[torch.utils.hooks.RemovableHandle] = []
        captured: dict[int, NDArray[np.float32]] = {}

        for patch_layer, patch_vecs in _normalize_patch(patch):
            if not (1 <= patch_layer <= self.num_layers):
                raise ValueError(f"patch layer {patch_layer} out of [1, {self.num_layers}]")
            vecs_t = torch.as_tensor(
                np.asarray(patch_vecs, dtype=np.float32),
                device=self.device,
                dtype=self.dtype,
            )
            if vecs_t.shape != (bsz, self.hidden_size):
                raise ValueError(
                    f"Expected patch vectors shape ({bsz}, {self.hidden_size}), got {tuple(vecs_t.shape)}"
                )

            def _make_patch_hook(vt: torch.Tensor):
                def _patch_hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> Any:
                    h = (out[0] if isinstance(out, tuple) else out).clone()
                    vt_d = vt.to(device=h.device, dtype=h.dtype)
                    if patch_span == "all":
                        for b, (st_b, en_b) in enumerate(padded_spans):
                            if patch_mode == "add":
                                h[b, st_b : en_b + 1] += vt_d[b]
                            elif patch_mode == "blend":
                                h[b, st_b : en_b + 1] = (1.0 - patch_alpha) * h[b, st_b : en_b + 1] + patch_alpha * vt_d[b]
                            else:
                                h[b, st_b : en_b + 1] = vt_d[b]
                    else:
                        ba = batch_arange.to(h.device) if batch_arange.device != h.device else batch_arange
                        pp = padded_pos.to(h.device) if padded_pos.device != h.device else padded_pos
                        if patch_mode == "add":
                            h[ba, pp] += vt_d
                        elif patch_mode == "blend":
                            h[ba, pp] = (1.0 - patch_alpha) * h[ba, pp] + patch_alpha * vt_d
                        else:
                            h[ba, pp] = vt_d
                    return (h,) + out[1:] if isinstance(out, tuple) else h

                return _patch_hook

            handles.append(self.blocks[patch_layer - 1].register_forward_hook(_make_patch_hook(vecs_t)))

        for lp_layer, lp_vecs in _normalize_patch(last_patch):
            if not (1 <= lp_layer <= self.num_layers):
                raise ValueError(f"patch layer {lp_layer} out of [1, {self.num_layers}]")
            lp_t = torch.as_tensor(np.asarray(lp_vecs, dtype=np.float32), device=self.device, dtype=self.dtype)
            if lp_t.shape != (bsz, self.hidden_size):
                raise ValueError(f"Expected patch vectors shape ({bsz}, {self.hidden_size}), got {tuple(lp_t.shape)}")

            def _make_last_hook(vt: torch.Tensor):
                def _last_hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> Any:
                    h = (out[0] if isinstance(out, tuple) else out).clone()
                    vt_d = vt.to(device=h.device, dtype=h.dtype)
                    if patch_mode == "add":
                        h[:, -1] += vt_d  # left-padded: the last column is every item's last prompt token
                    elif patch_mode == "blend":
                        h[:, -1] = (1.0 - patch_alpha) * h[:, -1] + patch_alpha * vt_d
                    else:
                        h[:, -1] = vt_d
                    return (h,) + out[1:] if isinstance(out, tuple) else h

                return _last_hook

            handles.append(self.blocks[lp_layer - 1].register_forward_hook(_make_last_hook(lp_t)))

        if extract_layers:
            for layer_idx in extract_layers:
                if not (1 <= layer_idx <= self.num_layers):
                    raise ValueError(f"extract layer {layer_idx} out of [1, {self.num_layers}]")

                def _make_capture(l_num: int):
                    def _cap_hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
                        h = out[0] if isinstance(out, tuple) else out
                        ba = batch_arange.to(h.device) if batch_arange.device != h.device else batch_arange
                        pp = padded_pos.to(h.device) if padded_pos.device != h.device else padded_pos
                        captured[l_num] = (
                            h[ba, pp].detach().to(torch.float32).cpu().numpy()
                        )

                    return _cap_hook

                handles.append(self.blocks[layer_idx - 1].register_forward_hook(_make_capture(layer_idx)))

            if max_new_tokens <= 0 and patch is None and last_patch is None:
                stop_layer = max(extract_layers)
                if stop_layer <= self.num_layers:
                    def _stop_hook_batch(_mod: torch.nn.Module, _inp: Any, _out: Any) -> None:
                        raise _EarlyStopForward()

                    handles.append(self.blocks[stop_layer - 1].register_forward_hook(_stop_hook_batch))

        position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
        fwd_mask = attention_mask
        if prefix_mask:
            fwd_mask = attention_mask.clone()
            for b, (st_b, en_b) in enumerate(padded_spans):
                fwd_mask[b, max(1, st_b) : en_b] = 0
        out: Any = None
        try:
            out = self.model(
                input_ids=input_ids,
                attention_mask=fwd_mask,
                position_ids=position_ids,
                use_cache=(max_new_tokens > 1),
            )
        except _EarlyStopForward:
            pass
        finally:
            for h in handles:
                h.remove()

        if max_new_tokens <= 0:
            return [
                RunResult(
                    text="",
                    token_ids=[],
                    first_token_id=-1,
                    keys={l: captured[l][b] for l in extract_layers} if extract_layers else None,
                )
                for b in range(bsz)
            ]

        gen_ids, first_probs, mean_nlls = self._greedy_decode_batch(
            out,
            fwd_mask,
            position_ids,
            max_new_tokens=max_new_tokens,
            early_stop_answers=early_stop_answers,
            include_eos_token=True,
        )

        results: list[RunResult] = []
        for b in range(bsz):
            txt = self.tokenizer.decode(
                gen_ids[b], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            keys_b = {l: captured[l][b] for l in extract_layers} if extract_layers else None
            results.append(
                RunResult(
                    text=txt,
                    token_ids=gen_ids[b],
                    first_token_id=gen_ids[b][0],
                    first_token_prob=float(first_probs[b]),
                    mean_nll=float(mean_nlls[b]),
                    keys=keys_b,
                )
            )
        return results

    @torch.inference_mode()
    def generate_batch(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 48,
        batch_size: int = 16,
        prompt_template: str | None = None,
    ) -> list[str]:
        """Canonical left-padded batched greedy decode (respects chat_mode, KV cache, and all EOS IDs)."""
        if not prompts:
            return []
        if max_new_tokens <= 0:
            return ["" for _ in prompts]
        pad_id = self._pad_token_id()
        outputs: list[str] = []

        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start : start + batch_size]
            id_seqs: list[list[int]] = []
            for p in chunk:
                text = prompt_template.format(prompt=p) if prompt_template is not None else p
                fmt = self.format_prompt(text)
                add_sp = self._add_special_tokens_for_formatted(fmt)
                raw_ids = self.tokenizer(fmt, add_special_tokens=add_sp)["input_ids"]
                seq = raw_ids[0].tolist() if hasattr(raw_ids, "ndim") and raw_ids.ndim == 2 else list(raw_ids)
                id_seqs.append([int(x) for x in seq])

            bs = len(id_seqs)
            max_len = max(len(s) for s in id_seqs)
            input_ids = torch.full((bs, max_len), pad_id, device=self.device, dtype=torch.long)
            attn_mask = torch.zeros((bs, max_len), device=self.device, dtype=torch.long)
            for b, seq in enumerate(id_seqs):
                pl = max_len - len(seq)
                input_ids[b, pl:] = torch.tensor(seq, device=self.device, dtype=torch.long)
                attn_mask[b, pl:] = 1
            pos_ids = (attn_mask.cumsum(dim=1) - 1).clamp_min(0)

            out = self.model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                use_cache=(max_new_tokens > 1),
            )
            gen, _, _ = self._greedy_decode_batch(
                out,
                attn_mask,
                pos_ids,
                max_new_tokens=max_new_tokens,
                include_eos_token=False,
            )

            for seq in gen:
                outputs.append(
                    self.tokenizer.decode(
                        seq, skip_special_tokens=True, clean_up_tokenization_spaces=False
                    ).strip()
                )
        return outputs

    @torch.inference_mode()
    def rank_candidates(
        self,
        prompt: str,
        candidates: Sequence[str],
        *,
        batch_size: int = 32,
        normalize_by_length: bool = True,
    ) -> list[tuple[str, float]]:
        """Rank candidate answers by log-probability ``log P(" " + cand | prompt)``.

        When ``normalize_by_length=True`` (default), divides total log-probability by
        the candidate's token length so shorter answers are not systematically favored
        over multi-token answers. Scores candidates in right-padded batches (exact
        causal equivalence to single-candidate scoring). Used for Dark Memory Check #3.
        """
        formatted = self.format_prompt(prompt)
        prompt_ids = list(
            self.tokenizer(
                formatted,
                add_special_tokens=self._add_special_tokens_for_formatted(formatted),
            )["input_ids"]
        )
        p_len = len(prompt_ids)
        pad_id = self._pad_token_id()

        cand_tok_list = [self.answer_token_ids(c) for c in candidates]
        scored: list[tuple[str, float]] = []

        valid_items = [(c, tids) for c, tids in zip(candidates, cand_tok_list) if tids]
        for c, tids in zip(candidates, cand_tok_list):
            if not tids:
                scored.append((c, float("-inf")))

        for start in range(0, len(valid_items), batch_size):
            chunk = valid_items[start : start + batch_size]
            bsz = len(chunk)
            max_m = max(len(tids) for _, tids in chunk)
            total_len = p_len + max_m

            input_ids = torch.full((bsz, total_len), pad_id, device=self.device, dtype=torch.long)
            attention_mask = torch.zeros((bsz, total_len), device=self.device, dtype=torch.long)
            prompt_t = torch.tensor(prompt_ids, device=self.device, dtype=torch.long)

            for b, (_, tids) in enumerate(chunk):
                m = len(tids)
                input_ids[b, :p_len] = prompt_t
                input_ids[b, p_len : p_len + m] = torch.tensor(tids, device=self.device, dtype=torch.long)
                attention_mask[b, : p_len + m] = 1

            logits = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
            pred_logits = logits[:, p_len - 1 : p_len - 1 + max_m].float()
            log_probs = torch.log_softmax(pred_logits, dim=-1)

            for b, (cand, tids) in enumerate(chunk):
                m = len(tids)
                target_t = torch.tensor(tids, device=self.device, dtype=torch.long)
                pos_t = torch.arange(m, device=self.device, dtype=torch.long)
                total_lp = float(log_probs[b, pos_t, target_t].sum().item())
                score = total_lp / m if normalize_by_length else total_lp
                scored.append((cand, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def hc_geometry(self) -> dict[str, Any]:
        """Return hyper-connection, PLE, and QSA geometry metadata for this model."""
        geo = hc_geometry(self.model)
        geo["num_hidden_layers"] = self.num_layers
        return geo

    def forward_with_differentiable_patch(
        self,
        prompts: Sequence[str],
        subjects: Sequence[str],
        *,
        patch_layer: int | None = None,
        patch_vectors: torch.Tensor | None = None,
        patch_mode: Literal["add", "replace", "blend"] = "add",
        patch_span: Literal["last", "all"] = "last",
        patch_alpha: float = 1.0,
        write_locus: WriteLocus = "bundle",
        position: PatchPosition = "subject",
        readout_layer: int = -1,
        return_logits: bool = False,
        use_checkpoint: bool = False,
    ) -> dict[str, Any]:
        """Differentiable prefill forward through frozen host blocks with an autograd-safe patch hook.

        Unlike ``run_batch()``, this method does **not** disable autograd when ``patch_vectors`` is
        provided, allowing gradients from a downstream readout (such as Pure-JEPA hidden-state
        alignment at ``readout_layer`` or SFT logits when ``return_logits=True``) to flow back
        through frozen host layers ``patch_layer..readout_layer`` into ``patch_vectors`` while
        leaving every host weight untouched.

        When ``patch_vectors is None`` (e.g., extracting teacher readout targets), the pass runs
        under ``torch.no_grad()`` and exits early after ``readout_layer`` if ``not return_logits``.
        """
        if patch_span not in ("last", "all"):
            raise ValueError(f"Unknown patch_span: {patch_span!r}; expected 'last' or 'all'.")
        if patch_mode not in ("add", "replace", "blend"):
            raise ValueError(f"Unknown patch_mode: {patch_mode!r}; expected 'add', 'replace', or 'blend'.")
        if patch_mode == "blend" and not (0.0 <= patch_alpha <= 1.0):
            raise ValueError(f"patch_alpha must be in [0, 1] for patch_mode='blend', got {patch_alpha}")
        if position not in ("subject", "last"):
            raise ValueError(f"Unknown position: {position!r}")

        bsz = len(prompts)
        if bsz == 0:
            raise ValueError("prompts must be non-empty")
        if len(subjects) != bsz:
            raise ValueError(f"prompts ({bsz}) and subjects ({len(subjects)}) length mismatch")

        r_layer = self.num_layers if readout_layer == -1 else int(readout_layer)
        if not (1 <= r_layer <= self.num_layers):
            raise ValueError(f"readout_layer {readout_layer} resolved to {r_layer}, out of [1, {self.num_layers}]")

        if patch_vectors is not None:
            if patch_layer is None:
                raise ValueError("patch_layer must be provided when patch_vectors is not None")
            if not (1 <= int(patch_layer) <= self.num_layers):
                raise ValueError(f"patch_layer {patch_layer} out of [1, {self.num_layers}]")
            if patch_vectors.ndim != 2 or patch_vectors.shape[0] != bsz:
                raise ValueError(
                    f"Expected patch_vectors shape ({bsz}, d), got {tuple(patch_vectors.shape)}"
                )

        tok_lists: list[list[int]] = []
        raw_spans: list[tuple[int, int]] = []
        for p, s in zip(prompts, subjects):
            ids_i, st_i, en_i = self._tokenize_with_subject_span_ids(p, s)
            tok_lists.append(ids_i)
            if position == "last":
                last_i = len(ids_i) - 1
                raw_spans.append((last_i, last_i))
            else:
                raw_spans.append((st_i, en_i))

        max_len = max(len(t) for t in tok_lists)
        pad_id = self._pad_token_id()
        input_ids = torch.full((bsz, max_len), pad_id, device=self.device, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), device=self.device, dtype=torch.long)
        padded_pos = torch.zeros(bsz, device=self.device, dtype=torch.long)
        padded_spans: list[tuple[int, int]] = []
        suffix_mask = torch.zeros((bsz, max_len), device=self.device, dtype=torch.bool)
        for b, (t, (rs, re_pos)) in enumerate(zip(tok_lists, raw_spans)):
            pad_len = max_len - len(t)
            input_ids[b, pad_len:] = torch.tensor(t, device=self.device, dtype=torch.long)
            attention_mask[b, pad_len:] = 1
            st_b = pad_len + rs
            en_b = pad_len + re_pos
            padded_pos[b] = en_b
            padded_spans.append((st_b, en_b))
            if en_b + 1 < max_len:
                suffix_mask[b, en_b + 1 :] = True
            else:
                suffix_mask[b, max_len - 1] = True

        batch_arange = torch.arange(bsz, device=self.device, dtype=torch.long)
        handles: list[torch.utils.hooks.RemovableHandle] = []
        captured: dict[str, torch.Tensor] = {}

        def _apply_patch_tensor(h: torch.Tensor) -> torch.Tensor:
            assert patch_vectors is not None
            vt_d = patch_vectors.to(device=h.device, dtype=h.dtype)
            if vt_d.shape[1] != h.shape[-1]:
                raise ValueError(
                    f"patch_vectors width {vt_d.shape[1]} does not match locus {write_locus!r} width {h.shape[-1]}"
                )
            seq_len = h.shape[1]
            mask = torch.zeros((bsz, seq_len, 1), device=h.device, dtype=h.dtype)
            if patch_span == "last":
                ba = batch_arange.to(h.device) if batch_arange.device != h.device else batch_arange
                pp = padded_pos.to(h.device) if padded_pos.device != h.device else padded_pos
                mask[ba, pp, 0] = 1.0
                scattered = torch.zeros_like(h).index_put((ba, pp), vt_d)
            else:
                rows_idx: list[int] = []
                cols_idx: list[int] = []
                vals_idx: list[int] = []
                for b_i, (st_b, en_b) in enumerate(padded_spans):
                    for pos_j in range(st_b, en_b + 1):
                        rows_idx.append(b_i)
                        cols_idx.append(pos_j)
                        vals_idx.append(b_i)
                r_t = torch.tensor(rows_idx, device=h.device, dtype=torch.long)
                c_t = torch.tensor(cols_idx, device=h.device, dtype=torch.long)
                v_t = torch.tensor(vals_idx, device=h.device, dtype=torch.long)
                mask[r_t, c_t, 0] = 1.0
                scattered = torch.zeros_like(h).index_put((r_t, c_t), vt_d[v_t])

            alpha_f = float(patch_alpha)
            if patch_mode == "add":
                return h + alpha_f * scattered
            if patch_mode == "blend":
                return h * (1.0 - alpha_f * mask) + (alpha_f * scattered) * mask
            return h * (1.0 - mask) + scattered * mask

        if patch_vectors is not None and patch_layer is not None:
            blk = self.blocks[int(patch_layer) - 1]
            target_mod = resolve_block_sublayer(blk, write_locus)
            if write_locus == "x_in":
                def _pre_hook(_mod: torch.nn.Module, inp: tuple[Any, ...]) -> tuple[Any, ...]:
                    h0 = inp[0]
                    return (_apply_patch_tensor(h0),) + inp[1:]

                handles.append(target_mod.register_forward_pre_hook(_pre_hook))
            else:
                def _post_hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> Any:
                    h0 = out[0] if isinstance(out, tuple) else out
                    h_new = _apply_patch_tensor(h0)
                    return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

                handles.append(target_mod.register_forward_hook(_post_hook))

        def _readout_hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            captured["hidden"] = h
            if not return_logits and r_layer < self.num_layers:
                raise _EarlyStopForward()

        handles.append(self.blocks[r_layer - 1].register_forward_hook(_readout_hook))

        position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
        needs_grad = patch_vectors is not None and patch_vectors.requires_grad
        toggled_ckpt = False
        _is_ckpt = bool(
            getattr(self.model, "is_activation_checkpointing", None)
            if hasattr(self.model, "is_activation_checkpointing")
            else getattr(self.model, "is_gradient_checkpointing", False)
        )
        _enable_ckpt = getattr(self.model, "activation_checkpointing_enable", None) or getattr(
            self.model, "gradient_checkpointing_enable", None
        )
        _disable_ckpt = getattr(self.model, "activation_checkpointing_disable", None) or getattr(
            self.model, "gradient_checkpointing_disable", None
        )
        ckpt_training_restore: list[tuple[torch.nn.Module, bool]] = []
        if needs_grad and use_checkpoint and _enable_ckpt is not None and not _is_ckpt:
            try:
                _enable_ckpt(gradient_checkpointing_kwargs={"use_reentrant": False})
                toggled_ckpt = True
            except TypeError:
                try:
                    _enable_ckpt()
                    toggled_ckpt = True
                except Exception:
                    toggled_ckpt = False
            except Exception:
                toggled_ckpt = False

        # transformers GradientCheckpointingLayer checks `self.gradient_checkpointing and self.training`;
        # flip `.training = True` ONLY on checkpointed containers/blocks (not child Dropout/Norm layers)
        if needs_grad and use_checkpoint and (toggled_ckpt or _is_ckpt):
            for mod in self.model.modules():
                if getattr(mod, "gradient_checkpointing", False) and not mod.training:
                    ckpt_training_restore.append((mod, mod.training))
                    mod.training = True

        out: Any = None
        ctx = torch.enable_grad() if needs_grad else torch.no_grad()
        try:
            with ctx:
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                )
        except _EarlyStopForward:
            pass
        finally:
            for h_rem in handles:
                h_rem.remove()
            for mod, orig_tr in ckpt_training_restore:
                mod.training = orig_tr
            if toggled_ckpt and _disable_ckpt is not None:
                _disable_ckpt()

        if "hidden" not in captured:
            raise RuntimeError(f"Failed to capture readout hidden state at layer {r_layer}")

        result: dict[str, Any] = {
            "hidden": captured["hidden"],
            "attention_mask": attention_mask,
            "subject_spans": padded_spans,
            "suffix_mask": suffix_mask,
            "readout_layer": r_layer,
        }
        if return_logits:
            result["logits"] = out.logits
        return result

    def unload(self) -> None:
        """Free GPU memory explicitly when cycling through multiple models."""
        del self.model
        del self.blocks
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@dataclass
class ExtractedKeys:
    """In-memory handle to extracted keys and recall flags for one model."""

    name: str
    model_id: str
    num_layers: int
    hidden_size: int
    layers: list[int]
    keys: dict[int, NDArray[np.float32]]  # layer -> (N, d)
    recalled: NDArray[np.bool_]  # (N,)
    metadata: dict[str, Any]

    def save(self, out_dir: str | Path) -> Path:
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        for layer, mat in self.keys.items():
            np.save(root / f"{self.name}-L{layer}.npy", mat.astype(np.float16))
        np.save(root / f"{self.name}-recall.npy", self.recalled.astype(bool))
        info = {
            **self.metadata,
            "name": self.name,
            "model_id": self.model_id,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "layers": self.layers,
            "num_facts": int(self.recalled.shape[0]),
            "recalled": int(self.recalled.sum()),
            "recall_rate": float(self.recalled.mean()) if len(self.recalled) else 0.0,
        }
        (root / f"{self.name}-info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        return root

    def adapter_kwargs(self) -> dict[str, Any]:
        """Prompt-formatting settings the states were extracted with (chat template, system prompt, prefix)."""
        kw: dict[str, Any] = {
            "chat_mode": bool(self.metadata.get("chat_mode", False)),
            "system_prompt": self.metadata.get("system_prompt"),
            "assistant_prefix": self.metadata.get("assistant_prefix") or "",
        }
        if self.metadata.get("prompt_prefix"):
            kw["prompt_prefix"] = str(self.metadata["prompt_prefix"])
        return kw

    def load_adapter(self, **kwargs: Any) -> HFModelAdapter:
        """Load this extraction's model with the same prompt formatting, so patches land on matching prompts."""
        return HFModelAdapter(self.model_id, **{**self.adapter_kwargs(), **kwargs})

    @classmethod
    def load(
        cls,
        out_dir: str | Path,
        name: str,
        *,
        layers: Sequence[int] | None = None,
    ) -> ExtractedKeys:
        root = Path(out_dir)
        info = json.loads((root / f"{name}-info.json").read_text(encoding="utf-8"))
        load_layers = list(layers) if layers is not None else list(info["layers"])
        keys = {
            int(l): np.load(root / f"{name}-L{l}.npy").astype(np.float32)
            for l in load_layers
        }
        recalled = np.load(root / f"{name}-recall.npy").astype(bool)
        return cls(
            name=name,
            model_id=str(info["model_id"]),
            num_layers=int(info["num_layers"]),
            hidden_size=int(info["hidden_size"]),
            layers=load_layers,
            keys=keys,
            recalled=recalled,
            metadata=info,
        )


def extract_keys_for_facts(
    adapter: HFModelAdapter,
    facts: Sequence[Fact],
    *,
    name: str,
    layers: Sequence[int] | None = None,
    out_dir: str | Path | None = None,
    batch_size: int = 32,
    match_mode: Literal["prefix", "contains", "first_clause"] | None = None,
    show_progress: bool = True,
    position: PatchPosition = "subject",
    exclude_positions: Sequence[int] | None = None,
) -> ExtractedKeys:
    """Extract hidden states across ``layers`` and direct-prompt recall flags.

    ``position="subject"`` (default) takes the last subject token, the entity
    key. ``position="last"`` takes the last prompt token, the answer state.
    When ``exclude_positions`` is provided (e.g. ``(0,)``), records each fact's
    subject-end token position and a boolean ``valid_position_mask`` in metadata.
    """
    from platos_key.utils import filter_position_mask

    target_layers = list(layers) if layers is not None else adapter.candidate_layers()
    eff_match: Literal["prefix", "contains", "first_clause"] = (
        match_mode if match_mode is not None else ("contains" if adapter.chat_mode else "prefix")
    )
    n = len(facts)
    d = adapter.hidden_size
    mats = {l: np.zeros((n, d), dtype=np.float32) for l in target_layers}
    recalled = np.zeros(n, dtype=bool)
    subject_positions: list[int] | None = None
    if exclude_positions is not None:
        subject_positions = []
        for f in facts:
            ids, _s0, s1 = adapter._tokenize_with_subject_span_ids(f.prompt, f.subject)
            subject_positions.append(int(len(ids) - 1 if position == "last" else s1))

    t0 = time.perf_counter()
    pbar = tqdm(total=n, desc=f"extract:{name}", disable=not show_progress)
    for start in range(0, n, batch_size):
        chunk = facts[start : start + batch_size]
        has_aliases = any(f.aliases for f in chunk)
        max_steps = (
            16
            if eff_match != "prefix"
            else max(adapter.steps_for(a) for f in chunk for a in (f.answer, *f.aliases))
        )
        results = adapter.run_batch(
            [f.prompt for f in chunk],
            [f.subject for f in chunk],
            max_new_tokens=max_steps,
            extract_layers=target_layers,
            early_stop_answers=None if (eff_match != "prefix" or has_aliases) else [f.answer for f in chunk],
            position=position,
        )
        for offset, (fact, res) in enumerate(zip(chunk, results)):
            idx = start + offset
            recalled[idx] = fact_matches(res.text, fact, match_mode=eff_match)
            assert res.keys is not None
            for l in target_layers:
                mats[l][idx] = res.keys[l].astype(np.float32)
        pbar.update(len(chunk))
    pbar.close()

    elapsed = round(time.perf_counter() - t0, 2)
    meta: dict[str, Any] = {
        "seconds": elapsed,
        "batch_size": batch_size,
        "position": position,
        "match_mode": eff_match,
        "chat_mode": bool(adapter.chat_mode),
        "system_prompt": getattr(adapter, "system_prompt", None),
        "assistant_prefix": getattr(adapter, "assistant_prefix", ""),
        "prompt_prefix": getattr(adapter, "prompt_prefix", ""),
    }
    if exclude_positions is not None and subject_positions is not None:
        valid_mask = filter_position_mask(subject_positions, exclude_positions=exclude_positions)
        meta["excluded_positions"] = [int(p) for p in exclude_positions]
        meta["subject_positions"] = subject_positions
        meta["valid_position_mask"] = [bool(v) for v in valid_mask.tolist()]
        meta["excluded_positions_count"] = int(np.sum(~valid_mask))

    extracted = ExtractedKeys(
        name=name,
        model_id=adapter.model_id,
        num_layers=adapter.num_layers,
        hidden_size=d,
        layers=target_layers,
        keys={l: m.astype(np.float32) for l, m in mats.items()},
        recalled=recalled,
        metadata=meta,
    )
    if out_dir is not None:
        extracted.save(out_dir)
    return extracted


@torch.inference_mode()
def extract_prompt_states(
    adapter: HFModelAdapter,
    prompts: Sequence[str],
    *,
    layers: Sequence[int] | None = None,
    position: Literal["last", "mean"] = "last",
    prompt_template: str | None = None,
    skip_first_token: bool = True,
    exclude_positions: Sequence[int] | None = None,
    batch_size: int = 32,
    max_length: int | None = None,
    show_progress: bool = False,
) -> dict[int, NDArray[np.float32]]:
    """Extract batched prefill-only hidden states for arbitrary prompts (no subjects/labels needed).

    Ideal for fitting traffic-matched alignment maps or GPA hubs on unlabeled prompts
    (e.g., safety / prompt-injection probes at ~2/3 depth) or general prompt sets.

    Args:
        adapter: Loaded ``HFModelAdapter``.
        prompts: Sequence of raw prompt strings.
        layers: 1-indexed layers to capture (default: ``[round(2/3 * num_layers)]``).
        position: ``"last"`` (final prompt token) or ``"mean"`` (mean over non-pad tokens,
            skipping token 0 by default so BOS / attention-sink spikes do not swamp the mean).
        prompt_template: Optional Python format template containing ``{prompt}``
            (e.g., ``"User input: {prompt}\\nIntent:"``).
        skip_first_token: When ``position="mean"`` and a sequence has length > 1, skip
            the first token (index 0) to avoid attention-sink / BOS domination.
        batch_size: Prefill batch size.
        max_length: Optional maximum token length (truncates from the right if set).
        show_progress: Show a tqdm progress bar.

    Returns:
        Dict mapping each 1-indexed layer to a float32 array of shape ``(len(prompts), hidden_size)``.
    """
    if position not in ("last", "mean"):
        raise ValueError(f"Unknown position {position!r}; expected 'last' or 'mean'.")
    target_layers = (
        [int(l) for l in layers]
        if layers is not None
        else [max(1, min(adapter.num_layers, round(2 * adapter.num_layers / 3)))]
    )
    for l_idx in target_layers:
        if not (1 <= l_idx <= adapter.num_layers):
            raise ValueError(f"extract layer {l_idx} out of [1, {adapter.num_layers}]")

    n = len(prompts)
    d = adapter.hidden_size
    out = {l: np.zeros((n, d), dtype=np.float32) for l in target_layers}
    if n == 0:
        return out

    pad_id = adapter._pad_token_id()
    pbar = tqdm(total=n, desc="extract_prompts", disable=not show_progress)

    for start in range(0, n, batch_size):
        chunk = prompts[start : start + batch_size]
        id_seqs: list[list[int]] = []
        for raw in chunk:
            text = prompt_template.format(prompt=raw) if prompt_template is not None else raw
            formatted = adapter.format_prompt(text)
            add_special = adapter._add_special_tokens_for_formatted(formatted)
            ids = list(adapter.tokenizer(formatted, add_special_tokens=add_special)["input_ids"])
            if max_length is not None and len(ids) > max_length:
                if adapter.chat_mode:
                    # Truncate user content before wrapping so the chat-template assistant suffix stays intact.
                    content_ids = list(adapter.tokenizer(text, add_special_tokens=False)["input_ids"])
                    keep = max(0, len(content_ids) - (len(ids) - max_length))
                    for _ in range(3):
                        short_text = adapter.tokenizer.decode(
                            content_ids[:keep],
                            skip_special_tokens=False,
                            clean_up_tokenization_spaces=False,
                        )
                        formatted = adapter.format_prompt(short_text)
                        add_special = adapter._add_special_tokens_for_formatted(formatted)
                        ids = list(adapter.tokenizer(formatted, add_special_tokens=add_special)["input_ids"])
                        if len(ids) <= max_length or keep == 0:
                            break
                        keep = max(0, keep - (len(ids) - max_length))
                    if len(ids) > max_length:
                        ids = ids[-max_length:]
                else:
                    ids = ids[:max_length]
            id_seqs.append(ids)

        max_len = max(len(s) for s in id_seqs)
        bs = len(id_seqs)
        input_ids = torch.full((bs, max_len), pad_id, device=adapter.device, dtype=torch.long)
        attn_mask = torch.zeros((bs, max_len), device=adapter.device, dtype=torch.long)
        pad_lens: list[int] = []
        for b, seq in enumerate(id_seqs):
            pl = max_len - len(seq)
            pad_lens.append(pl)
            input_ids[b, pl:] = torch.tensor(seq, device=adapter.device, dtype=torch.long)
            attn_mask[b, pl:] = 1
        pos_ids = (attn_mask.cumsum(dim=1) - 1).clamp_min(0)

        captured: dict[int, NDArray[np.float32]] = {}
        handles: list[torch.utils.hooks.RemovableHandle] = []
        for l_idx in target_layers:
            def _make_cap(l_num: int):
                def _cap(_mod: torch.nn.Module, _inp: Any, mod_out: Any) -> None:
                    h = (mod_out[0] if isinstance(mod_out, tuple) else mod_out).detach().to(torch.float32)
                    if position == "last":
                        captured[l_num] = h[:, -1, :].cpu().numpy()
                    else:
                        rows = []
                        excl = (
                            {int(p) for p in exclude_positions}
                            if exclude_positions is not None
                            else ({0} if skip_first_token else set())
                        )
                        for b in range(bs):
                            seq_start = pad_lens[b]
                            seq_len = max_len - seq_start
                            keep_idx = [
                                seq_start + rel for rel in range(seq_len) if rel not in excl
                            ]
                            if not keep_idx:
                                keep_idx = [max_len - 1]
                            rows.append(h[b, keep_idx, :].mean(dim=0).cpu().numpy())
                        captured[l_num] = np.stack(rows, axis=0)

                return _cap

            handles.append(adapter.blocks[l_idx - 1].register_forward_hook(_make_cap(l_idx)))

        try:
            adapter.model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                use_cache=False,
            )
        finally:
            for h in handles:
                h.remove()

        for l_idx in target_layers:
            out[l_idx][start : start + bs] = captured[l_idx]
        pbar.update(bs)

    pbar.close()
    return out
