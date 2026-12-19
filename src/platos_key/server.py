"""Lightweight OpenAI-compatible local sidecar server for SubjectDeltaBank.

Zero extra runtime dependencies (stdlib ``http.server.ThreadingHTTPServer``).
Wraps a frozen local ``HFModelAdapter`` (Hugging Face safetensors or GGUF) with a
``SubjectDeltaBank`` and automatic Aho-Corasick ``SubjectMatcher``:

  - ``GET  /health``               Liveness + active model/bank metadata
  - ``GET  /v1/models``            OpenAI-compatible model listing
  - ``GET  /v1/sidecar/stats``     Live match/gate/injection telemetry & hot-reload count
  - ``POST /v1/sidecar/reload``    Atomic zero-downtime bank hot-reload from disk
  - ``POST /v1/chat/completions``  OpenAI-compatible single- and multi-turn chat (SSE ``stream`` supported)
  - ``POST /v1/completions``       OpenAI-compatible text completions (SSE ``stream`` supported)
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

from platos_key.matcher import ContextGateMode, ContextGatedMatcher, SubjectMatcher
from platos_key.model import HFModelAdapter
from platos_key.subject_bank import (
    AlphaSchedule,
    GateMode,
    InHookUncertaintyGate,
    PatchSpan,
    ServeMentionPolicy,
    SubjectDeltaBank,
)


@dataclass
class SidecarConfig:
    """Serving defaults for ``SidecarService``."""

    mention_policy: ServeMentionPolicy = "all"
    alpha: float | None = None
    gate: GateMode = "first_token_prob"
    confidence_threshold: float | None = None
    alpha_schedule: AlphaSchedule = "power"
    alpha_gamma: float = 0.5
    patch_span: PatchSpan = "last"
    default_max_tokens: int = 128
    prefix_mask: bool = False
    auto_reload: bool = False
    served_model_name: str | None = None
    context_gate_mode: ContextGateMode = "hybrid"
    context_gate_threshold: float | None = None
    case_sensitive_matcher: bool = False
    tiered_case_matcher: bool = False


def _extract_message_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p)
    return str(content)


def _format_chat_messages(adapter: HFModelAdapter, messages: Sequence[dict[str, Any]]) -> str:
    """Format an OpenAI ``messages`` list (single- or multi-turn) using the recipient tokenizer."""
    clean_msgs: list[dict[str, str]] = []
    for m in messages:
        role = str(m.get("role", "user")).strip() or "user"
        text = _extract_message_text(m.get("content", ""))
        clean_msgs.append({"role": role, "content": text})

    if not clean_msgs:
        raise ValueError("messages must contain at least one message.")

    if getattr(adapter.tokenizer, "chat_template", None):
        formatted = adapter.tokenizer.apply_chat_template(
            clean_msgs,
            tokenize=False,
            add_generation_prompt=True,
        )
        return str(formatted) + (getattr(adapter, "assistant_prefix", "") or "")

    lines: list[str] = []
    for m in clean_msgs:
        role_label = m["role"].capitalize()
        lines.append(f"{role_label}: {m['content']}")
    lines.append(f"Assistant: {getattr(adapter, 'assistant_prefix', '') or ''}")
    return "\n".join(lines)


class SidecarService:
    """Thread-safe entity-memory sidecar wrapping one recipient adapter and hot-reloadable bank."""

    def __init__(
        self,
        recipient: HFModelAdapter,
        bank: SubjectDeltaBank,
        *,
        bank_path: str | Path | None = None,
        config: SidecarConfig | None = None,
        matcher: SubjectMatcher | None = None,
        context_gate: ContextGatedMatcher | None = None,
        inhook_gate: InHookUncertaintyGate | None = None,
    ) -> None:
        if bank.hidden_size != recipient.hidden_size:
            raise ValueError(
                f"Bank hidden_size {bank.hidden_size} != recipient hidden_size {recipient.hidden_size}"
            )
        if not (1 <= bank.recipient_layer <= recipient.num_layers):
            raise ValueError(
                f"Bank recipient_layer {bank.recipient_layer} out of range 1..{recipient.num_layers}"
            )
        self.recipient = recipient
        self.bank = bank
        self.bank_path = Path(bank_path) if bank_path is not None else None
        self.config = config or SidecarConfig()
        self.matcher = (
            matcher
            if matcher is not None
            else bank.build_matcher(
                case_sensitive=self.config.case_sensitive_matcher,
                tiered_case=self.config.tiered_case_matcher,
            )
        )
        self.context_gate = context_gate
        self.inhook_gate = inhook_gate
        if self.context_gate is not None:
            self.context_gate.matcher = self.matcher
        self._lock = threading.Lock()
        self._bank_mtime_ns: int | None = (
            self.bank_path.stat().st_mtime_ns
            if self.bank_path is not None and self.bank_path.exists()
            else None
        )
        self._started_at = time.time()

        # Live telemetry counters
        self._total_requests = 0
        self._matched_requests = 0
        self._injected_requests = 0
        self._bypassed_requests = 0
        self._total_latency_ms = 0.0
        self._bank_reloads = 0
        self._matched_counter: Counter[str] = Counter()
        self._fired_counter: Counter[str] = Counter()
        self._entity_stats: dict[str, Any] = self.bank.entity_stats(self.matcher)
        self._firing_estimate: dict[str, Any] | None = None

    def estimate_firing(self, *, sample_size: int = 500, seed: int = 42, batch_size: int = 32) -> dict[str, Any]:
        """Run a fast model-specific firing-rate probe on this recipient and cache the result."""
        with self._lock:
            est = self.bank.estimate_firing(
                self.recipient,
                sample_size=sample_size,
                seed=seed,
                alpha=self.config.alpha,
                alpha_schedule=self.config.alpha_schedule,
                alpha_gamma=self.config.alpha_gamma,
                binary_tau=float(
                    self.config.confidence_threshold
                    if self.config.confidence_threshold is not None
                    else (self.bank.confidence_threshold if self.bank.confidence_threshold is not None else 0.70)
                ),
                batch_size=batch_size,
                matcher=self.matcher,
            )
            self._firing_estimate = est
            return dict(est)

    @property
    def model_name(self) -> str:
        return self.config.served_model_name or self.recipient.model_id or self.bank.recipient_model or "platos-key"

    def _maybe_auto_reload_locked(self) -> None:
        if not self.config.auto_reload or self.bank_path is None:
            return
        if not self.bank_path.exists():
            return
        mtime = self.bank_path.stat().st_mtime_ns
        if self._bank_mtime_ns is None or mtime != self._bank_mtime_ns:
            self._reload_locked(self.bank_path)

    def _reload_locked(self, target_path: Path) -> dict[str, Any]:
        new_bank = SubjectDeltaBank.load(target_path)
        if new_bank.hidden_size != self.recipient.hidden_size:
            raise ValueError(
                f"Bank hidden_size ({new_bank.hidden_size}) != recipient hidden_size ({self.recipient.hidden_size})."
            )
        if not (1 <= new_bank.recipient_layer <= self.recipient.num_layers):
            raise ValueError(
                f"Bank recipient_layer ({new_bank.recipient_layer}) out of [1, {self.recipient.num_layers}]."
            )
        self.bank = new_bank
        self.bank_path = target_path
        self._bank_mtime_ns = target_path.stat().st_mtime_ns
        self.matcher = new_bank.build_matcher(
            case_sensitive=self.config.case_sensitive_matcher,
            tiered_case=self.config.tiered_case_matcher,
        )
        if self.context_gate is not None:
            self.context_gate.matcher = self.matcher
        self._bank_reloads += 1
        self._entity_stats = new_bank.entity_stats(self.matcher)
        self._firing_estimate = None
        return {
            "reloaded": True,
            "bank_path": str(target_path),
            "subjects": len(new_bank),
            "loaded_entities": self._entity_stats["loaded_entities"],
            "nonzero_delta_entities": self._entity_stats["nonzero_delta_entities"],
            "matcher_reachable_entities": self._entity_stats["matcher_reachable_entities"],
            "aliases": len(new_bank.aliases),
            "recipient_layer": new_bank.recipient_layer,
            "bytes_per_entry": new_bank.bytes_per_entry,
            "reload_count": self._bank_reloads,
        }

    def reload_bank(self, path: str | Path | None = None) -> dict[str, Any]:
        """Atomically reload the ``SubjectDeltaBank`` and rebuild ``SubjectMatcher``."""
        target = Path(path) if path is not None else self.bank_path
        if target is None:
            raise ValueError("No bank_path configured; pass a path to reload_bank().")
        with self._lock:
            return self._reload_locked(target)

    def health(self) -> dict[str, Any]:
        with self._lock:
            payload: dict[str, Any] = {
                "status": "ok",
                "model": self.model_name,
                "gguf_file": getattr(self.recipient, "gguf_file", None),
                "recipient_layer": self.bank.recipient_layer,
                "bank_subjects": len(self.bank),
                "loaded_entities": self._entity_stats["loaded_entities"],
                "nonzero_delta_entities": self._entity_stats["nonzero_delta_entities"],
                "matcher_reachable_entities": self._entity_stats["matcher_reachable_entities"],
                "bank_aliases": len(self.bank.aliases),
                "bank_storage": self.bank.storage,
                "bytes_per_entry": self.bank.bytes_per_entry,
                "ram_mb": self._entity_stats["ram_mb"],
                "uptime_seconds": round(time.time() - self._started_at, 2),
            }
            if self._firing_estimate is not None:
                payload["firing_estimate"] = self._firing_estimate
            return payload

    def stats(self) -> dict[str, Any]:
        with self._lock:
            n = max(1, self._total_requests)
            payload: dict[str, Any] = {
                "model": self.model_name,
                "uptime_seconds": round(time.time() - self._started_at, 2),
                "total_requests": self._total_requests,
                "matched_requests": self._matched_requests,
                "injected_requests": self._injected_requests,
                "bypassed_requests": self._bypassed_requests,
                "match_rate": round(self._matched_requests / n, 4) if self._total_requests else 0.0,
                "inject_rate": round(self._injected_requests / n, 4) if self._total_requests else 0.0,
                "unique_entities_matched": len(self._matched_counter),
                "unique_entities_fired": len(self._fired_counter),
                "mean_latency_ms": round(self._total_latency_ms / n, 2) if self._total_requests else 0.0,
                "bank_reloads": self._bank_reloads,
                "top_matched_subjects": [
                    {"subject": s, "count": c} for s, c in self._matched_counter.most_common(10)
                ],
                "top_fired_subjects": [
                    {"subject": s, "count": c} for s, c in self._fired_counter.most_common(10)
                ],
                "bank": {
                    "subjects": len(self.bank),
                    "loaded_entities": self._entity_stats["loaded_entities"],
                    "nonzero_delta_entities": self._entity_stats["nonzero_delta_entities"],
                    "matcher_reachable_entities": self._entity_stats["matcher_reachable_entities"],
                    "aliases": len(self.bank.aliases),
                    "storage": self.bank.storage,
                    "recipient_layer": self.bank.recipient_layer,
                    "bytes_per_entry": self.bank.bytes_per_entry,
                    "ram_mb": self._entity_stats["ram_mb"],
                },
                "defaults": {
                    "mention_policy": self.config.mention_policy,
                    "alpha": self.config.alpha if self.config.alpha is not None else self.bank.alpha,
                    "gate": self.config.gate,
                    "alpha_schedule": self.config.alpha_schedule,
                    "alpha_gamma": self.config.alpha_gamma,
                    "patch_span": self.config.patch_span,
                    "confidence_threshold": (
                        self.config.confidence_threshold
                        if self.config.confidence_threshold is not None
                        else self.bank.confidence_threshold
                    ),
                    "auto_reload": self.config.auto_reload,
                },
            }
            if self._firing_estimate is not None:
                payload["firing_estimate"] = self._firing_estimate
            return payload

    def _run_formatted_prompt(
        self,
        formatted_prompt: str,
        *,
        max_tokens: int,
        overrides: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        ov = overrides or {}
        bypass = bool(ov.get("bypass_bank", False))
        mention_policy: ServeMentionPolicy = ov.get("mention_policy", self.config.mention_policy)
        alpha = ov.get("alpha", self.config.alpha)
        gate: GateMode = ov.get("gate", self.config.gate)
        alpha_schedule: AlphaSchedule = ov.get("alpha_schedule", self.config.alpha_schedule)
        alpha_gamma = float(ov.get("alpha_gamma", self.config.alpha_gamma))
        patch_span: PatchSpan = ov.get("patch_span", self.config.patch_span)
        tau = ov.get(
            "confidence_threshold",
            self.config.confidence_threshold
            if self.config.confidence_threshold is not None
            else self.bank.confidence_threshold,
        )

        t0 = time.perf_counter()
        with self._lock:
            self._maybe_auto_reload_locked()
            orig_chat_mode = self.recipient.chat_mode
            orig_prefix = self.recipient.prompt_prefix
            try:
                # Prompt is already formatted (raw or chat-templated); avoid double-templating
                self.recipient.chat_mode = False
                self.recipient.prompt_prefix = ""
                if bypass:
                    r = self.recipient.run_batch(
                        [formatted_prompt],
                        [formatted_prompt[-1:] or " "],
                        max_new_tokens=max_tokens,
                        position="last",
                    )[0]
                    text = r.text.strip()
                    matched_subjects: list[str] = []
                    matched_span: str | None = None
                    injected = False
                    used_alpha = 0.0
                    p1 = float(r.first_token_prob) if r.first_token_prob is not None else 0.0
                    in_bank = False
                else:
                    sr = self.bank.serve_prompts(
                        self.recipient,
                        [formatted_prompt],
                        matcher=self.matcher,
                        context_gate=self.context_gate,
                        context_gate_mode=ov.get("context_gate_mode", self.config.context_gate_mode),
                        context_gate_threshold=ov.get("context_gate_threshold", self.config.context_gate_threshold),
                        mention_policy=mention_policy,
                        max_new_tokens=max_tokens,
                        alpha=alpha,
                        confidence_threshold=tau,
                        gate=gate,
                        inhook_gate=self.inhook_gate,
                        alpha_schedule=alpha_schedule,
                        alpha_gamma=alpha_gamma,
                        patch_span=patch_span,
                        batch_size=1,
                        prefix_mask=self.config.prefix_mask,
                        return_before=False,
                    )[0]
                    text = sr.after
                    matched_subjects = [s.strip() for s in sr.subject.split(",") if s.strip()]
                    matched_span = sr.matched_span
                    injected = bool(sr.injected)
                    used_alpha = float(sr.alpha)
                    p1 = float(sr.first_token_prob)
                    in_bank = bool(sr.in_bank)
            finally:
                self.recipient.chat_mode = orig_chat_mode
                self.recipient.prompt_prefix = orig_prefix

            latency_ms = (time.perf_counter() - t0) * 1000.0
            self._total_requests += 1
            self._total_latency_ms += latency_ms
            if bypass:
                self._bypassed_requests += 1
            if in_bank:
                self._matched_requests += 1
                for s in matched_subjects:
                    self._matched_counter[s] += 1
            if injected:
                self._injected_requests += 1
                for s in matched_subjects:
                    self._fired_counter[s] += 1

            prompt_tokens = len(
                self.recipient.tokenizer(
                    formatted_prompt,
                    add_special_tokens=self.recipient._add_special_tokens_for_formatted(formatted_prompt),
                )["input_ids"]
            )
            completion_tokens = len(self.recipient.tokenizer(text, add_special_tokens=False)["input_ids"])

            telemetry = {
                "matched_subjects": matched_subjects,
                "matched_span": matched_span,
                "in_bank": in_bank,
                "injected": injected,
                "bypassed": bypass,
                "alpha": round(used_alpha, 4),
                "gate": gate,
                "alpha_schedule": alpha_schedule,
                "first_token_prob": round(p1, 4),
                "layer": self.bank.recipient_layer,
                "latency_ms": round(latency_ms, 2),
                "bank_reloads": self._bank_reloads,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            }
            return text, telemetry

    def complete_chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        platos_key_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute an OpenAI ``/v1/chat/completions`` request (single- or multi-turn)."""
        formatted = _format_chat_messages(self.recipient, messages)
        n_tok = int(max_tokens) if max_tokens is not None else self.config.default_max_tokens
        text, tel = self._run_formatted_prompt(
            formatted,
            max_tokens=max(1, n_tok),
            overrides=platos_key_overrides,
        )
        p_tok = int(tel.pop("prompt_tokens"))
        c_tok = int(tel.pop("completion_tokens"))
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
            },
            "platos_key": tel,
        }

    def complete_text(
        self,
        prompt: str,
        *,
        max_tokens: int | None = None,
        platos_key_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute an OpenAI ``/v1/completions`` request."""
        n_tok = int(max_tokens) if max_tokens is not None else self.config.default_max_tokens
        text, tel = self._run_formatted_prompt(
            prompt,
            max_tokens=max(1, n_tok),
            overrides=platos_key_overrides,
        )
        p_tok = int(tel.pop("prompt_tokens"))
        c_tok = int(tel.pop("completion_tokens"))
        return {
            "id": f"cmpl-{uuid.uuid4().hex[:24]}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": self.model_name,
            "choices": [
                {
                    "index": 0,
                    "text": text,
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
            },
            "platos_key": tel,
        }


def create_sidecar_server(
    service: SidecarService,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> ThreadingHTTPServer:
    """Create a ``ThreadingHTTPServer`` exposing OpenAI-compatible + sidecar endpoints."""

    class _SidecarHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # keep quiet in tests and concise CLI operation

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def _send_sse(self, events: list[dict[str, Any]]) -> None:
            chunks = [f"data: {json.dumps(ev)}\n\n".encode("utf-8") for ev in events]
            chunks.append(b"data: [DONE]\n\n")
            body = b"".join(chunks)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("JSON body must be an object.")
            return obj

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(HTTPStatus.OK, service.health())
                return
            if path == "/v1/models":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": service.model_name,
                                "object": "model",
                                "created": int(service._started_at),
                                "owned_by": "platos-key",
                            }
                        ],
                    },
                )
                return
            if path == "/v1/sidecar/stats":
                self._send_json(HTTPStatus.OK, service.stats())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown endpoint: {path}"}})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": f"Invalid JSON: {exc}"}})
                return

            try:
                if path == "/v1/sidecar/reload":
                    res = service.reload_bank(body.get("bank_path"))
                    self._send_json(HTTPStatus.OK, res)
                    return

                if path == "/v1/chat/completions":
                    messages = body.get("messages")
                    if not isinstance(messages, list) or not messages:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "`messages` must be a non-empty list."}})
                        return
                    max_tok = body.get("max_completion_tokens", body.get("max_tokens"))
                    overrides = body.get("platos_key") if isinstance(body.get("platos_key"), dict) else None
                    resp = service.complete_chat(messages, max_tokens=max_tok, platos_key_overrides=overrides)
                    if bool(body.get("stream", False)):
                        content = resp["choices"][0]["message"]["content"]
                        ev1 = {
                            "id": resp["id"],
                            "object": "chat.completion.chunk",
                            "created": resp["created"],
                            "model": resp["model"],
                            "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}],
                            "platos_key": resp["platos_key"],
                        }
                        ev2 = {
                            "id": resp["id"],
                            "object": "chat.completion.chunk",
                            "created": resp["created"],
                            "model": resp["model"],
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        }
                        self._send_sse([ev1, ev2])
                    else:
                        self._send_json(HTTPStatus.OK, resp)
                    return

                if path == "/v1/completions":
                    prompt = body.get("prompt")
                    if isinstance(prompt, list):
                        prompt = prompt[0] if prompt else ""
                    if not isinstance(prompt, str) or not prompt:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "`prompt` must be a non-empty string."}})
                        return
                    max_tok = body.get("max_tokens")
                    overrides = body.get("platos_key") if isinstance(body.get("platos_key"), dict) else None
                    resp = service.complete_text(prompt, max_tokens=max_tok, platos_key_overrides=overrides)
                    if bool(body.get("stream", False)):
                        ev = {
                            "id": resp["id"],
                            "object": "text_completion",
                            "created": resp["created"],
                            "model": resp["model"],
                            "choices": [{"index": 0, "text": resp["choices"][0]["text"], "finish_reason": "stop"}],
                            "platos_key": resp["platos_key"],
                        }
                        self._send_sse([ev])
                    else:
                        self._send_json(HTTPStatus.OK, resp)
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown endpoint: {path}"}})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})

    return ThreadingHTTPServer((host, int(port)), _SidecarHandler)
