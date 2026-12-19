"""Demo 3: Local OpenAI-compatible sidecar HTTP server (`platos-key serve`, safetensors or `.gguf`, R16).

Mirrors README Quickstart #3. Launches a zero-extra-dependency `SidecarService` +
`ThreadingHTTPServer` in-process (or with `--serve-forever` to stay open), then queries:
  - `GET  /health` and `GET /v1/models`
  - `POST /v1/chat/completions` comparing `bypass_bank=True` vs. sidecar-enabled (plus SSE `stream=True`)
  - `POST /v1/sidecar/reload` (zero-downtime bank hot-reload)
  - `GET  /v1/sidecar/stats` (live match/gate/injection telemetry)

Supports both real HF/GGUF models and `--tiny-cpu` (zero downloads, runs in ~1s on CPU).

Run:
    uv run python examples/03_openai_sidecar_server.py --tiny-cpu
    uv run python examples/03_openai_sidecar_server.py --model Qwen/Qwen2.5-3B-Instruct
    uv run python examples/03_openai_sidecar_server.py --model /path/to/qwen2.5-3b-q4_k_m.gguf --serve-forever
"""

from __future__ import annotations

import argparse
import inspect
import json
import tempfile
import threading
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

import platos_key as pk


def _tiny_gpt2() -> pk.HFModelAdapter:
    torch.manual_seed(0)
    words = [
        "<pad>", "<eos>", "Who", "was", "Tell", "me", "about", "?", "Briefly", "describe",
        "Francisco", "Silvela", "Yorkfield", "Intel", "System:", "User:", "Assistant:",
    ]
    vocab = {w: i for i, w in enumerate(words)}
    tok_raw = Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    tok_raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tok_raw, pad_token="<pad>", eos_token="<eos>", bos_token="<eos>")
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_positions=64, n_embd=24, n_layer=3, n_head=4)).eval()
    ad = pk.HFModelAdapter.__new__(pk.HFModelAdapter)
    ad.model_id = "tiny-local-gpt2"
    ad.gguf_file = None
    ad.device = torch.device("cpu")
    ad.dtype = torch.float32
    ad.chat_mode = False
    ad.system_prompt = None
    ad.assistant_prefix = ""
    ad.prompt_prefix = ""
    ad.quantized = False
    ad.device_map = None
    ad.tokenizer = tok
    ad.model = model
    ad.blocks = model.transformer.h
    ad.num_layers = 3
    ad.base_hidden_size = 24
    ad.hc_count = 1
    ad.hidden_size = 24
    ad._cache_kwarg = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    return ad


def _post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    p = argparse.ArgumentParser(description="Demo 3: Local OpenAI-compatible sidecar HTTP server (R16)")
    p.add_argument("--tiny-cpu", action="store_true", help="Run zero-download self-contained CPU HTTP demo")
    p.add_argument("--bank", default=None, help="Local SubjectDeltaBank .npz path")
    p.add_argument(
        "--bank-hub-file",
        default="subject_banks/mlama_ens2_llama31_mistral7b_to_qwen25_3b_it_L12_int8.npz",
        help="Hub bank path if --bank is omitted",
    )
    p.add_argument("--model", default=None, help="HF model ID or direct local .gguf path")
    p.add_argument("--gguf-file", default=None, help="Optional .gguf filename inside a HF repo")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=0, help="Port (0 = ephemeral free port for demo)")
    p.add_argument("--serve-forever", action="store_true", help="Keep server running until Ctrl-C")
    p.add_argument("--local-only", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    tmp_ctx = tempfile.TemporaryDirectory() if args.tiny_cpu else None
    try:
        if args.tiny_cpu:
            assert tmp_ctx is not None
            recip = _tiny_gpt2()
            rng = np.random.default_rng(7)
            bank_path = Path(tmp_ctx.name) / "tiny_bank.npz"
            bank = pk.SubjectDeltaBank.from_deltas(
                ["Francisco Silvela", "Yorkfield"],
                rng.standard_normal((2, 24)).astype(np.float32) * 0.4,
                recipient_layer=2,
                storage="int8",
                alpha=0.80,
                confidence_threshold=0.99,
                recipient_model=recip.model_id,
                metadata={"aliases": {"Silvela": "Francisco Silvela"}},
            )
            bank.save(bank_path)
            max_tok = 4
        else:
            bank_path = Path(args.bank) if args.bank else None
            bank = pk.SubjectDeltaBank.load(bank_path) if bank_path else pk.from_hub(pk.DEFAULT_HUB_REPO, args.bank_hub_file)
            recip = pk.HFModelAdapter(
                args.model or bank.recipient_model,
                gguf_file=args.gguf_file,
                local_files_only=args.local_only,
            )
            max_tok = 64

        svc = pk.SidecarService(
            recip,
            bank,
            bank_path=bank_path,
            config=pk.SidecarConfig(
                mention_policy="all",
                alpha_schedule="power",
                alpha_gamma=0.5,
                default_max_tokens=max_tok,
                auto_reload=bank_path is not None,
            ),
        )
        server = pk.create_sidecar_server(svc, host=args.host, port=args.port)
        host, port = server.server_address[:2]
        base = f"http://{host}:{port}"

        if args.serve_forever:
            print(f"Serving {svc.model_name} with {len(bank)} entities at {base}/v1 (Ctrl-C to stop) ...")
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
                recip.unload()
            return

        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            print("GET /health ->", json.dumps(_get_json(f"{base}/health")))
            msgs = (
                [{"role": "user", "content": "Who was Silvela ?"}]
                if args.tiny_cpu
                else [
                    {"role": "system", "content": "You are a knowledgeable, concise assistant."},
                    {"role": "user", "content": "Briefly describe Francisco Silvela in 2 to 3 sentences."},
                ]
            )
            bio_ov = {} if args.tiny_cpu else {"gate": "nll_or_refusal", "confidence_threshold": 0.35, "alpha": 0.80}
            before = _post_json(
                f"{base}/v1/chat/completions",
                {"model": svc.model_name, "messages": msgs, "max_tokens": max_tok, "platos_key": {"bypass_bank": True}},
            )
            after = _post_json(
                f"{base}/v1/chat/completions",
                {"model": svc.model_name, "messages": msgs, "max_tokens": max_tok, "platos_key": bio_ov},
            )
            print("BEFORE (bypass_bank=True):", repr(before["choices"][0]["message"]["content"]))
            print("AFTER  (sidecar active):  ", repr(after["choices"][0]["message"]["content"]))
            print("Telemetry:", json.dumps(after["platos_key"]))
            if bank_path is not None:
                rel = _post_json(f"{base}/v1/sidecar/reload", {})
                print("POST /v1/sidecar/reload ->", json.dumps(rel))
            print("GET /v1/sidecar/stats ->", json.dumps(_get_json(f"{base}/v1/sidecar/stats"), indent=2))
        finally:
            server.shutdown()
            server.server_close()
            t.join(timeout=5)
            recip.unload()
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
