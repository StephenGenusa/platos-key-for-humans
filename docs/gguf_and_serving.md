# GGUF Loading & Local OpenAI-Compatible Sidecar Serving

Plato's Key lets you attach a frozen, donor-absent `SubjectDeltaBank` (`0.80–2.13 KiB/entity` `int4`, or `1.5–4.0 KiB/entity` `int8`) to a local LLM — loaded from either standard Hugging Face safetensors or single-file `.gguf` weights — and expose it behind a drop-in OpenAI-compatible HTTP API with zero extra runtime dependencies, optional `--tiered-case` / `--context-gate` polysemy defense, and true 1-pass `--inhook-gate` uncertainty gating.

---

## 1. Loading `.gguf` Models in `HFModelAdapter`

Install the optional `gguf` reader package (`transformers` already supports GGUF dequantization natively into PyTorch modules, so all residual-stream extraction and single-layer patching hooks work unchanged):

```bash
pip install gguf
# or: uv pip install gguf
```

### Direct local `.gguf` file

Pass the `.gguf` file path directly to `HFModelAdapter` (or `--model` on the CLI). `HFModelAdapter` automatically splits `/path/to/model-q4_k_m.gguf` into `(parent_dir, filename)` and forwards `gguf_file=` to `AutoTokenizer`, `AutoConfig`, and `AutoModelForCausalLM`:

```python
import platos_key as pk

recip = pk.HFModelAdapter("/path/to/qwen2.5-3b-instruct-q4_k_m.gguf", chat_mode=True)
bank = pk.from_hub(
    "StephenGenusa/platos-key-maps",
    "subject_banks/mlama_ens2_llama31_mistral7b_to_qwen25_3b_it_L12_int8.npz",
)
res = bank.serve(recip, "Who was Francisco Silvela?", max_new_tokens=96, gate="nll_or_refusal")
print(res.after)
```

### Hugging Face Hub `.gguf` repository

Or pass the Hugging Face repo ID plus `gguf_file=` (or `--gguf-file` on the CLI):

```python
recip = pk.HFModelAdapter(
    "Qwen/Qwen2.5-3B-Instruct-GGUF",
    gguf_file="qwen2.5-3b-instruct-q4_k_m.gguf",
    chat_mode=True,
)
```

> **Note on quantization & speed:** `transformers`' GGUF loader dequantizes GGUF tensors into PyTorch `bf16`/`fp16` on load (so VRAM usage matches standard half-precision PyTorch, or combine with `--load-in-4bit` on safetensors if you want lower VRAM). For native quantized `llama.cpp` inference speed, see the native hook blueprint in [Section 3](#3-native-speed-backend-blueprint-llamacpp--vllm).

---

## 2. OpenAI-Compatible Sidecar Server (`platos-key serve`)

`platos-key serve` wraps a frozen local model + `SubjectDeltaBank` + automatic Aho-Corasick `SubjectMatcher` behind a zero-extra-dependency stdlib `ThreadingHTTPServer`.

### Launch from a Hugging Face Hub sidecar or a local custom bank

```bash
# Serve the v0.9.0 flagship 376K-entity int4 sidecar + 1-pass InHookUncertaintyGate + tiered case-matching
platos-key serve \
  --bank-hub-file subject_banks/longtail_ens3_gemma4_12b_llama31_mistral7b_to_qwen25_3b_it_L12_int4.npz \
  --inhook-gate-hub-file gates/qwen25_3b_it_L12_inhook_gate.npz \
  --tiered-case \
  --mention-policy all \
  --port 8080

# Or serve a local custom bank with automatic hot-reload (--watch), --context-gate, and a local .gguf model
platos-key serve \
  --bank ./my_domain_bank.npz \
  --model /path/to/qwen2.5-3b-instruct-q4_k_m.gguf \
  --tiered-case \
  --alpha-schedule power \
  --alpha-gamma 0.5 \
  --mention-policy all \
  --watch \
  --port 8080
```

### Endpoints

| Method & Path | Purpose |
| --- | --- |
| `GET /health` | Liveness, active model, GGUF filename (if any), layer, subject/alias counts, uptime |
| `GET /v1/models` | OpenAI-compatible model listing |
| `POST /v1/chat/completions` | Single- and multi-turn OpenAI chat completions (supports `stream: true` SSE and per-request `platos_key` overrides) |
| `POST /v1/completions` | OpenAI text completions (supports `stream: true` SSE) |
| `POST /v1/sidecar/reload` | Atomic zero-downtime bank hot-reload from disk (rebuilds `SubjectMatcher`, rejects incompatible layer/hidden-size banks safely) |
| `GET /v1/sidecar/stats` | Live match rate, injection rate, bypass count, latency, reload count, and top matched entities |

### Query with `curl` or the OpenAI Python SDK

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-3B-Instruct",
    "messages": [
      {"role": "user", "content": "Tell me about Francisco Silvela."},
      {"role": "assistant", "content": "Francisco Silvela was a Spanish politician."},
      {"role": "user", "content": "What political role is he best remembered for?"}
    ],
    "max_tokens": 96
  }'
```

Every completion response includes a `platos_key` telemetry object showing which entities matched (including across earlier turns and persisted aliases), whether the confidence gate fired, the effective `alpha`, and latency:

```json
"platos_key": {
  "matched_subjects": ["Francisco Silvela"],
  "matched_span": "Francisco Silvela",
  "in_bank": true,
  "injected": true,
  "bypassed": false,
  "alpha": 0.6124,
  "gate": "first_token_prob",
  "alpha_schedule": "power",
  "first_token_prob": 0.4132,
  "layer": 12,
  "latency_ms": 48.1
}
```

### Per-Request Overrides & A/B Bypass

Pass an optional `"platos_key"` object in any `/v1/chat/completions` or `/v1/completions` payload to override `bypass_bank`, `alpha`, `gate`, `alpha_schedule`, `alpha_gamma`, `confidence_threshold`, or `mention_policy` for that single request (handy for live before-vs.-after comparisons without restarting):

```json
{
  "model": "Qwen/Qwen2.5-3B-Instruct",
  "messages": [{"role": "user", "content": "Who was Francisco Silvela?"}],
  "platos_key": {"bypass_bank": true}
}
```

### Zero-Downtime Hot-Reload

Either launch with `--watch` (checks the `.npz` file's `mtime_ns` automatically before serving each request) or trigger an explicit reload after running `platos-key distill`:

```bash
curl -X POST http://127.0.0.1:8080/v1/sidecar/reload -H "Content-Type: application/json" -d '{}'
# Or swap to a new bank file path on disk:
curl -X POST http://127.0.0.1:8080/v1/sidecar/reload \
  -H "Content-Type: application/json" \
  -d '{"bank_path": "/path/to/updated_bank.npz"}'
```

---

## 3. Native-Speed Backend Blueprint (`llama.cpp` & `vLLM`)

Why can a `SubjectDeltaBank` run inside a native C++/CUDA engine with **nearly zero code complexity and zero decode-loop changes**? Because Plato's Imprint only ever performs **one additive residual-stream edit at a single early-mid layer `L` during prompt prefill**:

$$h^{(L)}_{t} \leftarrow h^{(L)}_{t} + \alpha \cdot \Delta_{\text{subject}} \qquad \text{for } t \in \mathcal{T}_{\text{subject}}$$

Every subsequent layer `L+1 … N` and every autoregressive decode step (`t > T_prompt`) runs completely untouched on the engine's normal quantized kernels and KV cache.

### A. `vLLM` (PyTorch / CUDA — smallest integration surface)

1. **Prefill-only forward hook:** Register a standard PyTorch `register_forward_hook` on `model.model.layers[L - 1]` inside a custom `vLLM` worker extension (`--worker-extension-cls`).
2. **Batch metadata handoff:** Before `execute_model`, run `SubjectMatcher` in Python on the incoming prompt strings to produce a compact list of `(flat_token_idx, delta_vec_fp16)` pairs for prefill tokens only (decode tokens are skipped because `is_prefill == False` / `num_tokens == 1`).
3. **Hook body (~6 lines of PyTorch):** During prefill, add `alpha * delta_vec` in-place to `hidden_states[flat_token_idx]` at layer `L`.
4. **Optional gating:** For `alpha_schedule="power"` or `first_token_prob` gating, either (i) run a 1-token unsteered prefill pass only when a prompt matches the bank (amortized zero overhead on unmatched prompts), or (ii) use `gate="prefill_delta_ratio"` / ungated `power` when single-pass latency is paramount.

### B. `llama.cpp` / `ggml` (C++ / native Q4_K_M quantized speed)

1. **Where the residual stream lives:** In `llama.cpp` (`src/llama-graph.cpp`), each decoder block ends with the post-FFN residual add tensor named `l_out-{L-1}` (shape `[d_model, n_tokens]`).
2. **Hook mechanism without forking kernels:** `llama_context_params` exposes `cb_eval` (`ggml_backend_sched_eval_callback`), invoked by `ggml_backend_sched` right after each tensor node finishes executing.
3. **Callback logic:**
   - Ignore all nodes except `strcmp(t->name, target_layer_name) == 0` and only when `ask == false` (post-compute) and `n_tokens > 1` (prefill batch; decode tokens have `n_tokens == 1` and are untouched).
   - For each matched `(token_pos, subject_id)` in the active prefill batch, dequantize the single `int8` vector `scale * q_int8` (`2–4 KiB`, cached in host/device RAM) and add `alpha * delta` to column `token_pos` of `l_out-{L-1}` (via `ggml_backend_tensor_get` / `ggml_backend_tensor_set` or a tiny 1-block CUDA/Metal `axpy` kernel).
4. **Token-span lookup:** `llama_tokenize()` produces exact token IDs and offsets; `SubjectMatcher` runs on the UTF-8 prompt string in microseconds before `llama_decode()`, mapping character spans to prefill token indices `token_pos` (all tokens of the subject span, or the final subject token).
5. **Memory & latency profile:** A 10,000-entity `int8` bank adds `~20–40 MB` of RAM and `<0.1 ms` of prefill work — preserving 100% of `llama.cpp`'s native Q4_K_M / Q8_0 token-generation throughput.
