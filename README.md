# Plato's Key — Donor-Absent Entity Sidecars

Build and serve compact entity-memory sidecars for local LLMs using closed-form cross-model alignment.

This is the trimmed, product-facing version of my Plato's Key research project. It keeps only the parts demonstrated to be useful: the donor-absent `SubjectDeltaBank`, the calibration `Bridge`, the entity matcher, and the OpenAI-compatible sidecar server.

![Plato's Key sidecar demo](docs/assets/platos_key_demo.gif)

## What it does

- Build a sidecar from one or more donor LLMs and a catalog of entities.
- Pack hundreds of thousands of entity deltas into an `int4`/`int8` `.npz` sidecar.
- Match entities in prompts with a fast Aho–Corasick trie.
- Inject mapped donor hidden states only when the recipient is uncertain.
- Serve via `platos-key serve` with an OpenAI-compatible `/v1/chat/completions` endpoint.

## Install

```bash
uv sync --locked --python 3.12
```

## Quickstart

```bash
# Use a pre-built sidecar from the Hugging Face hub
platos-key serve \
  --bank-hub-file subject_banks/mlama_ens2_llama31_mistral7b_to_qwen25_3b_it_L12_int8.npz \
  --inhook-gate-hub-file gates/qwen25_3b_it_L12_inhook_gate.npz
```

See `examples/01_hub_sidecar_quickstart.py` and `examples/02_distill_custom_catalog.py`.


