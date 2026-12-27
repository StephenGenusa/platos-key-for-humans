# Plato's Key — Donor-Absent Entity Sidecars

Build and serve compact entity-memory sidecars for local LLMs using closed-form cross-model alignment.

[![CI](https://github.com/StephenGenusa/platos-key-for-humans/actions/workflows/ci.yml/badge.svg)](https://github.com/StephenGenusa/platos-key-for-humans/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/platos-key-for-humans.svg?label=pypi)](https://pypi.org/project/platos-key-for-humans/)
[![Hugging Face Space: Live Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Space-Live%20Demo-ff9d00.svg)](https://huggingface.co/spaces/StephenGenusa/platos-key-demo)
[![Hugging Face Hub: platos-key-maps](https://img.shields.io/badge/%F0%9F%A4%97%20Hub-platos--key--maps-ffd21e.svg)](https://huggingface.co/datasets/StephenGenusa/platos-key-maps)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-green.svg)](./LICENSE)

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


