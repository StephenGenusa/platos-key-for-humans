---
title: Plato's Key — Donor-Absent Entity Sidecar Demo
emoji: 🔑
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.23.0
python_version: "3.12"
app_file: app.py
suggested_hardware: zero-a10g
license: mit
short_description: 356K donor-absent entity sidecar for Qwen2.5-3B (+0 tokens)
---

# Plato's Key — Donor-Absent Entity Sidecar Demo

Compare frozen **`Qwen/Qwen2.5-3B-Instruct`** side-by-side against the exact same frozen model paired with the pre-built **`355,888`-entity `int4` long-tail `SubjectDeltaBank` sidecar** (`321 MB`) from `StephenGenusa/platos-key-maps`:

- **Zero fine-tuning** (`0` host weights modified)
- **Zero extra prompt tokens** (`+0` tokens)
- **Donor-absent serving** (`0` donor models loaded at inference time)
- **Uncertainty-gated injection** (`+0.01%`, `1W/0L` across `7,809` ARC/HellaSwag items)

The Space separates **Dark Memory Recovery** presets (verified on both `bfloat16` and `float16` to trigger the sidecar and recover ground-truth facts) from **Safety Controls** (common facts and ordinary prose where the sidecar intentionally stays silent so `BEFORE` and `AFTER` stay identical).

Source code, CLI, and OpenAI-compatible sidecar server (`pip install platos-key-for-humans`): [github.com/StephenGenusa/platos-key-for-humans](https://github.com/StephenGenusa/platos-key-for-humans)
