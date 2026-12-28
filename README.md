# Plato's Key for Humans

**Closed-form cross-model representation alignment, donor-absent entity sidecars, permanent weight consolidation, zero-label probe transfer, and KV/cross-modal bridges for local LLMs.**

[![CI](https://github.com/StephenGenusa/platos-key-for-humans/actions/workflows/ci.yml/badge.svg)](https://github.com/StephenGenusa/platos-key-for-humans/actions/workflows/ci.yml)
[![PyPI](https://badgen.net/pypi/v/platos-key-for-humans)](https://pypi.org/project/platos-key-for-humans/)
[![Hugging Face Space: Live Demo](https://badgen.net/badge/%F0%9F%A4%97%20Space/Live%20Demo/ff9d00)](https://huggingface.co/spaces/StephenGenusa/platos-key-demo)
[![Hugging Face Hub: platos-key-maps](https://img.shields.io/badge/%F0%9F%A4%97%20Hub-platos--key--maps-ffd21e.svg)](https://huggingface.co/datasets/StephenGenusa/platos-key-maps)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-green.svg)](./LICENSE)

`platos-key-for-humans` is a Python library and CLI for transferring factual knowledge, linear probes, steering directions, KV caches, and sensory representations across different frozen LLM families (such as `Llama-3`, `Mistral`, `Qwen2.5`, and `Gemma`) without fine-tuning the recipient model.

![Plato's Key sidecar demo](docs/assets/platos_key_demo.gif)

---

## Core Capabilities

- **Donor-Absent Entity-Memory Sidecars (`SubjectDeltaBank`, `SidecarService`):** Distill hundreds of thousands of long-tail entities from one or more donor LLMs into a compact `int4`/`int8` `.npz` bank, match mentions via a fast Aho–Corasick trie (`SubjectMatcher`), inject mapped deltas only when an in-hook uncertainty gate fires, and serve behind an OpenAI-compatible `/v1/chat/completions` endpoint (`platos-key serve`).
- **Closed-Form Alignment Maps & Extraction Hygiene (`maps.py`, `utils.py`, `distill.py`):** Orthogonal Procrustes, read-aware per-coordinate scaling, soft spectral whitening, orthogonal-residual dampening (`OrthogonalDampedMap`), deviation-norm-matched Ridge (`DeviationNormRidgeMap`), Bures–Wasserstein optimal linear transport, full-rank streaming anchor fitting (`SufficientStats`, `fit_full_rank_anchors`), no-BOS neutral prefix decoupling (`neutral_prefix="auto"`), and single-coordinate outlier clamping.
- **Multi-Layer Trajectory Alignment & Multi-Donor Ensembling (`trajectory.py`, `bridge.py`):** Align and patch contiguous multi-layer bands (`TrajectoryMap`, `TrajectoryBridge`) with RoPE-preserving earlier-subject token masking (`mask_earlier_subject_tokens=True`), post-average norm-matched multi-donor pooling (`pool_mapped_states`, `SubjectDeltaBank.merge(mode="post_norm_matched")`), and disjoint-entity hub verification (`validate_hub_disjoint`).
- **Permanent Donor-Free Weight Consolidation (`consolidate.py`):** Bake mapped multi-layer knowledge directly into MLP `down_proj` weights sequentially via closed-form Woodbury null-space updates (zero runtime hooks afterward), with Post-MLP-LayerNorm detection (`detect_post_mlp_layernorm`) and top-K Next-Token Diff KL transfer (`extract_next_token_diffs`, `apply_next_token_diff_kl`).
- **Zero-Label Probe Transfer & Steering Purification (`probes.py`):** Train a `MeanShiftProbe` (`gamma=1.0`) on one model family, fold it offline into a single target-space dot product, combine 3–5 depths (`MultiDepthProbe`) or multiple donor families (`lofo_average_probes`), recalibrate trigger thresholds on unlabeled target negatives (`calibrate_negative_threshold`), benchmark against a 95th-percentile random-direction null bar (`random_direction_auroc_bar`), and purify steering vectors via Gram–Schmidt `orthogonalize_topic`.
- **Unpaired Zero-Pair Alignment (`unpaired.py`):** Align shuffled, unpaired activation clouds using PCA whitening, symmetric FastICA, co-activation graph QAP, and coarse-to-fine mutual-NN Procrustes (`fit_unpaired_procrustes`), gated by an unsupervised Haar random-rotation confidence test (`unpaired_confidence_score`).
- **Prefix-KV Cassettes & Pre-RoPE Cross-Family KV Translation (`kv_cassette.py`, `kv_align.py`):** SHA-256-verified lossless `KVCassette` / `KVCassetteStore` hot-patching with zero-regression `BridgedCassetteRouter`, exact pre-RoPE inversion (`apply_rope` / `invert_rope`), private-variance-rejecting `TwoBlockPLSMap`, 3-bit unit-sphere KV packing (`quantize_unit_sphere_3bit`), and Words-Before-KV formatting.
- **Zero-Training Cross-Modal Bridges & Unlearning Auditing (`cross_modal.py`, `audit.py`):** Visual patch mean pooling + modality-gap `CentroidShiftMap` (`R_text + delta_mu`), early-depth `EarlySocketPlug` with cross-host transfer, `JacobianLensMap` unembedding pullback, and gradient-free 3-layer all-token `run_pk_audit` unlearning diagnosis.

---

## Install

```bash
pip install platos-key-for-humans
```

Or from source with `uv`:

```bash
uv sync --locked --python 3.12
```

---

## Quickstart: Serve a Pre-Built Entity Sidecar

```bash
# Launch an OpenAI-compatible sidecar server using a pre-built bank from Hugging Face Hub
platos-key serve \
  --bank-hub-file subject_banks/mlama_ens2_llama31_mistral7b_to_qwen25_3b_it_L12_int8.npz \
  --inhook-gate-hub-file gates/qwen25_3b_it_L12_inhook_gate.npz
```

Or distill a custom catalog in Python:

```bash
uv run python examples/02_distill_custom_catalog.py --tiny-cpu
```

---

## Empirical Validation Highlights (RTX 4090, CounterFact)

All metrics below are backed by committed reproducible scripts and self-describing JSON artifacts under `benchmarks/` (strict zero subject overlap between train/val/test and mandatory negative controls):

| Benchmark & Technique | Result | Controls / Baseline | Artifact |
|---|---|---|---|
| **No-BOS Neutral Prefix (`Qwen2.5-3B-Instruct`)** | **18/60 (30.0%)** | Raw no-prefix: 4/60 (6.7%) | [`alignment_maps_trajectory_pooling.json`](benchmarks/alignment_maps_trajectory_pooling.json) |
| **Full-Rank (`N=2,079`) vs. Low-Rank (`N=200`)** | **18/60 (30.0%)** | Low-rank: 4/60 (6.7%) | [`alignment_maps_trajectory_pooling.json`](benchmarks/alignment_maps_trajectory_pooling.json) |
| **`DeviationNormRidgeMap` (single layer)** | **22/60 (36.7%)**, Ret@1 0.976 | Random rot: 1/60, Shuffled: 0/60, Noise: 0/60 | [`alignment_maps_trajectory_pooling.json`](benchmarks/alignment_maps_trajectory_pooling.json) |
| **5-Layer `TrajectoryMap` + Earlier-Subject Mask** | **32/60 (53.3%)** | Unmasked band: 27/60 (45.0%), Random band: 2/60 | [`alignment_maps_trajectory_pooling.json`](benchmarks/alignment_maps_trajectory_pooling.json) |
| **3-Donor `post_norm_matched` Pooling** | **25/60 (41.7%)** | Unrescaled pool: 23/60 (38.3%) | [`alignment_maps_trajectory_pooling.json`](benchmarks/alignment_maps_trajectory_pooling.json) |
| **4-Model Disjoint GPA Hub (`validate_hub_disjoint`)** | **0.415 cos** | Leaky shared null 0.316 → disjoint null 0.044 | [`alignment_maps_trajectory_pooling.json`](benchmarks/alignment_maps_trajectory_pooling.json) |
| **Woodbury Consolidation (Donor-OFF, 0 hooks)** | **7/25 (28.0%)**, 96/100 retain | Baseline: 0/25, Shuffled: 1/25, Rand rot: 3/25 | [`consolidation_probes_kv_audit.json`](benchmarks/consolidation_probes_kv_audit.json) |
| **Next-Token Diff KL (`Qwen2.5-1.5B`, bf16)** | **KL 4.938 → 0.798** | `alpha=0` drift: `0.0` | [`consolidation_probes_kv_audit.json`](benchmarks/consolidation_probes_kv_audit.json) |
| **Zero-Label Probes (LOFO / 3-Layer MultiDepth)** | **0.789 / 0.803 AUROC** | Native target: 0.769; Calibrated FPR: 4.94% vs. 12.35% raw | [`consolidation_probes_kv_audit.json`](benchmarks/consolidation_probes_kv_audit.json) |
| **3-Bit Unit-Sphere KV Packing (`Qwen2.5-3B`)** | **0.920 cos @ 10.45×** vs. fp32 | Long-pos RoPE round-trip max err: `3.55e-15` | [`consolidation_probes_kv_audit.json`](benchmarks/consolidation_probes_kv_audit.json) |
| **3-Layer `PK-Audit` (`L11–L13`, `Qwen2.5-3B`)** | **`broken_key` (+PK 14/20)** | Baseline: 6/20, `+Random Q`: 4/20 | [`consolidation_probes_kv_audit.json`](benchmarks/consolidation_probes_kv_audit.json) |

---

## Examples

Every numbered demo supports a fast, zero-download `--tiny-cpu` mode (verified in CI by `tests/test_examples_smoke.py`) alongside live Hugging Face GPU execution:

| Script | What it demonstrates |
|---|---|
| [`examples/01_hub_sidecar_quickstart.py`](examples/01_hub_sidecar_quickstart.py) | Attach a pre-built Hub sidecar for entity grounding, multi-entity prompts, and coreference |
| [`examples/02_distill_custom_catalog.py`](examples/02_distill_custom_catalog.py) | Distill a custom entity catalog with inline aliases into a `SubjectDeltaBank` |
| [`examples/03_openai_sidecar_server.py`](examples/03_openai_sidecar_server.py) | Launch and query the local OpenAI-compatible sidecar HTTP server with hot-reload |
| [`examples/04_hygiene_and_advanced_maps.py`](examples/04_hygiene_and_advanced_maps.py) | No-BOS neutral prefix, outlier clamping, full-rank diagnostics, and 6 closed-form maps |
| [`examples/05_trajectory_band_and_pooling.py`](examples/05_trajectory_band_and_pooling.py) | Multi-layer `TrajectoryMap` / `TrajectoryBridge`, `SteeringVector`, 3-donor pooling, and disjoint hub validation |
| [`examples/06_woodbury_consolidation_and_diff_kl.py`](examples/06_woodbury_consolidation_and_diff_kl.py) | Permanent donor-free Woodbury null-space consolidation, Post-MLP-LN detection, and Next-Token Diff KL |
| [`examples/07_zero_label_probe_transfer.py`](examples/07_zero_label_probe_transfer.py) | Zero-label `MeanShiftProbe` / `MultiDepthProbe` porting, LOFO averaging, negative-only calibration, and Topic Orthogonalization |
| [`examples/08_unpaired_fastica_qap.py`](examples/08_unpaired_fastica_qap.py) | Zero-pair FastICA + co-activation QAP + mutual-NN Procrustes alignment with Haar null gating |
| [`examples/09_kv_cassettes_and_pre_rope_kv.py`](examples/09_kv_cassettes_and_pre_rope_kv.py) | Lossless Prefix-KV cassettes, bridged routing, pre-RoPE length generalization, Two-Block PLS, 3-bit packing, and Words-Before-KV |
| [`examples/10_cross_modal_bridges.py`](examples/10_cross_modal_bridges.py) | Visual `CentroidShiftMap`, `EarlySocketPlug` cross-host transfer, and `JacobianLensMap` pullback |
| [`examples/11_pk_audit_unlearning.py`](examples/11_pk_audit_unlearning.py) | Gradient-free 3-layer `PK-Audit` distinguishing poisoned keys, broken keys, erasure, and donor leakage |
| [`examples/21_winning_recipe_longtail_pipeline.py`](examples/21_winning_recipe_longtail_pipeline.py) | End-to-end long-tail 3-family ensemble sidecar pipeline with `int4` quantization and 1-pass gating |

---

## Development & Testing

```bash
uv run ruff check src/ tests/ examples/
uv run pytest -q
```

---

## Citation

```bibtex
@software{genusa_platos_key_for_humans_2026,
  author  = {Genusa, Stephen},
  title   = {Plato's Key: Independent Replication and Procrustes Alignment Toolkit},
  year    = {2026},
  version = {0.12.1},
  url     = {https://github.com/StephenGenusa/platos-key-for-humans}
}
```

Please also cite the original work this repository replicates and builds on:

```bibtex
@misc{cheng_platos_key_2026,
  author       = {Cheng, Vivien and Liu, Jerry and Yau, Morris and R{\'e}, Chris},
  title        = {Plato's Key},
  year         = {2026},
  month        = nov,
  howpublished = {Hazy Research blog, Stanford University},
  url          = {https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key}
}

@misc{vernij2026platosimprint,
  title        = {Plato's Imprint: Closed-Form Cross-Model Knowledge Transfer Across Language Models},
  author       = {Vernij, Nick},
  year         = {2026},
  month        = nov,
  howpublished = {Divergent Labs Technical Report},
  url          = {https://github.com/divergentlabsxyz/platos-imprint}
}

@misc{platonic_grafting_2026,
  title        = {Platonic Grafting: Plugging Capabilities Between Frozen LLMs},
  author       = {113636xfh},
  year         = {2026},
  month        = dec,
  howpublished = {Technical Report & Code (MIT License)},
  url          = {https://github.com/113636xfh/platonic-grafting}
}
```
