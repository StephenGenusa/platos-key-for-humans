# Adaptive Local & Hugging Face Distillation Pipeline (`platos-key pipeline`)

The adaptive pipeline (`src/platos_key/runtime.py` + `src/platos_key/pipeline.py`) extends `platos-key` so the **exact same workflow** runs:

- **100% locally** on a single consumer GPU (e.g., `24 GB` RTX 4090),
- **100% on Hugging Face Jobs** (`rtx-pro-6000*` / `h200*` / `a100*`) for `35B–500B+` recipients and donors (with automatic pre-quantized FP8/FP4 Blackwell/Hopper routing, exact `model.safetensors.index.json` shard sizing, `hc_mult` / `engram_layer_ids` detection, and pre-installed PyTorch CUDA 12.8 containers), or
- **Hybrid** — cheap stages (`catalog`, `7B–12B` donors, CPU `merge`) on your local workstation and heavy `70B–123B+` donor extractions fanned out in parallel via `hf jobs run`, all syncing through one private Hugging Face staging dataset repo.

---

## 1. Canonical `.npz` Naming & Matching Schema

Every artifact is stored as a pickle-free (`allow_pickle=False`) compressed NumPy `.npz` archive with both **self-identifying filenames** and **strict embedded JSON provenance** (`recipient_model`, `recipient_layer`, `donor_model`, `donor_layer`, `catalog_sha256`, `prompt_fingerprint`):

| Prefix | Store Directory | Filename Pattern | Purpose & Reusability |
| --- | --- | --- | --- |
| **`R_`** | `recipients/` | `R_<Model>_L<Lr>_<catalog>.npz` | Recipient calibration + catalog states + optional baseline `confidence_scores`. Computed **once** per `(recipient, layer, catalog)`. |
| **`D_`** | `donors/` | `D_<Model>_L<Ld>_<catalog>.npz` | Reusable raw donor states. Extract a `70B` or `123B` donor **once**, then mint banks for *any* number of different recipients without re-loading the donor! |
| **`B_`** | `bridges/` | `B_D_<Donor>_L<Ld>-to-R_<Recip>_L<Lr>_<method>.npz` | Fitted closed-form or Cayley-Stiefel (`teacherkl` / `jepa`) `Bridge` artifact. |
| **`D_...-to-R_...`** | `banks/` | `D_<Donor>_L<Ld>-to-R_<Recip>_L<Lr>_<method>_<storage>.npz` | Standalone, immediately servable single-donor `SubjectDeltaBank` (also published to `--publish-space` for future remixing/testing). |
| **`R_..._<mix6>`** | `banks/` | `R_<Recip>_L<Lr>_<method>_<storage>_<mix6>.npz` + `.md` | Final merged, consensus-pruned, recipient-gap-pruned `SubjectDeltaBank` (with 6-hex sorted donor-mix hash) plus a plain-text Markdown sidecar listing every donor, recipe, and serve command. |
| **`G_`** | `gates/` | `G_R_<Recip>_L<Lr>_inhook.npz` | Recipient's 1-pass `InHookUncertaintyGate` fitted automatically via `--stage gate` (from `--gate-prompts` or `--jepa-refine` `student_prompt` pairs) and shared across every bank targeting `R_<Recip>_L<Lr>`. |

### Example Layout for `Qwen/Qwen4-35B-A3B@12`

```text
<work_dir or HF staging dataset repo>/
  recipients/
    R_Qwen4-35B-A3B_L12_longtail356k.npz
  donors/
    D_gemma-4-31B_L22_longtail356k.npz
    D_Llama-3.3-70B-Instruct_L24_longtail356k.npz
    D_Mistral-Large-Instruct-2411_L28_longtail356k.npz
  bridges/
    B_D_Llama-3.3-70B-Instruct_L24-to-R_Qwen4-35B-A3B_L12_teacherkl.npz
    ...
  banks/
    D_gemma-4-31B_L22-to-R_Qwen4-35B-A3B_L12_teacherkl_int8.npz
    D_Llama-3.3-70B-Instruct_L24-to-R_Qwen4-35B-A3B_L12_teacherkl_int8.npz
    D_Mistral-Large-Instruct-2411_L28-to-R_Qwen4-35B-A3B_L12_teacherkl_int8.npz
    R_Qwen4-35B-A3B_L12_teacherkl_int4_a3f91c.npz
    R_Qwen4-35B-A3B_L12_teacherkl_int4_a3f91c.md
  gates/
    G_R_Qwen4-35B-A3B_L12_inhook.npz
```

### Strict Compatibility Checks (Never Silently Merge Mismatched Banks)

`discover_matching_banks()` and `run_merge_stage()` validate **both** the filename key (`R_<Recip>_L<Lr>`) **and** internal `.npz` metadata:
- `recipient_model` and `recipient_layer` must match exactly.
- `catalog_sha256` must match across all merged banks (mismatched catalogs raise `ValueError`).
- `prompt_fingerprint` (`chat_mode`, `system_prompt`, `recipient_prompt_prefix`) must match across all merged banks.
- Local filesystem paths passed as `--recipient` or `--donor` are automatically normalized to basename-only slugs so personal directory paths never leak into filenames or Hub uploads.

---

## 2. Automatic Local vs. Hugging Face Adaptation (`RuntimeProfile`)

When `--mode auto` (the default) is used, `RuntimeProfile.detect()` inspects environment variables (`HF_JOB_ID`, `SPACE_ID`, `HF_ENDPOINT_JOB`), GPU count, per-GPU VRAM, `bf16` support, and free disk space:

| Setting | Local Workstation (`1× 24 GB` GPU) | HF Single Large GPU (`80–141 GB`) | HF Multi-GPU (`2×/4× A100/H100`) |
| --- | --- | --- | --- |
| **Detected `mode`** | `local` | `hf` | `hf` |
| **Precision (`model_load_kwargs`)** | `bf16` for ≤ `12B` early-exit; automatic `4-bit` for larger donors | Native `bf16` up to `123B` early-exit on H200 (`4-bit` on 80 GB if needed) | Native `bf16` with `device_map="auto"` |
| **Partial-shard download** | Off when disk ≥ 120 GB (reuses local HF cache) | **On** (`download_early_exit_shards` fetches only `embed_tokens` + `layers 0..L-1`, rewrites a filtered `model.safetensors.index.json`, and skips pruning on packed-PLE / looped architectures) | **On** |
| **Post-donor weight eviction** | Temporary shard dirs always cleaned; local HF cache preserved | Temporary shard dirs cleaned immediately after uploading `.npz` to staging repo | Same |
| **Extraction batch / chunk size** | `bs=64`, persistent chunks of `25,000` under `.checkpoints/` | `bs=128–256`, persistent chunks of `50,000` under `.checkpoints/` | `bs=128–256`, persistent chunks of `50,000` |
| **Artifact store** | `LocalStore(work_dir)` | `HFStagingStore(staging_repo)` (private HF dataset repo) | `HFStagingStore(staging_repo)` |

Override auto-detection explicitly at any time with `--mode local` or `--mode hf`, `--load-in-4bit`, `--batch-size`, or `--chunk-size`.

---

## 3. The 3-Stage Anti-Degradation Term Funnel

Especially for strong recipients (like `7B`–`35B` models), **catalog hygiene is the primary lever separating net factual lift from collateral degradation**:

1. **Stage 1 — Clean Lexical Net (`curate_longtail_catalog` / `--curate` / `--exclude-subjects`):** Multi-word Title-Case proper nouns and technical identifiers only; strips single-word common dictionary nouns, duplicate entries, and explicitly excluded head entities (`--exclude-subjects head_entities.txt`).
2. **Stage 2 — Cross-Family Donor Consensus (`--min-agreement 0.50`):** Keeps only entities where independent donor families agree (`mean_pairwise_cos >= 0.50`), automatically discarding donor hallucinations without labels. Duplicate `donor_key` banks are rejected to prevent self-merging.
3. **Stage 3 — Head-Entity Exclusion + 1-Pass Runtime Gate (Recommended Default) & Optional Offline Confidence Pruning (`--max-recipient-confidence`):**
   - For `35B+` chat recipients, the cleanest and cheapest strategy is **`--exclude-subjects <head_entities.txt>`** (keeps early-exit layer loading enabled in Stage 1) paired with **`--stage gate`** (1-pass `InHookUncertaintyGate` at serving time). Make sure `--gate-prompts` contains a balanced mix of **known and unknown** entities in your target chat format rather than a narrow single-template set.
   - Optional **`--max-recipient-confidence`** runs `default_recipient_confidence_scorer` (a raw non-chat completion probe `"<entity> is a"` to avoid assistant opening-token bias) and prunes confidently known entities at merge time, but note that it requires loading the full recipient model (`include_full_model=True`, disabling early-exit shard savings in Stage 1).

---

## 4. Usage Recipes

### Recipe A: 100% Local Run (Single RTX 4090)

```bash
platos-key pipeline run \
  --recipient Qwen/Qwen2.5-3B-Instruct@12 --chat \
  --donor google/gemma-4-12B@22 \
  --donor meta-llama/Llama-3.1-8B@10 \
  --donor mistralai/Mistral-7B-v0.1@12 \
  --catalog longtail_356k.tsv --catalog-name longtail356k \
  --calibration-subjects mlama_cal.txt \
  --jepa-refine mlama_notes.jsonl --jepa-objective teacher_kl \
  --min-agreement 0.50 --clip-quantile 0.95 --storage int4 \
  --work-dir runs/pipeline_qwen3b
```

### Recipe B: Hybrid Local + Hugging Face Jobs Fan-Out (`70B–123B+` Donors)

1. Stage inputs (`--upload-inputs`) and generate ready-to-run `hf jobs run` commands sized automatically per donor (optionally run `platos-key pipeline preflight ...` first to inspect exact disk & VRAM budgets):

```bash
platos-key pipeline hf-cmd --upload-inputs \
  --recipient Qwen/Qwen4-35B-A3B@12 --chat \
  --donor google/gemma-4-31B@22 \
  --donor meta-llama/Llama-3.3-70B-Instruct@24 \
  --donor mistralai/Mistral-Large-Instruct-2411@28 \
  --catalog longtail_356k.tsv --catalog-name longtail356k \
  --staging-repo <your-hf-user>/platos-key-staging \
  --min-agreement 0.50 --max-recipient-confidence 0.75 --storage int4
```

2. Run the recipient stage once (locally or on HF), fan out each `--stage donor` job in parallel on HF GPUs (each job auto-downloads only layers `0..L-1`, pushes `D_...npz` + `B_...npz` + `D_...-to-R_...npz` to your private staging repo, and evicts temporary shards), then fuse all matching banks on CPU in seconds:

```bash
# Inspect all matched artifacts for Qwen4-35B-A3B@L12 (use --fast on HF to avoid downloading .npz files):
platos-key pipeline list \
  --recipient Qwen/Qwen4-35B-A3B@12 \
  --staging-repo <your-hf-user>/platos-key-staging --fast

# Merge all verified compatible D_*-to-R_Qwen4-35B-A3B_L12_teacherkl_*.npz banks on CPU:
platos-key pipeline merge \
  --recipient Qwen/Qwen4-35B-A3B@12 \
  --catalog-name longtail356k \
  --method teacher_kl \
  --staging-repo <your-hf-user>/platos-key-staging \
  --min-agreement 0.50 --max-recipient-confidence 0.75 --storage int4
```

### Recipe C: Reusing an Expensive `70B` / `123B` Donor Across a Second Recipient

Because raw donor states are persisted at `donors/D_Llama-3.3-70B-Instruct_L24_longtail356k.npz`, pointing `platos-key pipeline run` at a second recipient (e.g., `--recipient Qwen/Qwen2.5-3B-Instruct@12`) with the same `--catalog-name` and `--staging-repo` automatically sets `reused_donor_states=True` and **never reloads or re-extracts the 70B donor**.

### Recipe D: Python SDK

```python
from pathlib import Path
import platos_key as pk

profile = pk.RuntimeProfile.detect(mode="auto", staging_repo="your-user/platos-key-staging")
store = pk.build_artifact_store(work_dir="runs/pipeline", staging_repo=profile.staging_repo)

cfg = pk.PipelineConfig(
    recipient_model="Qwen/Qwen4-35B-A3B",
    recipient_layer=12,
    donors=[
        ("google/gemma-4-31B", 22),
        ("meta-llama/Llama-3.3-70B-Instruct", 24),
        ("mistralai/Mistral-Large-Instruct-2411", 28),
    ],
    catalog_path=Path("longtail_356k.tsv"),
    catalog_name="longtail356k",
    chat_mode=True,
    min_agreement=0.50,
    max_recipient_confidence=0.75,
    merged_storage="int4",
)
report = pk.run_pipeline(cfg, store, stage="all", profile=profile)
print(report["merge"]["merged_rel_path"])
```

---

## 5. CLI Subcommand Reference

- `platos-key pipeline preflight` — Estimate exact GPU VRAM (`bf16` vs `4-bit` floor + JEPA backward) and peak disk requirements (`shards + states + persistent .checkpoints/`) before downloading weights. Pass `--hf-hardware` to query `HfApi.list_jobs_hardware()` for live HF flavor VRAM/RAM/ephemeral disk capacities, automatic disk-aware flavor upgrades, wall-clock duration, and low/expected/high USD cost estimates.
- `platos-key pipeline stage-inputs` — Upload local catalog, calibration, aliases, exclusion, gate-prompt, and JEPA note files into `<staging-repo>/catalogs/` before launching remote HF Jobs (`--staging-repo-type dataset|space`).
- `platos-key pipeline run` — Execute `--stage all|recipient|donor|merge|gate` with automatic Local/HF adaptation, pre-flight checks (`--skip-preflight` to override), `--curate`, `--exclude-subjects`, `--jepa-refine`, `--gate-prompts`, `--max-recipient-confidence`, and live `stderr` step/chunk progress + elapsed time + substep/overall ETAs.
- `platos-key pipeline merge` — Auto-discover, verify, consensus-prune, recipient-gap-prune, held-out out-of-sample calibration-`q95` clip (preventing in-sample residual shrinkage on `d=8192` frontier donors), and fuse compatible `D_*-to-R_<Recip>_L<Lr>` banks into `banks/R_<Recip>_L<Lr>_<method>_<storage>_<mix6>.npz` + companion `.md` sidecar (supports `--method` and `--prompt-fingerprint`).
- `platos-key eval-bank` — Model-agnostic 3-suite evaluator for any built `SubjectDeltaBank` + optional `InHookUncertaintyGate`: runs natural-overlap PopQA (Title-Case & Lowercase) with matched-alpha deranged shuffled controls and subject-clustered 95% bootstrap CIs, blinded randomized `Meta-Llama-3-8B-Instruct` ultra-rare biography judging (single-step locally or split `--skip-bio-judge` → `--judge-only`), and ARC/HellaSwag + WikiText safety checks, persisting a self-describing JSON under `benchmarks/`.
- `platos-key pipeline list` — List and parse all staged `R_`, `D_`, `B_`, `D_...-to-R_`, `R_..._<mix6>` (`.npz`/`.md`), and `G_` artifacts (`--fast` for filename-only remote listing without downloading `.npz` files).
- `platos-key pipeline hf-cmd` — Print portable pre-installed PyTorch CUDA 12.8 (`pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime`), flavor-sized `hf jobs run` commands for cloud fan-out (supports `--package-spec` and `--upload-inputs`).
- `platos-key pipeline hf-run` — End-to-end cloud orchestrator: queries live HF Jobs hardware & pricing (using exact index shard fractions, pre-quantization FP8/FP4 arch routing, `hc_mult`, and `engram_layer_ids`), supports recipient-only runs (omit `--donor`), enforces `--max-cost-usd` and interactive confirmation (or `--yes` / `--dry-run`), stages inputs, allocates right-sized hardware per stage, runs the full DAG (`recipient` → parallel `donor` + `gate` → `merge` or `--merge-locally`) with live UTC `start`/`end` timestamps + ETAs, writes `hf_jobs_manifest.json` (with `submitted_at`/`ended_at`/`scheduling_seconds`/`running_seconds`/`actual_cost_usd`), and publishes the merged bank (`R_..._<mix6>.npz` + `.md`), all individual single-donor banks (`D_...-to-R_...npz`), and gate (`G_...npz`) to `--publish-space <owner>/<space>`.
