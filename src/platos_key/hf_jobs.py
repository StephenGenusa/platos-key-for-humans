"""Live Hugging Face Jobs hardware/cost planner, automated DAG orchestrator,
Space artifact publisher, and real-time progress/ETA reporter.

Builds directly on ``platos_key.runtime`` and ``platos_key.pipeline`` using the
native ``huggingface_hub.HfApi`` Jobs API (``list_jobs_hardware``, ``run_job``,
``wait_for_job``, ``fetch_job_logs``) so one command can:

  1. Probe recipient + 1+ donor models without downloading weights,
  2. Query live HF Jobs hardware specs (VRAM, RAM, ephemeral disk, USD rates),
  3. Estimate per-stage & total disk, memory, wall-clock duration, and USD cost,
  4. Allocate right-sized hardware per stage and execute the full DAG
     (``recipient`` -> parallel ``donor`` + ``gate`` -> ``merge``), and
  5. Publish final merged banks (``R_..._<mix6>.npz`` + ``.md`` sidecar),
     individual single-donor banks (``D_...-to-R_...npz``), and gates (``G_...npz``)
     to a Hugging Face Space while keeping bulky ``R_``/``D_`` raw archives in
     the private HF Dataset staging repo.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Sequence, TextIO

from platos_key.distill import load_subject_catalog, proportional_layer
from platos_key.runtime import (
    ArtifactStore,
    HFHardwareFlavor,
    LocalStore,
    donor_key,
    donor_state_filename,
    ensure_hf_repo,
    estimate_params_billions,
    fetch_hf_jobs_hardware,
    gate_filename,
    merged_bank_filename,
    merged_bank_markdown_filename,
    meta_sidecar_filename,
    normalize_method_tag,
    probe_early_exit_shard_fraction,
    probe_model_metadata,
    recipient_state_filename,
    single_donor_bank_filename,
)

if TYPE_CHECKING:
    from platos_key.pipeline import PipelineConfig

CONTAINER_OVERHEAD_DISK_GB = 5.0
# Pre-installed Python 3.12 + PyTorch 2.11 + CUDA 12.8 + cuDNN 9 runtime (Ampere/Ada/Hopper/Blackwell);
# avoids downloading ~2.5 GB of torch/CUDA wheels on billed GPU time.
DEFAULT_HF_CUDA_IMAGE = "pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime"
DEFAULT_HF_PY312_IMAGE = DEFAULT_HF_CUDA_IMAGE
DEFAULT_HF_PACKAGE_SPEC = "platos-key-for-humans"

# Relative forward-pass throughput multipliers by GPU model family (1.0 ~= L4/T4 baseline)
_GPU_THROUGHPUT_MULT: tuple[tuple[str, float], ...] = (
    ("gb200", 7.0),
    ("b200", 6.5),
    ("h200", 5.5),
    ("h100", 5.0),
    ("rtx-pro-6000", 3.6),
    ("rtx pro 6000", 3.6),
    ("a100", 3.2),
    ("l40s", 2.4),
    ("l40", 2.1),
    ("a10g", 1.35),
    ("l4", 1.25),
    ("t4", 0.65),
)

_BLACKWELL_KEYS = ("rtx-pro-6000", "rtx pro 6000", "b200", "gb200", "b100", "b300")
_HOPPER_KEYS = ("h200", "h100")
_ADA_FP8_KEYS = ("l40s", "l40", "l4")


def _flavor_arch_str(flavor: HFHardwareFlavor) -> str:
    return f"{flavor.name} {flavor.gpu_model or ''}".lower()


def _is_blackwell_gpu(flavor: HFHardwareFlavor) -> bool:
    low = _flavor_arch_str(flavor)
    return flavor.gpu_count > 0 and any(k in low for k in _BLACKWELL_KEYS)


def _is_hopper_gpu(flavor: HFHardwareFlavor) -> bool:
    low = _flavor_arch_str(flavor)
    return flavor.gpu_count > 0 and any(k in low for k in _HOPPER_KEYS)


def _is_fp8_capable_gpu(flavor: HFHardwareFlavor) -> bool:
    low = _flavor_arch_str(flavor)
    return flavor.gpu_count > 0 and any(k in low for k in (*_BLACKWELL_KEYS, *_HOPPER_KEYS, *_ADA_FP8_KEYS))


# ---------------------------------------------------------------------------
# Live Progress & ETA Reporter (Shared by Local & HF Pipelines)
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    """Return the current UTC wall-clock time as compact ISO-8601 (``YYYY-MM-DDTHH:MM:SSZ``)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def format_duration(seconds: float | None) -> str:
    """Format seconds as a compact human-readable duration (e.g. ``1h 02m 05s``, ``3m 12s``, ``9s``)."""
    if seconds is None or seconds < 0.0:
        return "unknown"
    total = int(round(float(seconds)))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {mins:02d}m {secs:02d}s"
    if mins > 0:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


class PipelineProgress:
    """Real-time progress, elapsed-time, remaining-steps, and substep/overall ETA reporter.

    Writes human-readable status lines to ``stderr`` by default so CLI ``stdout`` remains clean JSON.
    """

    def __init__(
        self,
        total_steps: int,
        *,
        estimated_step_seconds: Sequence[float] | None = None,
        stream: TextIO | None = None,
        clock: Callable[[], float] | None = None,
        callback: Callable[[dict[str, Any]], None] | None = None,
        prefix: str = "[platos-key]",
    ) -> None:
        self.total_steps = max(1, int(total_steps))
        self._est_steps: list[float] = (
            [max(0.0, float(x)) for x in estimated_step_seconds]
            if estimated_step_seconds is not None
            else []
        )
        self._stream: TextIO | None = sys.stderr if stream is None else stream
        self._clock = clock or time.monotonic
        self._callback = callback
        self._prefix = prefix

        self._t_start = self._clock()
        self._started_at = _utc_now_iso()
        self._step_index = 0
        self._step_name = ""
        self._step_detail = ""
        self._step_start = self._t_start
        self._step_started_at = self._started_at
        self._substep_start = self._t_start
        self._completed_durations: list[float] = []

    def elapsed_seconds(self) -> float:
        return max(0.0, self._clock() - self._t_start)

    def step_elapsed_seconds(self) -> float:
        return max(0.0, self._clock() - self._step_start)

    def _future_steps_eta(self, *, remaining_after_current: int) -> float | None:
        if remaining_after_current <= 0:
            return 0.0
        # Prefer per-step planned estimates when available
        if len(self._est_steps) >= self._step_index + remaining_after_current:
            return sum(self._est_steps[self._step_index : self._step_index + remaining_after_current])
        # Otherwise extrapolate from mean observed step duration
        if self._completed_durations:
            mean_s = sum(self._completed_durations) / len(self._completed_durations)
            return mean_s * remaining_after_current
        return None

    def _current_step_eta(self) -> float | None:
        idx = self._step_index - 1
        if 0 <= idx < len(self._est_steps):
            return max(0.0, self._est_steps[idx] - self.step_elapsed_seconds())
        if self._completed_durations:
            mean_s = sum(self._completed_durations) / len(self._completed_durations)
            return max(0.0, mean_s - self.step_elapsed_seconds())
        return None

    def _emit(self, message: str, event: dict[str, Any]) -> None:
        if self._stream is not None:
            self._stream.write(f"{self._prefix} {message}\n")
            self._stream.flush()
        if self._callback is not None:
            self._callback(event)

    def start_step(self, name: str, *, detail: str = "", estimated_seconds: float | None = None) -> None:
        self._step_index += 1
        if self._step_index > self.total_steps:
            self.total_steps = self._step_index
        self._step_name = str(name)
        self._step_detail = str(detail)
        now = self._clock()
        self._step_start = now
        self._step_started_at = _utc_now_iso()
        self._substep_start = now
        if estimated_seconds is not None:
            while len(self._est_steps) < self._step_index:
                self._est_steps.append(max(0.0, float(estimated_seconds)))
            self._est_steps[self._step_index - 1] = max(0.0, float(estimated_seconds))

        rem = max(0, self.total_steps - self._step_index)
        cur_eta = self._current_step_eta()
        fut_eta = self._future_steps_eta(remaining_after_current=rem)
        total_eta = (
            (cur_eta + fut_eta)
            if (cur_eta is not None and fut_eta is not None)
            else (cur_eta if rem == 0 else fut_eta)
        )
        detail_s = f" ({self._step_detail})" if self._step_detail else ""
        msg = (
            f"Step {self._step_index}/{self.total_steps} ({rem} remaining): "
            f"{self._step_name}{detail_s} | start={self._step_started_at} "
            f"| elapsed={format_duration(self.elapsed_seconds())} "
            f"| eta={format_duration(total_eta)}"
        )
        self._emit(
            msg,
            {
                "event": "start_step",
                "step": self._step_index,
                "total_steps": self.total_steps,
                "remaining_steps": rem,
                "name": self._step_name,
                "detail": self._step_detail,
                "started_at": self._step_started_at,
                "elapsed_s": round(self.elapsed_seconds(), 2),
                "eta_s": None if total_eta is None else round(total_eta, 2),
            },
        )

    def reset_substep_timer(self) -> None:
        self._substep_start = self._clock()

    def update_substep(
        self,
        *,
        done: int,
        total: int,
        label: str = "substeps",
        detail: str = "",
    ) -> None:
        done_i = max(0, int(done))
        total_i = max(1, int(total))
        sub_elapsed = max(0.0, self._clock() - self._substep_start)
        if done_i > 0 and done_i < total_i:
            sub_eta: float | None = sub_elapsed * (total_i - done_i) / float(done_i)
        elif done_i >= total_i:
            sub_eta = 0.0
        else:
            sub_eta = self._current_step_eta()

        rem = max(0, self.total_steps - self._step_index)
        fut_eta = self._future_steps_eta(remaining_after_current=rem)
        if sub_eta is not None and fut_eta is not None:
            total_eta: float | None = sub_eta + fut_eta
        elif rem == 0:
            total_eta = sub_eta
        else:
            total_eta = fut_eta

        pct = min(100.0, 100.0 * done_i / float(total_i))
        extra = f" [{detail}]" if detail else ""
        msg = (
            f"Step {self._step_index}/{self.total_steps} ({rem} remaining): "
            f"{self._step_name} — {label} {done_i}/{total_i} ({pct:.0f}%){extra} "
            f"| substep_elapsed={format_duration(sub_elapsed)} "
            f"| substep_eta={format_duration(sub_eta)} "
            f"| elapsed={format_duration(self.elapsed_seconds())} "
            f"| eta={format_duration(total_eta)}"
        )
        self._emit(
            msg,
            {
                "event": "substep",
                "step": self._step_index,
                "total_steps": self.total_steps,
                "remaining_steps": rem,
                "name": self._step_name,
                "label": label,
                "done": done_i,
                "total": total_i,
                "substep_elapsed_s": round(sub_elapsed, 2),
                "substep_eta_s": None if sub_eta is None else round(sub_eta, 2),
                "elapsed_s": round(self.elapsed_seconds(), 2),
                "eta_s": None if total_eta is None else round(total_eta, 2),
            },
        )

    def finish_step(self, name: str | None = None, *, note: str = "") -> None:
        step_dur = self.step_elapsed_seconds()
        ended_at = _utc_now_iso()
        self._completed_durations.append(step_dur)
        rem = max(0, self.total_steps - self._step_index)
        fut_eta = self._future_steps_eta(remaining_after_current=rem)
        lbl = name or self._step_name
        extra = f" — {note}" if note else ""
        msg = (
            f"Step {self._step_index}/{self.total_steps} done ({rem} remaining): "
            f"{lbl}{extra} | start={self._step_started_at} | end={ended_at} "
            f"| step_time={format_duration(step_dur)} "
            f"| elapsed={format_duration(self.elapsed_seconds())} "
            f"| eta={format_duration(fut_eta)}"
        )
        self._emit(
            msg,
            {
                "event": "finish_step",
                "step": self._step_index,
                "total_steps": self.total_steps,
                "remaining_steps": rem,
                "name": lbl,
                "note": note,
                "started_at": self._step_started_at,
                "ended_at": ended_at,
                "step_elapsed_s": round(step_dur, 2),
                "elapsed_s": round(self.elapsed_seconds(), 2),
                "eta_s": None if fut_eta is None else round(fut_eta, 2),
            },
        )


# ---------------------------------------------------------------------------
# Hardware Selection & Duration / Cost Estimation
# ---------------------------------------------------------------------------


def _gpu_throughput_multiplier(flavor: HFHardwareFlavor) -> float:
    if flavor.gpu_count <= 0:
        return max(0.25, flavor.cpu_count / 16.0)
    low = f"{flavor.name} {flavor.gpu_model or ''}".lower()
    base = 1.5
    for key, mult in _GPU_THROUGHPUT_MULT:
        if key in low:
            base = mult
            break
    # Multi-GPU pipeline/tensor parallelism has ~0.75 scaling efficiency per extra GPU for prefill
    scale = 1.0 + 0.65 * max(0, flavor.gpu_count - 1)
    return base * scale


@dataclass(frozen=True)
class FlavorSelection:
    """Result of choosing the cheapest viable HF hardware flavor for one pipeline stage."""

    feasible: bool
    flavor: HFHardwareFlavor | None
    precision: Literal["bf16", "int4", "native_quant", "cpu"] | None
    est_minutes: float
    est_cost_usd: float
    disk_headroom_gb: float
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "flavor": self.flavor.to_dict() if self.flavor is not None else None,
            "precision": self.precision,
            "est_minutes": round(self.est_minutes, 2),
            "est_cost_usd": round(self.est_cost_usd, 4),
            "disk_headroom_gb": round(self.disk_headroom_gb, 2),
            "reason": self.reason,
        }


def select_optimal_hf_flavor(
    flavors: Sequence[HFHardwareFlavor],
    *,
    needs_gpu: bool,
    bf16_vram_gb: float,
    int4_vram_gb: float,
    required_ram_gb: float,
    required_disk_gb: float,
    est_compute_work_units: float,
    download_disk_gb: float = 0.0,
    fixed_overhead_minutes: float = 2.0,
    force_4bit: bool = False,
    is_prequantized: bool = False,
    min_gpu_arch: Literal["any", "fp8", "fp4"] = "any",
) -> FlavorSelection:
    """Pick the cheapest available HF flavor satisfying VRAM, host RAM, ephemeral disk, and GPU arch.

    Minimizes estimated *total job cost* (``hourly_cost_usd * est_hours``), preferring native ``bf16``
    when available unless ``force_4bit=True`` or no single-flavor ``bf16`` candidate fits. For
    pre-quantized checkpoints (``is_prequantized=True``), never falls back to bitsandbytes 4-bit
    and restricts GPU selection to architectures supporting ``min_gpu_arch`` (``fp8`` -> Ada/Hopper/Blackwell;
    ``fp4`` -> Blackwell preferred, Hopper fallback).
    """
    available = [
        f
        for f in flavors
        if str(f.availability or "available").strip().lower()
        not in ("not_available", "unavailable", "out_of_stock", "disabled")
    ]
    pool = [f for f in available if (f.gpu_count > 0 if needs_gpu else f.gpu_count == 0)]
    if needs_gpu and min_gpu_arch == "fp8":
        pool = [f for f in pool if _is_fp8_capable_gpu(f)]
    elif needs_gpu and min_gpu_arch == "fp4":
        pool = [f for f in pool if (_is_blackwell_gpu(f) or _is_hopper_gpu(f))]
    if not pool:
        arch_note = f" supporting {min_gpu_arch.upper()}" if (needs_gpu and min_gpu_arch != "any") else ""
        return FlavorSelection(
            feasible=False,
            flavor=None,
            precision=None,
            est_minutes=0.0,
            est_cost_usd=0.0,
            disk_headroom_gb=0.0,
            reason=f"No available HF {'GPU' if needs_gpu else 'CPU'} hardware flavors{arch_note} returned by API.",
        )

    # Check disk and RAM feasibility separately so errors pinpoint the exact bottleneck
    disk_ok_pool = [f for f in pool if f.ephemeral_storage_gb >= required_disk_gb]
    if not disk_ok_pool:
        max_disk = max(f.ephemeral_storage_gb for f in pool)
        return FlavorSelection(
            feasible=False,
            flavor=None,
            precision=None,
            est_minutes=0.0,
            est_cost_usd=0.0,
            disk_headroom_gb=round(max_disk - required_disk_gb, 2),
            reason=(
                f"Required ephemeral disk ({required_disk_gb:.1f} GB) exceeds every available HF flavor "
                f"(max {max_disk:.1f} GB). Reduce catalog size, specify explicit @LAYER for early-exit shards, "
                "or use --load-in-4bit / smaller chunks."
            ),
        )

    ram_ok_pool = [f for f in disk_ok_pool if f.ram_gb >= required_ram_gb]
    if not ram_ok_pool:
        max_ram = max(f.ram_gb for f in disk_ok_pool)
        return FlavorSelection(
            feasible=False,
            flavor=None,
            precision=None,
            est_minutes=0.0,
            est_cost_usd=0.0,
            disk_headroom_gb=0.0,
            reason=(
                f"Required host RAM ({required_ram_gb:.1f} GB) exceeds disk-capable HF flavors "
                f"(max {max_ram:.1f} GB)."
            ),
        )

    def _eval_candidate(f: HFHardwareFlavor, prec: Literal["bf16", "int4", "native_quant", "cpu"]) -> FlavorSelection:
        mult = _gpu_throughput_multiplier(f)
        # HF internal hub download ~0.45 GB/s (~27 GB/min); 4-bit dequant adds ~1.25x compute factor
        dl_min = download_disk_gb / 27.0 if download_disk_gb > 0.0 else 0.0
        quant_factor = 1.25 if prec == "int4" else 1.0
        comp_min = (est_compute_work_units * quant_factor) / max(mult, 0.25)
        est_min = max(0.5, fixed_overhead_minutes + dl_min + comp_min)
        est_cost = (est_min / 60.0) * f.hourly_cost_usd
        return FlavorSelection(
            feasible=True,
            flavor=f,
            precision=prec,
            est_minutes=est_min,
            est_cost_usd=est_cost,
            disk_headroom_gb=f.ephemeral_storage_gb - required_disk_gb,
        )

    if not needs_gpu:
        cands = [_eval_candidate(f, "cpu") for f in ram_ok_pool]
        cands.sort(key=lambda s: (s.est_cost_usd, s.est_minutes, s.flavor.hourly_cost_usd if s.flavor else 0.0))
        return cands[0]

    if is_prequantized:
        native_cands: list[FlavorSelection] = []
        for f in ram_ok_pool:
            if (0.85 * f.gpu_vram_gb) >= bf16_vram_gb:
                native_cands.append(_eval_candidate(f, "native_quant"))
        if min_gpu_arch == "fp4":
            bw_cands = [s for s in native_cands if s.flavor is not None and _is_blackwell_gpu(s.flavor)]
            chosen_pool = bw_cands if bw_cands else native_cands
        else:
            chosen_pool = native_cands
        if not chosen_pool:
            max_vram = max(f.gpu_vram_gb for f in ram_ok_pool)
            return FlavorSelection(
                feasible=False,
                flavor=None,
                precision=None,
                est_minutes=0.0,
                est_cost_usd=0.0,
                disk_headroom_gb=0.0,
                reason=(
                    f"Required native pre-quantized VRAM ({bf16_vram_gb:.1f} GB, arch={min_gpu_arch}) exceeds "
                    f"compatible HF GPU flavors (max {max_vram:.1f} GB)."
                ),
            )
        chosen_pool.sort(key=lambda s: (s.est_cost_usd, s.est_minutes))
        return chosen_pool[0]

    bf16_cands: list[FlavorSelection] = []
    int4_cands: list[FlavorSelection] = []
    for f in ram_ok_pool:
        if (not force_4bit) and (0.85 * f.gpu_vram_gb) >= bf16_vram_gb:
            bf16_cands.append(_eval_candidate(f, "bf16"))
        elif (0.90 * f.gpu_vram_gb) >= int4_vram_gb:
            int4_cands.append(_eval_candidate(f, "int4"))

    chosen_pool = bf16_cands if bf16_cands else int4_cands
    if not chosen_pool:
        max_vram = max(f.gpu_vram_gb for f in ram_ok_pool)
        return FlavorSelection(
            feasible=False,
            flavor=None,
            precision=None,
            est_minutes=0.0,
            est_cost_usd=0.0,
            disk_headroom_gb=0.0,
            reason=(
                f"Required VRAM (bf16={bf16_vram_gb:.1f} GB, int4={int4_vram_gb:.1f} GB) exceeds available "
                f"disk-capable HF GPU flavors (max {max_vram:.1f} GB)."
            ),
        )

    chosen_pool.sort(key=lambda s: (s.est_cost_usd, s.est_minutes))
    return chosen_pool[0]


@dataclass
class StagePlan:
    """Resource, hardware, duration, and USD cost plan for a single pipeline stage."""

    stage: Literal["recipient", "donor", "merge", "gate"]
    target: str
    model_id: str
    layer: int | None
    reused: bool
    feasible: bool
    flavor: HFHardwareFlavor | None
    precision: Literal["bf16", "int4", "native_quant", "cpu"] | None
    bf16_vram_gb: float
    int4_vram_gb: float
    required_ram_gb: float
    shards_disk_gb: float
    additional_disk_required_gb: float
    required_disk_gb: float
    available_disk_gb: float
    disk_headroom_gb: float
    low_minutes: float
    expected_minutes: float
    high_minutes: float
    low_cost_usd: float
    expected_cost_usd: float
    high_cost_usd: float
    cli_args: list[str] = field(default_factory=list)
    shell_command: str = ""
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


@dataclass
class HFPipelinePlan:
    """Complete preflight hardware, disk, VRAM, duration, and USD cost plan for a 1-recipient + N-donor run."""

    recipient: str
    donors: list[str]
    n_subjects: int
    n_cal_subjects: int
    staging_repo: str
    staging_repo_type: Literal["dataset", "space"]
    hardware_source: str
    all_feasible: bool
    stages: list[StagePlan]
    total_low_minutes: float
    total_expected_minutes: float
    total_high_minutes: float
    total_low_cost_usd: float
    total_expected_cost_usd: float
    total_high_cost_usd: float
    wall_clock_expected_minutes: float
    peak_stage_disk_gb: float
    peak_stage_vram_gb: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipient": self.recipient,
            "donors": list(self.donors),
            "n_subjects": self.n_subjects,
            "n_cal_subjects": self.n_cal_subjects,
            "staging_repo": self.staging_repo,
            "staging_repo_type": self.staging_repo_type,
            "hardware_source": self.hardware_source,
            "all_feasible": self.all_feasible,
            "total_low_minutes": round(self.total_low_minutes, 2),
            "total_expected_minutes": round(self.total_expected_minutes, 2),
            "total_high_minutes": round(self.total_high_minutes, 2),
            "wall_clock_expected_minutes": round(self.wall_clock_expected_minutes, 2),
            "total_low_cost_usd": round(self.total_low_cost_usd, 4),
            "total_expected_cost_usd": round(self.total_expected_cost_usd, 4),
            "total_high_cost_usd": round(self.total_high_cost_usd, 4),
            "peak_stage_disk_gb": round(self.peak_stage_disk_gb, 2),
            "peak_stage_vram_gb": round(self.peak_stage_vram_gb, 2),
            "stages": [s.to_dict() for s in self.stages],
        }


def _build_common_stage_args(
    cfg: PipelineConfig,
    *,
    recip_spec: str,
    cat_arg: str,
    staging: str,
) -> list[str]:
    from platos_key.datasets import DEFAULT_COMPLETION_PREFIX

    common = [
        "--mode", "hf",
        "--recipient", recip_spec,
        "--catalog", cat_arg,
        "--catalog-name", cfg.catalog_name,
        "--staging-repo", staging,
        "--staging-repo-type", cfg.staging_repo_type,
        "--scale-mode", cfg.scale_mode,
        "--alpha", str(cfg.alpha),
        "--single-storage", cfg.single_donor_storage,
        "--storage", cfg.merged_storage,
        "--merge-mode", cfg.merge_mode,
    ]
    if cfg.confidence_threshold is not None:
        common.extend(["--confidence-threshold", str(cfg.confidence_threshold)])
    if cfg.calibration_path is not None:
        common.extend(["--calibration-subjects", cfg.calibration_path.name])
    if cfg.aliases_path is not None:
        common.extend(["--aliases", cfg.aliases_path.name])
    if cfg.exclude_subjects_path is not None:
        common.extend(["--exclude-subjects", cfg.exclude_subjects_path.name])
    if cfg.curate_catalog:
        common.append("--curate")
    if cfg.chat_mode:
        common.append("--chat")
    if cfg.system_prompt:
        common.extend(["--system-prompt", cfg.system_prompt])
    if cfg.recipient_prompt_prefix is not None:
        common.extend(["--recipient-prompt-prefix", cfg.recipient_prompt_prefix])
    if cfg.donor_prompt_prefix != DEFAULT_COMPLETION_PREFIX:
        common.extend(["--donor-prompt-prefix", cfg.donor_prompt_prefix])
    if cfg.clip_quantile is not None:
        common.extend(["--clip-quantile", str(cfg.clip_quantile)])
    if cfg.force_4bit:
        common.append("--load-in-4bit")
    if cfg.max_recipient_confidence is not None:
        common.extend(["--max-recipient-confidence", str(cfg.max_recipient_confidence)])
    if cfg.batch_size is not None:
        common.extend(["--batch-size", str(cfg.batch_size)])
    if cfg.chunk_size is not None:
        common.extend(["--chunk-size", str(cfg.chunk_size)])
    if cfg.seed != 0:
        common.extend(["--seed", str(cfg.seed)])
    if cfg.skip_preflight:
        common.append("--skip-preflight")
    if abs(float(cfg.jepa_alpha) - float(cfg.alpha)) > 1e-9 or bool(cfg.jepa_refine_pairs or cfg.jepa_refine_path):
        common.extend(["--jepa-alpha", str(cfg.jepa_alpha)])

    has_jepa = bool(cfg.jepa_refine_pairs or cfg.jepa_refine_path)
    jepa_arg_name = (
        cfg.jepa_refine_path.name
        if cfg.jepa_refine_path is not None
        else ("jepa_notes.jsonl" if has_jepa else None)
    )
    if jepa_arg_name is not None:
        common.extend(
            [
                "--jepa-refine", jepa_arg_name,
                "--jepa-objective", cfg.jepa_objective,
                "--jepa-epochs", str(cfg.jepa_epochs),
                "--jepa-lr", str(cfg.jepa_lr),
            ]
        )
    return common


def _hf_install_prefix(
    *,
    include_bitsandbytes: bool = True,
    package_spec: str = DEFAULT_HF_PACKAGE_SPEC,
) -> str:
    """Build a portable install snippet that uses pre-installed PyTorch without re-downloading CUDA wheels."""
    spec = shlex.quote(str(package_spec).strip() or DEFAULT_HF_PACKAGE_SPEC)
    pkgs = f"{spec} bitsandbytes tiktoken sentencepiece protobuf" if include_bitsandbytes else spec
    return (
        f"(command -v uv >/dev/null 2>&1 && uv pip install --system --break-system-packages -q --no-upgrade {pkgs} "
        f"|| pip install --no-cache-dir --break-system-packages -q {pkgs})"
    )


def _image_overhead_minutes(image: str, *, is_cpu: bool = False) -> float:
    """Estimate billed container setup minutes (pre-installed PyTorch images skip ~2.5 GB torch wheel install)."""
    low = str(image or "").lower()
    has_preinstalled_torch = ("pytorch" in low) or ("cuda" in low)
    if is_cpu:
        return 0.5 if has_preinstalled_torch else 1.5
    return 0.75 if has_preinstalled_torch else 2.0


def _wrap_hf_shell_command(
    flavor_name: str,
    pk_args: list[str],
    *,
    image: str,
    include_bitsandbytes: bool = True,
    package_spec: str = DEFAULT_HF_PACKAGE_SPEC,
) -> str:
    install = _hf_install_prefix(include_bitsandbytes=include_bitsandbytes, package_spec=package_spec)
    inner = f"{install} && platos-key " + " ".join(shlex.quote(a) for a in pk_args)
    return f"hf jobs run --flavor {flavor_name} --secrets HF_TOKEN {image} -- bash -lc {shlex.quote(inner)}"


def _container_bash_command(
    pk_args: list[str],
    *,
    include_bitsandbytes: bool = True,
    package_spec: str = DEFAULT_HF_PACKAGE_SPEC,
) -> list[str]:
    install = _hf_install_prefix(include_bitsandbytes=include_bitsandbytes, package_spec=package_spec)
    env_prefix = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && " if include_bitsandbytes else ""
    inner = f"{env_prefix}{install} && platos-key " + " ".join(shlex.quote(a) for a in pk_args)
    return ["bash", "-lc", inner]


def _read_artifact_provenance(
    store: ArtifactStore,
    rel_path: str,
    kind: Literal["recipient", "donor", "bank", "gate"],
) -> dict[str, Any] | None:
    """Read tiny provenance manifest for ``rel_path`` without downloading multi-GB remote state archives."""
    sidecar = meta_sidecar_filename(rel_path)
    if store.exists(sidecar):
        try:
            return dict(json.loads(store.get(sidecar).read_text(encoding="utf-8")))
        except Exception:
            pass
    # For LocalStore (or lightweight gate archives), inspect the archive metadata directly without loading states
    if isinstance(store, LocalStore) or kind == "gate":
        try:
            local_p = store.get(rel_path)
            if kind in ("recipient", "donor"):
                from platos_key.pipeline import catalog_fingerprint, load_state_archive

                arch = load_state_archive(local_p, load_states=False)
                return {
                    "kind": arch.kind,
                    "layer": arch.layer,
                    "catalog_sha256": arch.catalog_sha256,
                    "cal_subjects_sha256": catalog_fingerprint(arch.cal_subjects),
                    "prompt_fingerprint": arch.metadata.get("prompt_fingerprint"),
                    "has_confidence_scores": arch.confidence_scores is not None,
                    "donor_prompt_prefix": arch.metadata.get("donor_prompt_prefix", ""),
                }
            if kind == "bank":
                from platos_key.subject_bank import SubjectDeltaBank

                bank = SubjectDeltaBank.load(local_p)
                return {
                    "kind": "single_donor_bank",
                    "method": bank.metadata.get("method"),
                    "catalog_sha256": bank.metadata.get("catalog_sha256"),
                    "prompt_fingerprint": bank.metadata.get("prompt_fingerprint"),
                    "donor_fit_fingerprint": bank.metadata.get("donor_fit_fingerprint"),
                }
            if kind == "gate":
                from platos_key.subject_bank import InHookUncertaintyGate

                gate = InHookUncertaintyGate.load(local_p)
                return {
                    "kind": "gate",
                    "layer": gate.layer,
                    "prompt_fingerprint": gate.metadata.get("prompt_fingerprint"),
                    "gate_prompts_sha256": gate.metadata.get("gate_prompts_sha256"),
                    "ridge_lambda": gate.metadata.get("ridge_lambda"),
                }
        except Exception:
            return None
    return None


def plan_hf_pipeline(
    cfg: PipelineConfig,
    *,
    store: ArtifactStore | None = None,
    api: Any = None,
    token: str | None = None,
    n_subjects_override: int | None = None,
    allow_hardware_fallback: bool = False,
    merge_locally: bool = False,
    image: str = DEFAULT_HF_CUDA_IMAGE,
    package_spec: str = DEFAULT_HF_PACKAGE_SPEC,
    catalog_repo_file: str | None = None,
) -> HFPipelinePlan:
    """Query live HF Jobs hardware & model metadata to build a complete disk/VRAM/duration/cost plan."""
    flavors, hw_source = fetch_hf_jobs_hardware(
        token=token,
        api=api,
        allow_fallback=allow_hardware_fallback,
    )

    # Load curated/excluded/staged catalog & calibration up front so n_sub / n_cal AND hashes stay exact
    cur_cat_sha: str | None = None
    cur_cal_sha: str | None = None
    cur_fit_fp: str | None = None
    cur_gate_sha: str | None = None
    loaded_cat_n: int | None = None
    loaded_cal_n: int | None = None
    loaded_unique_n: int | None = None
    prompt_fp = cfg.prompt_fingerprint()
    has_jepa = bool(cfg.jepa_refine_pairs or cfg.jepa_refine_path)
    if cfg.catalog_path is not None:
        try:
            from platos_key.pipeline import (
                _load_catalog_and_calibration,
                _resolved_jepa_pairs,
                catalog_fingerprint,
                donor_fit_fingerprint,
            )

            _cat_obj, _cal_subjs, cur_cat_sha = _load_catalog_and_calibration(cfg, store)
            cur_cal_sha = catalog_fingerprint(_cal_subjs)
            _jepa_specs = _resolved_jepa_pairs(cfg, store)
            cur_fit_fp = donor_fit_fingerprint(cfg, cal_subjects=_cal_subjs, jepa_pairs=_jepa_specs)
            loaded_cat_n = len(_cat_obj.subjects)
            loaded_cal_n = len(_cal_subjs)
            loaded_unique_n = len(set(_cat_obj.subjects) | set(_cal_subjs))
        except Exception:
            cur_cat_sha = None
            cur_cal_sha = None
            cur_fit_fp = None
    if cfg.gate_prompts_path is not None or has_jepa:
        try:
            from platos_key.pipeline import _load_gate_prompts

            _, _, cur_gate_sha = _load_gate_prompts(cfg, store)
        except Exception:
            cur_gate_sha = None

    if n_subjects_override is not None:
        n_sub = max(1, int(n_subjects_override))
        if cfg.calibration_path is not None and cfg.calibration_path.is_file():
            n_cal = len(load_subject_catalog(cfg.calibration_path).subjects)
            n_total_extract = n_sub + n_cal
        else:
            cap = max(4, int(getattr(cfg, "max_auto_calibration_subjects", 15_000)))
            n_cal = min(n_sub, cap)
            n_total_extract = n_sub
    elif loaded_cat_n is not None and loaded_cal_n is not None and loaded_unique_n is not None:
        n_sub = max(1, loaded_cat_n)
        n_cal = loaded_cal_n
        n_total_extract = max(1, loaded_unique_n)
    elif cfg.catalog_path is not None and cfg.catalog_path.is_file():
        n_sub = max(1, len(load_subject_catalog(cfg.catalog_path).subjects))
        if cfg.calibration_path is not None and cfg.calibration_path.is_file():
            n_cal = len(load_subject_catalog(cfg.calibration_path).subjects)
            n_total_extract = n_sub + n_cal
        else:
            cap = max(4, int(getattr(cfg, "max_auto_calibration_subjects", 15_000)))
            n_cal = min(n_sub, cap)
            n_total_extract = n_sub
    else:
        n_sub = 10_000
        cap = max(4, int(getattr(cfg, "max_auto_calibration_subjects", 15_000)))
        n_cal = min(n_sub, cap)
        n_total_extract = n_sub

    staging = cfg.staging_repo or "<your-hf-user>/platos-key-staging"
    cat_arg = catalog_repo_file or (cfg.catalog_path.name if cfg.catalog_path else f"{cfg.catalog_name}.tsv")
    method = cfg.method_tag()

    # Probe recipient metadata
    r_meta = probe_model_metadata(cfg.recipient_model, local_files_only=cfg.local_files_only, token=token)
    r_orig = int(r_meta["orig_num_layers"]) if r_meta.get("orig_num_layers") else None
    r_hdim = int(r_meta.get("unfolded_hidden_size") or 4096)
    r_total_bytes = r_meta.get("total_weight_bytes")
    r_params_b = estimate_params_billions(cfg.recipient_model, total_weight_bytes=r_total_bytes)
    r_prequant = bool(r_meta.get("is_prequantized", False))
    r_min_arch: Literal["any", "fp8", "fp4"] = r_meta.get("min_gpu_arch", "any")
    r_no_trunc = bool(r_meta.get("hidden_size_per_layer_input", 0) > 0 or r_meta.get("loop_num_passes", 1) > 1)
    r_layer = cfg.recipient_layer
    if r_layer is None and r_orig is not None:
        from platos_key.distill import default_recipient_layer

        r_layer = default_recipient_layer(r_orig)
        r_min_rec = int(r_meta.get("min_recommended_layer") or 1)
        if r_min_rec > r_layer:
            r_layer = min(r_orig, r_min_rec)
    recip_spec = f"{cfg.recipient_model}@{r_layer}" if r_layer is not None else cfg.recipient_model
    common = _build_common_stage_args(cfg, recip_spec=recip_spec, cat_arg=cat_arg, staging=staging)

    stages: list[StagePlan] = []

    # 1. Recipient stage
    r_reused = False
    r_states_compatible = False
    if store is not None and r_layer is not None:
        r_rel = recipient_state_filename(cfg.recipient_model, r_layer, cfg.catalog_name)
        if store.exists(r_rel):
            prov = _read_artifact_provenance(store, r_rel, "recipient")
            if prov is not None:
                cat_ok = (cur_cat_sha is not None) and (prov.get("catalog_sha256") == cur_cat_sha)
                cal_ok = (cur_cal_sha is not None) and (prov.get("cal_subjects_sha256") == cur_cal_sha)
                fp_ok = prov.get("prompt_fingerprint") == prompt_fp
                conf_ok = (cfg.max_recipient_confidence is None) or bool(prov.get("has_confidence_scores"))
                r_states_compatible = bool(cat_ok and cal_ok and fp_ok)
                r_reused = bool(r_states_compatible and conf_ok)

    r_need_full = bool(cfg.max_recipient_confidence is not None or r_layer is None or r_no_trunc)
    r_exact_shard_frac = (
        probe_early_exit_shard_fraction(cfg.recipient_model, int(r_layer), local_files_only=True, token=token)
        if (not r_need_full and r_layer is not None)
        else None
    )
    r_frac = (
        1.0
        if r_need_full
        else (
            min(1.0, max(0.05, float(r_exact_shard_frac)))
            if r_exact_shard_frac is not None
            else (min(1.0, float(r_layer) / float(r_orig) + 0.05) if (r_layer and r_orig) else 0.40)
        )
    )
    r_eff_b = r_params_b * r_frac
    r_weight_gib = (
        float(r_total_bytes) / (1024.0**3)
        if (r_total_bytes is not None and int(r_total_bytes) > 0)
        else r_params_b * 2.0
    )
    if r_prequant:
        r_bf16_vram = (r_weight_gib * r_frac) * 1.15 + 1.5
        r_int4_vram = r_bf16_vram
    else:
        r_bf16_vram = r_eff_b * 2.2 + 1.5
        r_int4_vram = r_eff_b * 0.65 + 1.5
    r_raw_states_gb = (n_total_extract * r_hdim * 4.0) / (1024.0**3)
    r_shards_gb = (
        (r_weight_gib if r_need_full else (r_weight_gib * r_frac)) * 1.03
        if (r_total_bytes is not None and int(r_total_bytes) > 0)
        else (r_params_b if r_need_full else r_eff_b) * 2.05
    )
    # Extra work disk: container/uv + .checkpoints/*.npy + temp .npz export + staging cache mirror
    r_add_disk_gb = CONTAINER_OVERHEAD_DISK_GB + r_raw_states_gb * 2.8 + 1.0
    r_req_disk_gb = r_shards_gb + r_add_disk_gb
    r_req_ram_gb = max(12.0, r_raw_states_gb * 2.5 + 8.0)
    # Work units: ~1.0 unit per (100K entities * 10B effective params) -> ~2.0 min on L4 baseline
    r_work = max(0.5, (n_total_extract / 50_000.0) * (r_eff_b / 8.0) * (1.8 if cfg.max_recipient_confidence else 1.0))

    gpu_overhead_min = _image_overhead_minutes(image, is_cpu=False)
    cpu_overhead_min = _image_overhead_minutes(image, is_cpu=True)

    r_sel = select_optimal_hf_flavor(
        flavors,
        needs_gpu=True,
        bf16_vram_gb=r_bf16_vram,
        int4_vram_gb=r_int4_vram,
        required_ram_gb=r_req_ram_gb,
        required_disk_gb=r_req_disk_gb,
        est_compute_work_units=r_work,
        download_disk_gb=r_shards_gb,
        fixed_overhead_minutes=gpu_overhead_min,
        force_4bit=cfg.force_4bit,
        is_prequantized=r_prequant,
        min_gpu_arch=r_min_arch,
    )
    r_cli = ["pipeline", "run", "--stage", "recipient", *common]
    r_layer_ok = r_layer is not None
    r_feasible = (True if r_reused else r_sel.feasible) and r_layer_ok
    r_reason = (
        "Could not resolve recipient_layer automatically from config.json; pass --recipient MODEL@LAYER."
        if not r_layer_ok
        else (None if r_reused else r_sel.reason)
    )
    r_exp_min = 0.0 if r_reused else r_sel.est_minutes
    r_exp_cost = 0.0 if r_reused else r_sel.est_cost_usd
    stages.append(
        StagePlan(
            stage="recipient",
            target=recip_spec,
            model_id=cfg.recipient_model,
            layer=r_layer,
            reused=r_reused,
            feasible=r_feasible,
            flavor=r_sel.flavor,
            precision=r_sel.precision,
            bf16_vram_gb=round(r_bf16_vram, 2),
            int4_vram_gb=round(r_int4_vram, 2),
            required_ram_gb=round(r_req_ram_gb, 2),
            shards_disk_gb=round(r_shards_gb, 2),
            additional_disk_required_gb=round(r_add_disk_gb, 2),
            required_disk_gb=round(r_req_disk_gb, 2),
            available_disk_gb=round(r_sel.flavor.ephemeral_storage_gb, 2) if r_sel.flavor else 0.0,
            disk_headroom_gb=round(r_sel.disk_headroom_gb, 2),
            low_minutes=round(r_exp_min * 0.7, 2),
            expected_minutes=round(r_exp_min, 2),
            high_minutes=round(r_exp_min * 1.5, 2),
            low_cost_usd=round(r_exp_cost * 0.7, 4),
            expected_cost_usd=round(r_exp_cost, 4),
            high_cost_usd=round(r_exp_cost * 1.5, 4),
            cli_args=r_cli,
            shell_command=(
                _wrap_hf_shell_command(r_sel.flavor.name, r_cli, image=image, package_spec=package_spec)
                if r_sel.flavor is not None
                else ""
            ),
            reason=r_reason,
        )
    )

    # 2. Donor stages (1+ donors)
    if r_prequant:
        r_full_bf16_vram = r_weight_gib * 1.15 + max(4.0, 0.25 * r_params_b)
        r_full_int4_vram = r_full_bf16_vram
    else:
        r_full_bf16_vram = r_params_b * 2.2 + max(4.0, 0.25 * r_params_b)
        r_full_int4_vram = r_params_b * 0.65 + max(4.0, 0.20 * r_params_b)
    r_full_shards_gb = (
        r_weight_gib * 1.03
        if (r_total_bytes is not None and int(r_total_bytes) > 0)
        else r_params_b * 2.05
    )
    _arch_rank = {"any": 0, "fp8": 1, "fp4": 2}
    donor_labels: list[str] = []

    for d_model, d_layer_opt in cfg.donors:
        d_meta = probe_model_metadata(d_model, local_files_only=cfg.local_files_only, token=token)
        d_orig = int(d_meta["orig_num_layers"]) if d_meta.get("orig_num_layers") else None
        d_hdim = int(d_meta.get("unfolded_hidden_size") or 4096)
        d_total_bytes = d_meta.get("total_weight_bytes")
        d_params_b = estimate_params_billions(d_model, total_weight_bytes=d_total_bytes)
        d_prequant = bool(d_meta.get("is_prequantized", False))
        d_min_arch: Literal["any", "fp8", "fp4"] = d_meta.get("min_gpu_arch", "any")
        d_no_trunc = bool(d_meta.get("hidden_size_per_layer_input", 0) > 0 or d_meta.get("loop_num_passes", 1) > 1)
        resolved_d_layer = d_layer_opt
        if resolved_d_layer is None and r_layer is not None and r_orig and d_orig:
            resolved_d_layer = proportional_layer(r_layer, r_orig, d_orig)
            d_min_rec = int(d_meta.get("min_recommended_layer") or 1)
            if d_min_rec > resolved_d_layer:
                resolved_d_layer = min(d_orig, d_min_rec)

        d_spec = f"{d_model}@{resolved_d_layer}" if resolved_d_layer is not None else d_model
        donor_labels.append(d_spec)

        d_states_reused = False
        d_bank_reused = False
        if store is not None and resolved_d_layer is not None and r_layer is not None:
            d_rel = donor_state_filename(d_model, resolved_d_layer, cfg.catalog_name)
            if store.exists(d_rel):
                d_prov = _read_artifact_provenance(store, d_rel, "donor")
                if d_prov is not None:
                    d_cat_ok = (cur_cat_sha is not None) and (d_prov.get("catalog_sha256") == cur_cat_sha)
                    d_cal_ok = (cur_cal_sha is not None) and (d_prov.get("cal_subjects_sha256") == cur_cal_sha)
                    d_pref_ok = d_prov.get("donor_prompt_prefix", "") == cfg.donor_prompt_prefix
                    d_states_reused = bool(d_cat_ok and d_cal_ok and d_pref_ok)
            s_rel = single_donor_bank_filename(
                d_model, resolved_d_layer, cfg.recipient_model, r_layer, method, cfg.single_donor_storage
            )
            if r_states_compatible and store.exists(s_rel):
                b_prov = _read_artifact_provenance(store, s_rel, "bank")
                if b_prov is not None:
                    b_cat_ok = (cur_cat_sha is not None) and (b_prov.get("catalog_sha256") == cur_cat_sha)
                    b_fp_ok = b_prov.get("prompt_fingerprint") == prompt_fp
                    b_m_ok = normalize_method_tag(str(b_prov.get("method") or method)) == method
                    b_fit_ok = (cur_fit_fp is not None) and (b_prov.get("donor_fit_fingerprint") == cur_fit_fp)
                    d_bank_reused = bool(b_cat_ok and b_fp_ok and b_m_ok and b_fit_ok)

        d_need_full = bool(resolved_d_layer is None or d_no_trunc)
        d_exact_shard_frac = (
            probe_early_exit_shard_fraction(d_model, int(resolved_d_layer), local_files_only=True, token=token)
            if (not d_need_full and resolved_d_layer is not None)
            else None
        )
        d_frac = (
            1.0
            if d_need_full
            else (
                min(1.0, max(0.05, float(d_exact_shard_frac)))
                if d_exact_shard_frac is not None
                else (
                    min(1.0, float(resolved_d_layer) / float(d_orig) + 0.05)
                    if (resolved_d_layer and d_orig)
                    else 0.40
                )
            )
        )
        d_eff_b = d_params_b * d_frac
        d_weight_gib = (
            float(d_total_bytes) / (1024.0**3)
            if (d_total_bytes is not None and int(d_total_bytes) > 0)
            else d_params_b * 2.0
        )
        if d_states_reused:
            d_bf16_vram = 0.0
            d_int4_vram = 0.0
        elif d_prequant:
            d_bf16_vram = (d_weight_gib * d_frac) * 1.15 + 1.5
            d_int4_vram = d_bf16_vram
        else:
            d_bf16_vram = d_eff_b * 2.2 + 1.5
            d_int4_vram = d_eff_b * 0.65 + 1.5
        if has_jepa:
            d_bf16_vram = max(d_bf16_vram, r_full_bf16_vram)
            d_int4_vram = max(d_int4_vram, r_full_int4_vram)

        d_raw_states_gb = (n_total_extract * d_hdim * 4.0) / (1024.0**3)
        if d_states_reused:
            d_only_shards_gb = 0.0
        elif d_total_bytes is not None and int(d_total_bytes) > 0:
            d_only_shards_gb = (d_weight_gib if d_need_full else (d_weight_gib * d_frac)) * 1.03
        else:
            d_only_shards_gb = (d_params_b if d_need_full else d_eff_b) * 2.05
        # Remote HF mode evicts donor cache before loading recipient for JEPA, so peak disk = max(...)
        # while sequential download time must count BOTH donor shards and full recipient shards.
        d_shards_gb = max(d_only_shards_gb, r_full_shards_gb) if has_jepa else d_only_shards_gb
        d_download_gb = d_only_shards_gb + (r_full_shards_gb if has_jepa else 0.0)
        single_bank_gb = (n_sub * r_hdim * 1.2) / (1024.0**3)
        bridge_gb = (d_hdim * r_hdim * 4.0 * 2.0) / (1024.0**3)
        # Extra work disk: container + donor .checkpoints/temp .npz/cache mirror + R_.npz + bank + bridge
        d_add_disk_gb = (
            CONTAINER_OVERHEAD_DISK_GB
            + d_raw_states_gb * 2.8
            + r_raw_states_gb
            + single_bank_gb * 2.0
            + bridge_gb
            + 1.0
        )
        d_req_disk_gb = d_shards_gb + d_add_disk_gb
        d_req_ram_gb = max(16.0, (d_raw_states_gb + r_raw_states_gb) * 2.2 + 8.0)

        extract_work = 0.0 if d_states_reused else max(0.5, (n_total_extract / 50_000.0) * (d_eff_b / 8.0))
        svd_work = max(0.3, (d_hdim / 4096.0) ** 2 * 0.5)
        jepa_work = (cfg.jepa_epochs * 1.2 * max(1.0, r_params_b / 10.0)) if has_jepa else 0.0

        stage_is_prequant = (d_prequant and not d_states_reused) or (has_jepa and r_prequant)
        stage_min_arch: Literal["any", "fp8", "fp4"] = "any"
        if not d_states_reused and _arch_rank[d_min_arch] > _arch_rank[stage_min_arch]:
            stage_min_arch = d_min_arch
        if has_jepa and _arch_rank[r_min_arch] > _arch_rank[stage_min_arch]:
            stage_min_arch = r_min_arch

        d_sel = select_optimal_hf_flavor(
            flavors,
            needs_gpu=True,
            bf16_vram_gb=max(4.0, d_bf16_vram),
            int4_vram_gb=max(4.0, d_int4_vram),
            required_ram_gb=d_req_ram_gb,
            required_disk_gb=d_req_disk_gb,
            est_compute_work_units=extract_work + svd_work + jepa_work,
            download_disk_gb=d_download_gb,
            fixed_overhead_minutes=gpu_overhead_min,
            force_4bit=cfg.force_4bit,
            is_prequantized=stage_is_prequant,
            min_gpu_arch=stage_min_arch,
        )
        d_cli = ["pipeline", "run", "--stage", "donor", "--donor", d_spec, *common]
        d_exp_min = 0.0 if d_bank_reused else d_sel.est_minutes
        d_exp_cost = 0.0 if d_bank_reused else d_sel.est_cost_usd
        stages.append(
            StagePlan(
                stage="donor",
                target=d_spec,
                model_id=d_model,
                layer=resolved_d_layer,
                reused=d_bank_reused,
                feasible=True if d_bank_reused else d_sel.feasible,
                flavor=d_sel.flavor,
                precision=d_sel.precision,
                bf16_vram_gb=round(d_bf16_vram, 2),
                int4_vram_gb=round(d_int4_vram, 2),
                required_ram_gb=round(d_req_ram_gb, 2),
                shards_disk_gb=round(d_shards_gb, 2),
                additional_disk_required_gb=round(d_add_disk_gb, 2),
                required_disk_gb=round(d_req_disk_gb, 2),
                available_disk_gb=round(d_sel.flavor.ephemeral_storage_gb, 2) if d_sel.flavor else 0.0,
                disk_headroom_gb=round(d_sel.disk_headroom_gb, 2),
                low_minutes=round(d_exp_min * 0.7, 2),
                expected_minutes=round(d_exp_min, 2),
                high_minutes=round(d_exp_min * 1.5, 2),
                low_cost_usd=round(d_exp_cost * 0.7, 4),
                expected_cost_usd=round(d_exp_cost, 4),
                high_cost_usd=round(d_exp_cost * 1.5, 4),
                cli_args=d_cli,
                shell_command=(
                    _wrap_hf_shell_command(d_sel.flavor.name, d_cli, image=image, package_spec=package_spec)
                    if d_sel.flavor is not None
                    else ""
                ),
                reason=None if d_bank_reused else d_sel.reason,
            )
        )

    # 3. Optional Gate stage (1-pass InHookUncertaintyGate)
    has_gate = bool(cfg.gate_prompts_path is not None or has_jepa)
    if has_gate:
        g_reused = False
        if store is not None and r_layer is not None:
            g_rel = gate_filename(cfg.recipient_model, r_layer)
            if store.exists(g_rel):
                g_prov = _read_artifact_provenance(store, g_rel, "gate")
                if g_prov is not None:
                    g_fp_ok = g_prov.get("prompt_fingerprint") == prompt_fp
                    g_sha_ok = (cur_gate_sha is not None) and (g_prov.get("gate_prompts_sha256") == cur_gate_sha)
                    g_lam = g_prov.get("ridge_lambda")
                    g_lam_ok = (g_lam is not None) and abs(float(g_lam) - max(float(cfg.gate_ridge_lambda), 1e-6)) < 1e-6
                    g_reused = bool(g_fp_ok and g_sha_ok and g_lam_ok)
        if r_prequant:
            g_bf16_vram = r_weight_gib * 1.15 + 2.0
            g_int4_vram = g_bf16_vram
        else:
            g_bf16_vram = r_params_b * 2.2 + 2.0
            g_int4_vram = r_params_b * 0.65 + 2.0
        g_shards_gb = r_full_shards_gb
        g_add_disk_gb = CONTAINER_OVERHEAD_DISK_GB + 2.0
        g_req_disk_gb = g_shards_gb + g_add_disk_gb
        g_req_ram_gb = max(12.0, r_params_b * 0.6 + 8.0)
        g_sel = select_optimal_hf_flavor(
            flavors,
            needs_gpu=True,
            bf16_vram_gb=g_bf16_vram,
            int4_vram_gb=g_int4_vram,
            required_ram_gb=g_req_ram_gb,
            required_disk_gb=g_req_disk_gb,
            est_compute_work_units=max(0.4, r_params_b / 20.0),
            download_disk_gb=g_shards_gb,
            fixed_overhead_minutes=gpu_overhead_min,
            force_4bit=cfg.force_4bit,
            is_prequantized=r_prequant,
            min_gpu_arch=r_min_arch,
        )
        g_cli = [
            "pipeline",
            "run",
            "--stage",
            "gate",
            "--gate-ridge-lambda",
            str(cfg.gate_ridge_lambda),
            *common,
        ]
        if cfg.gate_prompts_path is not None:
            g_cli.extend(["--gate-prompts", cfg.gate_prompts_path.name])
        g_exp_min = 0.0 if g_reused else g_sel.est_minutes
        g_exp_cost = 0.0 if g_reused else g_sel.est_cost_usd
        stages.append(
            StagePlan(
                stage="gate",
                target=recip_spec,
                model_id=cfg.recipient_model,
                layer=r_layer,
                reused=g_reused,
                feasible=True if g_reused else g_sel.feasible,
                flavor=g_sel.flavor,
                precision=g_sel.precision,
                bf16_vram_gb=round(g_bf16_vram, 2),
                int4_vram_gb=round(g_int4_vram, 2),
                required_ram_gb=round(g_req_ram_gb, 2),
                shards_disk_gb=round(g_shards_gb, 2),
                additional_disk_required_gb=round(g_add_disk_gb, 2),
                required_disk_gb=round(g_req_disk_gb, 2),
                available_disk_gb=round(g_sel.flavor.ephemeral_storage_gb, 2) if g_sel.flavor else 0.0,
                disk_headroom_gb=round(g_sel.disk_headroom_gb, 2),
                low_minutes=round(g_exp_min * 0.7, 2),
                expected_minutes=round(g_exp_min, 2),
                high_minutes=round(g_exp_min * 1.5, 2),
                low_cost_usd=round(g_exp_cost * 0.7, 4),
                expected_cost_usd=round(g_exp_cost, 4),
                high_cost_usd=round(g_exp_cost * 1.5, 4),
                cli_args=g_cli,
                shell_command=(
                    _wrap_hf_shell_command(g_sel.flavor.name, g_cli, image=image, package_spec=package_spec)
                    if g_sel.flavor is not None
                    else ""
                ),
                reason=None if g_reused else g_sel.reason,
            )
        )

    # 4. Merge stage (CPU) — only scheduled when at least one donor is configured
    if cfg.donors:
        n_donors = max(1, len(cfg.donors))
        bank_fp32_gb = (n_sub * r_hdim * 4.0) / (1024.0**3)
        cal_sidecar_gb = (n_cal * r_hdim * 1.1) / (1024.0**3)
        merge_ram_gb = max(8.0, bank_fp32_gb * (n_donors + 1.5) + cal_sidecar_gb * n_donors + 4.0)
        merge_add_disk_gb = (
            CONTAINER_OVERHEAD_DISK_GB
            + bank_fp32_gb * (n_donors * 0.6 + 1.2)
            + cal_sidecar_gb * n_donors
            + 2.0
        )
        merge_work = max(0.3, (n_sub / 100_000.0) * n_donors * 0.6)
        merge_method = normalize_method_tag(cfg.jepa_objective) if has_jepa else "procrustes"
        merge_cli = [
            "pipeline", "merge",
            "--recipient", recip_spec,
            "--catalog", cat_arg,
            "--catalog-name", cfg.catalog_name,
            "--staging-repo", staging,
            "--staging-repo-type", cfg.staging_repo_type,
            "--method", merge_method,
            "--prompt-fingerprint", prompt_fp,
            "--merge-mode", cfg.merge_mode,
            "--storage", cfg.merged_storage,
        ]
        if cfg.curate_catalog:
            merge_cli.append("--curate")
        if cfg.exclude_subjects_path is not None:
            merge_cli.extend(["--exclude-subjects", cfg.exclude_subjects_path.name])
        if cfg.min_agreement is not None:
            merge_cli.extend(["--min-agreement", str(cfg.min_agreement)])
        if cfg.max_recipient_confidence is not None:
            merge_cli.extend(["--max-recipient-confidence", str(cfg.max_recipient_confidence)])
        if cfg.clip_quantile is not None:
            merge_cli.extend(["--clip-quantile", str(cfg.clip_quantile)])

        m_sel = select_optimal_hf_flavor(
            flavors,
            needs_gpu=False,
            bf16_vram_gb=0.0,
            int4_vram_gb=0.0,
            required_ram_gb=merge_ram_gb,
            required_disk_gb=merge_add_disk_gb,
            est_compute_work_units=merge_work,
            fixed_overhead_minutes=cpu_overhead_min,
        )
        m_exp_min = max(0.2, merge_work) if merge_locally else m_sel.est_minutes
        m_exp_cost = 0.0 if merge_locally else m_sel.est_cost_usd
        stages.append(
            StagePlan(
                stage="merge",
                target=recip_spec,
                model_id=cfg.recipient_model,
                layer=r_layer,
                reused=False,
                feasible=True if merge_locally else m_sel.feasible,
                flavor=None if merge_locally else m_sel.flavor,
                precision="cpu",
                bf16_vram_gb=0.0,
                int4_vram_gb=0.0,
                required_ram_gb=round(merge_ram_gb, 2),
                shards_disk_gb=0.0,
                additional_disk_required_gb=round(merge_add_disk_gb, 2),
                required_disk_gb=round(merge_add_disk_gb, 2),
                available_disk_gb=0.0 if merge_locally else (round(m_sel.flavor.ephemeral_storage_gb, 2) if m_sel.flavor else 0.0),
                disk_headroom_gb=0.0 if merge_locally else round(m_sel.disk_headroom_gb, 2),
                low_minutes=round(m_exp_min * 0.7, 2),
                expected_minutes=round(m_exp_min, 2),
                high_minutes=round(m_exp_min * 1.5, 2),
                low_cost_usd=round(m_exp_cost * 0.7, 4),
                expected_cost_usd=round(m_exp_cost, 4),
                high_cost_usd=round(m_exp_cost * 1.5, 4),
                cli_args=merge_cli,
                shell_command=(
                    ""
                    if (merge_locally or m_sel.flavor is None)
                    else _wrap_hf_shell_command(
                        m_sel.flavor.name,
                        merge_cli,
                        image=image,
                        include_bitsandbytes=False,
                        package_spec=package_spec,
                    )
                ),
                reason=None if merge_locally else m_sel.reason,
            )
        )

    total_low_min = sum(s.low_minutes for s in stages)
    total_exp_min = sum(s.expected_minutes for s in stages)
    total_high_min = sum(s.high_minutes for s in stages)
    total_low_cost = sum(s.low_cost_usd for s in stages)
    total_exp_cost = sum(s.expected_cost_usd for s in stages)
    total_high_cost = sum(s.high_cost_usd for s in stages)

    # Wall-clock assumes recipient -> max(parallel donors + gate) -> merge
    rec_min = sum(s.expected_minutes for s in stages if s.stage == "recipient")
    par_min = max((s.expected_minutes for s in stages if s.stage in ("donor", "gate")), default=0.0)
    mrg_min = sum(s.expected_minutes for s in stages if s.stage == "merge")

    return HFPipelinePlan(
        recipient=recip_spec,
        donors=donor_labels,
        n_subjects=n_sub,
        n_cal_subjects=n_cal,
        staging_repo=staging,
        staging_repo_type=cfg.staging_repo_type,
        hardware_source=hw_source,
        all_feasible=all(s.feasible for s in stages),
        stages=stages,
        total_low_minutes=round(total_low_min, 2),
        total_expected_minutes=round(total_exp_min, 2),
        total_high_minutes=round(total_high_min, 2),
        wall_clock_expected_minutes=round(rec_min + par_min + mrg_min, 2),
        total_low_cost_usd=round(total_low_cost, 4),
        total_expected_cost_usd=round(total_exp_cost, 4),
        total_high_cost_usd=round(total_high_cost, 4),
        peak_stage_disk_gb=round(max((s.required_disk_gb for s in stages), default=0.0), 2),
        peak_stage_vram_gb=round(
            max(
                (
                    (s.int4_vram_gb if s.precision == "int4" else s.bf16_vram_gb)
                    for s in stages
                ),
                default=0.0,
            ),
            2,
        ),
    )


# ---------------------------------------------------------------------------
# Human-Readable Hardware / Cost Table & Actionable Error Formatter
# ---------------------------------------------------------------------------


def format_hf_plan_table(plan: HFPipelinePlan) -> str:
    """Render a clear human-readable summary of HF hardware, disk, $/hr rates, duration, and USD cost."""
    lines: list[str] = [
        f"=== Plato's Key HF Jobs Hardware & Cost Plan ({plan.hardware_source}) ===",
        f"Recipient : {plan.recipient}",
        f"Donors    : {', '.join(plan.donors) if plan.donors else '(none)'}",
        f"Catalog   : {plan.n_subjects:,} target entities (+ {plan.n_cal_subjects:,} cal) | Staging: {plan.staging_repo} ({plan.staging_repo_type})",
        "",
        f"{'Stage':<10} {'Target':<26} {'Flavor & Specs (GPU / VRAM / RAM / Disk)':<42} {'Disk Req/Avail':<16} {'Rate ($/hr)':<12} {'Est. Time':<11} {'Est. Cost (Low-High)'}",
        "-" * 142,
    ]
    for st in plan.stages:
        tgt_short = st.target if len(st.target) <= 25 else ("..." + st.target[-22:])
        if st.reused:
            hw_str = "(reused cached archive)"
            disk_str = "0.0 / - GB"
            rate_str = "$0.00/hr"
            time_str = "0s"
            cost_str = "$0.00 (cached)"
        elif st.flavor is None:
            hw_str = "local CPU" if (st.stage == "merge" and st.feasible) else f"INFEASIBLE: {st.reason or ''}"[:41]
            disk_str = f"{st.required_disk_gb:.1f} / local" if st.feasible else f"{st.required_disk_gb:.1f} / 0.0 GB"
            rate_str = "$0.00/hr"
            time_str = format_duration(st.expected_minutes * 60.0)
            cost_str = "$0.00 (local)" if st.feasible else "N/A"
        else:
            fl = st.flavor
            if fl.gpu_count > 0:
                gpu_part = f"{fl.gpu_count}x{fl.gpu_model or 'GPU'} {fl.gpu_vram_gb:.0f}GB VRAM"
            else:
                gpu_part = f"{fl.cpu_count}vCPU"
            hw_str = f"{fl.name} ({gpu_part}, {fl.ram_gb:.0f}GB RAM)"
            if len(hw_str) > 41:
                hw_str = hw_str[:38] + "..."
            disk_str = f"{st.required_disk_gb:.1f}/{st.available_disk_gb:.0f} GB"
            rate_str = f"${fl.hourly_cost_usd:.2f}/hr"
            time_str = format_duration(st.expected_minutes * 60.0)
            cost_str = f"${st.expected_cost_usd:.2f} (${st.low_cost_usd:.2f}-${st.high_cost_usd:.2f})"
        lines.append(
            f"{st.stage:<10} {tgt_short:<26} {hw_str:<42} {disk_str:<16} {rate_str:<12} {time_str:<11} {cost_str}"
        )
        if not st.feasible and st.reason:
            lines.append(f"  [!] Infeasible: {st.reason}")

    lines.append("-" * 142)
    lines.append(
        f"Peak stage VRAM: {plan.peak_stage_vram_gb:.1f} GB | Peak stage Disk (weights + npz/work): {plan.peak_stage_disk_gb:.1f} GB"
    )
    lines.append(
        f"Wall-clock est.: ~{format_duration(plan.wall_clock_expected_minutes * 60.0)} "
        f"(total compute: ~{format_duration(plan.total_expected_minutes * 60.0)})"
    )
    lines.append(
        f"Total est. cost: ${plan.total_expected_cost_usd:.2f} "
        f"(range: ${plan.total_low_cost_usd:.2f} - ${plan.total_high_cost_usd:.2f})"
    )
    return "\n".join(lines)


def format_pipeline_error(exc: BaseException, *, stage: str | None = None) -> str:
    """Format a clear, actionable 3-part error message (What failed / Why / How to fix)."""
    msg = str(exc).strip() or type(exc).__name__
    low = msg.lower()
    errno_val = getattr(exc, "errno", None)
    where = f"stage '{stage}'" if stage else "pipeline execution"

    _auth_re = re.compile(
        r"gatedrepoerror|gated\s+(?:repo|model)|(?:http\s*|status\s*)?(?:401|403)\s+(?:client|unauthorized|forbidden|error)|\bunauthorized\b|access\s+restricted"
    )
    _rate_re = re.compile(
        r"(?:(?:http\s*|status(?:\s+code)?\s*)429\b|\b429\s+(?:too\s+many|client|error)\b|\btoo\s+many\s+requests\b|\brate\s*limit)"
    )

    if "hf_token" in low and ("missing" in low or "required" in low or "not set" in low):
        why = "No Hugging Face access token (HF_TOKEN) was found for authenticating remote HF Jobs and private staging repos."
        fix = "Export HF_TOKEN (e.g. `export HF_TOKEN=hf_...` or run `hf auth login`) and retry."
    elif _auth_re.search(low) is not None:
        why = "Hugging Face rejected access to a private or gated model/repo (HTTP 401/403)."
        fix = (
            "1) Accept the model license on its Hugging Face page, "
            "2) verify HF_TOKEN has read+write permissions, and "
            "3) confirm --staging-repo points to a repo your token can access."
        )
    elif _rate_re.search(low) is not None:
        why = "Hugging Face API rate limit (HTTP 429) was hit."
        fix = "Wait 1-2 minutes and re-run; all completed stages and .checkpoints/*.npy chunks will resume automatically."
    elif "out of memory" in low or "cuda oom" in low:
        why = "GPU VRAM was exhausted during model loading or batched extraction."
        fix = (
            "Retry with a smaller --batch-size (e.g. 16 or 32), pass --load-in-4bit, "
            "or specify an explicit --donor MODEL@LAYER for early-exit layer truncation. "
            "Completed chunks in .checkpoints/ will resume automatically."
        )
    elif errno_val == 28 or "no space left on device" in low or "disk insufficient" in low or "ephemeral disk" in low:
        why = "Available disk space was exhausted by model weights and/or .npz work files."
        fix = (
            "Pass explicit @LAYER specs (e.g. MODEL@24) to enable early-exit partial shards, "
            "point --work-dir to a drive with more free space (local), or choose a larger HF flavor / --load-in-4bit. "
            "Completed chunks in .checkpoints/ will resume automatically."
        )
    elif "max_cost_usd" in low:
        why = "Estimated cloud spend exceeded your configured --max-cost-usd ceiling."
        fix = "Raise --max-cost-usd, pass --merge-locally / --load-in-4bit, or run with --dry-run to inspect per-stage costs."
    elif "confirmation required" in low:
        why = "Paid HF Jobs require explicit confirmation before hardware is allocated."
        fix = "Inspect the cost table with --dry-run, then re-run with --yes (or confirm interactively at the prompt)."
    elif "infeasible" in low:
        why = "One or more stages could not fit on any available HF hardware flavor."
        fix = "Review the per-stage infeasibility reasons above (add @LAYER, --load-in-4bit, or reduce catalog size)."
    else:
        why = f"{type(exc).__name__}: {msg}"
        fix = "Check the error details above (set PLATOS_KEY_DEBUG=1 for a full Python traceback); completed stages/chunks will resume on retry."

    return (
        "[platos-key ERROR]\n"
        f"  What failed : {where} ({msg})\n"
        f"  Why         : {why}\n"
        f"  How to fix  : {fix}"
    )


# ---------------------------------------------------------------------------
# HF Space Publishing (Compact Final M_ + G_ Artifacts Only)
# ---------------------------------------------------------------------------


def publish_artifacts_to_space(
    store: ArtifactStore,
    rel_paths: Sequence[str],
    *,
    space_repo: str,
    space_dir: str = "banks",
    private: bool = False,
    token: str | None = None,
    api: Any = None,
) -> list[str]:
    """Upload compact final artifacts (e.g. ``M_...npz`` + ``G_...npz``) from ``store`` into an HF Space."""
    client = api
    if client is None:
        from huggingface_hub import HfApi

        client = HfApi(token=token)

    clean_dir = str(space_dir).strip().strip("/")
    uploaded: list[str] = []
    repo_ensured = False
    for rel in rel_paths:
        if not store.exists(rel):
            continue
        if not repo_ensured:
            ensure_hf_repo(
                client,
                space_repo,
                repo_type="space",
                private=private,
            )
            repo_ensured = True
        local_p = store.get(rel)
        dest_rel = f"{clean_dir}/{Path(rel).name}" if clean_dir else Path(rel).name
        client.upload_file(
            path_or_fileobj=str(local_p),
            path_in_repo=dest_rel,
            repo_id=space_repo,
            repo_type="space",
            commit_message=f"Publish {Path(rel).name} from platos-key pipeline",
        )
        uploaded.append(dest_rel)
    return uploaded


# ---------------------------------------------------------------------------
# Automated HF Jobs DAG Orchestrator
# ---------------------------------------------------------------------------


def _collect_tail_logs(api: Any, job_id: str, *, namespace: str | None = None, max_lines: int = 40) -> str:
    try:
        lines = list(api.fetch_job_logs(job_id=job_id, namespace=namespace))
        return "".join(str(ln) for ln in lines[-max_lines:]).strip()
    except Exception as exc:
        return f"(failed to fetch job logs: {exc})"


def _parse_merge_report_from_logs(
    api: Any,
    job_id: str,
    *,
    namespace: str | None = None,
) -> dict[str, Any] | None:
    """Extract the JSON merge report printed by ``platos-key pipeline merge`` from remote job logs."""
    try:
        text = "".join(str(ln) for ln in api.fetch_job_logs(job_id=job_id, namespace=namespace))
    except Exception:
        return None
    if not text or '"merged_rel_path"' not in text:
        return None
    decoder = json.JSONDecoder()
    pos = text.rfind("{")
    while pos != -1:
        try:
            obj, _ = decoder.raw_decode(text, pos)
            if isinstance(obj, dict) and obj.get("merged_rel_path"):
                return obj
        except Exception:
            pass
        pos = text.rfind("{", 0, pos)
    return None


def _job_stage_str(job_info: Any) -> str:
    st = getattr(job_info, "status", None)
    return str(getattr(st, "stage", "UNKNOWN")).upper()


def _job_running_seconds(job_info: Any) -> float | None:
    durs = getattr(job_info, "durations", None)
    if durs is None:
        return None
    val = getattr(durs, "running_secs", None)
    if val is None:
        val = getattr(durs, "running", None)
    return float(val) if val is not None else None


def _job_scheduling_seconds(job_info: Any) -> float | None:
    durs = getattr(job_info, "durations", None)
    if durs is None:
        return None
    val = getattr(durs, "scheduling_secs", None)
    if val is None:
        val = getattr(durs, "scheduling", None)
    return float(val) if val is not None else None


def run_hf_pipeline(
    cfg: PipelineConfig,
    store: ArtifactStore,
    *,
    api: Any = None,
    hf_token: str | None = None,
    dry_run: bool = False,
    assume_yes: bool = False,
    max_cost_usd: float | None = None,
    max_parallel_jobs: int = 4,
    merge_locally: bool = False,
    publish_space: str | None = None,
    publish_space_dir: str = "banks",
    publish_space_private: bool = False,
    image: str = DEFAULT_HF_CUDA_IMAGE,
    package_spec: str = DEFAULT_HF_PACKAGE_SPEC,
    timeout_s: int | None = None,
    poll_interval_s: float = 10.0,
    namespace: str | None = None,
    manifest_path: str | Path | None = None,
    progress_stream: TextIO | None = None,
    confirm_fn: Callable[[HFPipelinePlan], bool] | None = None,
) -> dict[str, Any]:
    """Plan, allocate hardware, run the full 1-recipient + N-donor DAG on HF Jobs, and optionally publish to a Space."""
    from platos_key.pipeline import run_merge_stage, stage_pipeline_inputs

    if not cfg.staging_repo:
        raise ValueError("cfg.staging_repo is required to run the pipeline on Hugging Face Jobs.")
    token_val = hf_token or os.environ.get("HF_TOKEN")
    if (not dry_run) and api is None and not token_val:
        try:
            from huggingface_hub import get_token

            token_val = get_token()
        except Exception:
            token_val = None
        if not token_val:
            raise RuntimeError(
                "HF_TOKEN is missing or not set. Remote HF Jobs need an authenticated Hugging Face token "
                "to launch compute jobs and upload artifacts to your staging repo."
            )
    client = api
    if client is None:
        from huggingface_hub import HfApi

        client = HfApi(token=token_val)

    plan = plan_hf_pipeline(
        cfg,
        store=store,
        api=client,
        token=token_val,
        merge_locally=merge_locally,
        image=image,
        package_spec=package_spec,
    )
    if not plan.all_feasible:
        bad = [f"{s.stage}({s.target}): {s.reason}" for s in plan.stages if not s.feasible]
        raise RuntimeError("HF Jobs hardware plan infeasible:\n  - " + "\n  - ".join(bad))

    out_stream = sys.stderr if progress_stream is None else progress_stream
    if out_stream is not None:
        out_stream.write(format_hf_plan_table(plan) + "\n")
        out_stream.flush()

    if dry_run:
        return {
            "dry_run": True,
            "plan": plan.to_dict(),
            "jobs": [],
            "published_space_files": [],
        }

    if max_cost_usd is not None and plan.total_expected_cost_usd > float(max_cost_usd):
        raise RuntimeError(
            f"Estimated expected cost (${plan.total_expected_cost_usd:.2f}) exceeds "
            f"max_cost_usd (${float(max_cost_usd):.2f}). Aborting before launching jobs."
        )

    if not assume_yes:
        if confirm_fn is not None:
            if not confirm_fn(plan):
                raise RuntimeError("HF Jobs launch aborted by user confirmation.")
        else:
            raise RuntimeError(
                f"Confirmation required before launching paid HF Jobs "
                f"(expected cost ~${plan.total_expected_cost_usd:.2f}, range "
                f"${plan.total_low_cost_usd:.2f}–${plan.total_high_cost_usd:.2f}). "
                "Pass --yes (or assume_yes=True), or --dry-run to inspect the plan."
            )

    recip_stage = next(s for s in plan.stages if s.stage == "recipient")
    donor_stages = [s for s in plan.stages if s.stage == "donor"]
    gate_stage = next((s for s in plan.stages if s.stage == "gate"), None)
    merge_stage = next((s for s in plan.stages if s.stage == "merge"), None)
    parallel_stages: list[StagePlan] = [s for s in donor_stages if not s.reused]
    if gate_stage is not None and not gate_stage.reused:
        parallel_stages.append(gate_stage)
    has_parallel_step = bool(donor_stages or gate_stage is not None)

    # Count top-level progress steps: stage_inputs + recipient + optional parallel(donors+gate) + optional merge + optional publish_space
    step_ests: list[float] = [
        10.0,  # stage inputs
        recip_stage.expected_minutes * 60.0,
    ]
    if has_parallel_step:
        step_ests.append(max((s.expected_minutes * 60.0 for s in parallel_stages), default=0.0))
    if merge_stage is not None:
        step_ests.append(merge_stage.expected_minutes * 60.0)
    if publish_space:
        step_ests.append(20.0)

    prog = PipelineProgress(
        total_steps=len(step_ests),
        estimated_step_seconds=step_ests,
        stream=progress_stream,
    )

    secrets_dict: dict[str, str] = {"HF_TOKEN": token_val} if token_val else {}
    run_started_at = _utc_now_iso()
    executed_jobs: list[dict[str, Any]] = []
    staged_inputs: list[str] = []
    merge_report: dict[str, Any] | None = None
    published_space_files: list[str] = []
    run_status = "completed"
    run_error: str | None = None

    def _sanitize_hf_label(val: str, max_len: int = 60) -> str:
        return re.sub(r"[^a-zA-Z0-9_-]+", "_", str(val)).strip("_")[:max_len]

    def _submit_stage(st: StagePlan) -> tuple[Any, dict[str, Any]]:
        assert st.flavor is not None
        cmd = _container_bash_command(
            st.cli_args,
            include_bitsandbytes=(st.stage != "merge"),
            package_spec=package_spec,
        )
        labels = {
            "app": "platos-key",
            "platos_stage": _sanitize_hf_label(st.stage),
            "platos_target": _sanitize_hf_label(st.target),
        }
        submitted_at = _utc_now_iso()
        job_info = client.run_job(
            image=image,
            command=cmd,
            secrets=secrets_dict or None,
            flavor=st.flavor.name,
            timeout=timeout_s,
            labels=labels,
            namespace=namespace,
        )
        rec = {
            "id": str(job_info.id),
            "stage": st.stage,
            "target": st.target,
            "flavor": st.flavor.name,
            "url": getattr(job_info, "url", None),
            "status": "SUBMITTED",
            "submitted_at": submitted_at,
            "estimated_minutes": st.expected_minutes,
            "estimated_cost_usd": st.expected_cost_usd,
            "hourly_cost_usd": st.flavor.hourly_cost_usd,
        }
        executed_jobs.append(rec)
        return job_info, rec

    def _record_done(rec: dict[str, Any], done_info: Any) -> None:
        stage_str = _job_stage_str(done_info)
        sched_s = _job_scheduling_seconds(done_info)
        run_s = _job_running_seconds(done_info)
        rec["status"] = stage_str
        rec["ended_at"] = _utc_now_iso()
        rec["scheduling_seconds"] = sched_s
        rec["running_seconds"] = run_s
        if run_s is not None:
            rec["actual_cost_usd"] = round((run_s / 3600.0) * float(rec["hourly_cost_usd"]), 4)

    try:
        # Step 1: Stage inputs
        prog.start_step("stage_inputs", detail=cfg.staging_repo)
        staged_inputs = stage_pipeline_inputs(cfg, store)
        prog.finish_step("stage_inputs", note=f"{len(staged_inputs)} file(s)")

        # Step 2: Recipient job
        prog.start_step("recipient", detail=recip_stage.target)
        if recip_stage.reused:
            prog.finish_step("recipient", note="reused cached R_ archive ($0.00)")
        else:
            r_job, r_rec = _submit_stage(recip_stage)
            done_r = client.wait_for_job(r_job.id, poll_interval=poll_interval_s, namespace=namespace)
            _record_done(r_rec, done_r)
            if _job_stage_str(done_r) != "COMPLETED":
                tail = _collect_tail_logs(client, str(r_job.id), namespace=namespace)
                raise RuntimeError(
                    f"HF Job {r_job.id} (recipient {recip_stage.target}) ended with status "
                    f"{_job_stage_str(done_r)}:\n{tail}"
                )
            prog.finish_step("recipient", note=f"job {r_job.id} on {r_rec['flavor']}")

        # Step 3: Parallel donors (+ optional gate)
        if has_parallel_step:
            prog.start_step(
                "donors_and_gate",
                detail=f"{len(parallel_stages)} remote job(s)" if parallel_stages else "all cached",
            )
            if not parallel_stages:
                prog.finish_step("donors_and_gate", note="all reused ($0.00)")
            else:
                prog.reset_substep_timer()
                completed_n = 0
                total_par = len(parallel_stages)
                batch_lim = max(1, int(max_parallel_jobs))
                for start_idx in range(0, total_par, batch_lim):
                    wave = parallel_stages[start_idx : start_idx + batch_lim]
                    wave_handles: list[tuple[Any, dict[str, Any], StagePlan]] = []
                    for st in wave:
                        j_info, j_rec = _submit_stage(st)
                        wave_handles.append((j_info, j_rec, st))
                    wave_ids = [str(j.id) for j, _, _ in wave_handles]
                    waited = client.wait_for_job(
                        wave_ids if len(wave_ids) > 1 else wave_ids[0],
                        poll_interval=poll_interval_s,
                        namespace=namespace,
                    )
                    done_list = waited if isinstance(waited, list) else [waited]
                    failed_msgs: list[str] = []
                    for (_, j_rec, st), d_info in zip(wave_handles, done_list):
                        _record_done(j_rec, d_info)
                        completed_n += 1
                        prog.update_substep(
                            done=completed_n,
                            total=total_par,
                            label="jobs",
                            detail=f"{st.stage}:{st.target} {_job_stage_str(d_info)}",
                        )
                        if _job_stage_str(d_info) != "COMPLETED":
                            tail = _collect_tail_logs(client, j_rec["id"], namespace=namespace)
                            failed_msgs.append(f"{j_rec['id']} ({st.stage} {st.target}): {_job_stage_str(d_info)}\n{tail}")
                    if failed_msgs:
                        raise RuntimeError("One or more HF Jobs failed:\n" + "\n---\n".join(failed_msgs))
                prog.finish_step("donors_and_gate", note=f"{completed_n}/{total_par} completed")

        # Step 4: Merge (local CPU or remote HF CPU job)
        if cfg.recipient_layer is None and recip_stage.layer is not None:
            cfg.recipient_layer = int(recip_stage.layer)
        pre_merge_banks = set(store.list("banks/")) if (publish_space and merge_stage is not None) else set()
        if merge_stage is not None:
            prog.start_step(
                "merge",
                detail="local CPU" if merge_locally else (merge_stage.flavor.name if merge_stage.flavor else "cpu"),
            )
            if merge_locally:
                merge_method = (
                    normalize_method_tag(cfg.jepa_objective)
                    if (cfg.jepa_refine_pairs or cfg.jepa_refine_path)
                    else "procrustes"
                )
                merge_report = run_merge_stage(
                    cfg,
                    store,
                    method=merge_method,
                    prompt_fingerprint=cfg.prompt_fingerprint(),
                )
                prog.finish_step("merge", note=f"local -> {merge_report['merged_rel_path']}")
            else:
                m_job, m_rec = _submit_stage(merge_stage)
                done_m = client.wait_for_job(m_job.id, poll_interval=poll_interval_s, namespace=namespace)
                _record_done(m_rec, done_m)
                if _job_stage_str(done_m) != "COMPLETED":
                    tail = _collect_tail_logs(client, str(m_job.id), namespace=namespace)
                    raise RuntimeError(f"HF merge job {m_job.id} ended with status {_job_stage_str(done_m)}:\n{tail}")
                merge_report = _parse_merge_report_from_logs(client, str(m_job.id), namespace=namespace)
                prog.finish_step("merge", note=f"job {m_job.id} on {m_rec['flavor']}")

        # Step 5 (optional): Publish merged bank + .md sidecar + individual single-donor banks + gate to Space
        if publish_space:
            prog.start_step("publish_space", detail=publish_space)
            to_publish: list[str] = []
            seen_pub: set[str] = set()

            def _add_pub(rel: str | None) -> None:
                if rel and rel not in seen_pub:
                    seen_pub.add(rel)
                    to_publish.append(rel)

            r_layer = recip_stage.layer
            method = cfg.method_tag()
            merged_rel: str | None = None
            md_rel: str | None = None
            single_bank_rels: list[str] = []

            if merge_report and merge_report.get("merged_rel_path"):
                merged_rel = str(merge_report["merged_rel_path"])
                md_rel = (
                    str(merge_report["markdown_rel_path"])
                    if merge_report.get("markdown_rel_path")
                    else merged_bank_markdown_filename(merged_rel)
                )
                if isinstance(merge_report.get("source_banks"), list):
                    single_bank_rels = [str(p) for p in merge_report["source_banks"]]
            elif r_layer is not None:
                from platos_key.runtime import parse_bank_filename, recipient_key

                rkey = recipient_key(cfg.recipient_model, r_layer)
                post_banks = store.list("banks/")
                new_banks = [f for f in post_banks if f not in pre_merge_banks]

                def _is_matching_merged(rel_f: str) -> bool:
                    parsed = parse_bank_filename(rel_f)
                    return bool(
                        parsed is not None
                        and parsed["kind"] == "merged"
                        and parsed["recipient_key"] == rkey
                        and normalize_method_tag(parsed["method"]) == method
                        and parsed["storage"] == cfg.merged_storage
                        and parsed.get("tag") is None
                    )

                new_merged = [f for f in new_banks if _is_matching_merged(f)]
                if new_merged:
                    merged_rel = new_merged[-1]
                else:
                    # Fallback to expected mix filename for configured donors or any matching merged bank
                    cfg_dkeys = [
                        donor_key(st.model_id, int(st.layer))
                        for st in donor_stages
                        if st.layer is not None
                    ]
                    cand_m = merged_bank_filename(
                        cfg.recipient_model,
                        r_layer,
                        donor_keys=cfg_dkeys,
                        method=method,
                        storage=cfg.merged_storage,
                    )
                    if store.exists(cand_m):
                        merged_rel = cand_m
                    else:
                        all_matching = [f for f in post_banks if _is_matching_merged(f)]
                        if all_matching:
                            # Prefer legacy highest n_donors if present, else last matching merged bank
                            all_matching.sort(
                                key=lambda f: int((parse_bank_filename(f) or {}).get("n_donors") or 0)
                            )
                            merged_rel = all_matching[-1]
                        else:
                            merged_rel = cand_m
                if merged_rel:
                    md_rel = merged_bank_markdown_filename(merged_rel)

            # Always include matching individual single-donor banks so remixing/testing work is preserved
            if not single_bank_rels and r_layer is not None:
                from platos_key.runtime import parse_bank_filename, recipient_key

                rkey = recipient_key(cfg.recipient_model, r_layer)
                for rel_f in store.list("banks/"):
                    parsed = parse_bank_filename(rel_f)
                    if (
                        parsed is not None
                        and parsed["kind"] == "single_donor"
                        and parsed["recipient_key"] == rkey
                        and normalize_method_tag(parsed["method"]) == method
                    ):
                        single_bank_rels.append(rel_f)

            _add_pub(merged_rel)
            _add_pub(md_rel)
            for s_rel in single_bank_rels:
                _add_pub(s_rel)
            if r_layer is not None and gate_stage is not None:
                _add_pub(gate_filename(cfg.recipient_model, r_layer))

            published_space_files = publish_artifacts_to_space(
                store,
                to_publish,
                space_repo=publish_space,
                space_dir=publish_space_dir,
                private=publish_space_private,
                token=token_val,
                api=client,
            )
            prog.finish_step("publish_space", note=f"{len(published_space_files)} file(s) -> {publish_space}")
    except Exception as exc:
        run_status = "failed"
        run_error = str(exc)
        raise
    finally:
        total_actual_cost = round(sum(float(j.get("actual_cost_usd") or 0.0) for j in executed_jobs), 4)
        result: dict[str, Any] = {
            "status": run_status,
            "error": run_error,
            "dry_run": False,
            "started_at": run_started_at,
            "ended_at": _utc_now_iso(),
            "plan": plan.to_dict(),
            "staged_inputs": staged_inputs,
            "jobs": executed_jobs,
            "total_actual_cost_usd": total_actual_cost,
            "merge_report": merge_report,
            "published_space": publish_space,
            "published_space_files": published_space_files,
            "elapsed_s": round(prog.elapsed_seconds(), 2),
        }
        if manifest_path is not None:
            mp = Path(manifest_path)
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.write_text(json.dumps(result, indent=2), encoding="utf-8")

    return result
