"""CPU smoke tests verifying all numbered technique example scripts run cleanly with --tiny-cpu."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

EXAMPLE_SCRIPTS = [
    "examples/04_hygiene_and_advanced_maps.py",
    "examples/05_trajectory_band_and_pooling.py",
    "examples/06_woodbury_consolidation_and_diff_kl.py",
    "examples/07_zero_label_probe_transfer.py",
    "examples/08_unpaired_fastica_qap.py",
    "examples/09_kv_cassettes_and_pre_rope_kv.py",
    "examples/10_cross_modal_bridges.py",
    "examples/11_pk_audit_unlearning.py",
]


@pytest.mark.parametrize("rel_path", EXAMPLE_SCRIPTS)
def test_example_runs_cleanly_in_tiny_cpu_mode(rel_path: str) -> None:
    script = REPO_ROOT / rel_path
    assert script.is_file(), f"Missing example script: {script}"
    proc = subprocess.run(
        [sys.executable, str(script), "--tiny-cpu"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"{rel_path} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.stdout.strip(), f"{rel_path} produced no output"
