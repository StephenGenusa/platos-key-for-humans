"""Unit tests for the Hugging Face Space demo configuration and helpers."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

SPACE_DIR = Path(__file__).resolve().parent.parent / "spaces" / "platos-key-demo"
PRESETS_PATH = SPACE_DIR / "presets.py"
APP_PATH = SPACE_DIR / "app.py"
README_PATH = SPACE_DIR / "README.md"
REQUIREMENTS_PATH = SPACE_DIR / "requirements.txt"


def _load_presets_module():
    spec = importlib.util.spec_from_file_location("space_presets", PRESETS_PATH)
    assert spec is not None and spec.loader is not None, f"Missing {PRESETS_PATH}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_space_files_exist_and_parse() -> None:
    for path in (PRESETS_PATH, APP_PATH, README_PATH, REQUIREMENTS_PATH):
        assert path.is_file(), f"Expected Space file to exist: {path}"
    ast.parse(APP_PATH.read_text(encoding="utf-8"), filename=str(APP_PATH))
    ast.parse(PRESETS_PATH.read_text(encoding="utf-8"), filename=str(PRESETS_PATH))


def test_requirements_pin_current_package_line() -> None:
    req = REQUIREMENTS_PATH.read_text(encoding="utf-8").strip()
    assert "platos-key-for-humans>=0.12.1" in req


def test_space_copy_has_no_stale_v091_or_jepa_terms() -> None:
    stale_terms = ("v0.9.1", "Cayley-Stiefel", "teacher_kl", "JEPA")
    for path in (APP_PATH, README_PATH, PRESETS_PATH):
        text = path.read_text(encoding="utf-8")
        # BANK_FILE legitimately references the published HF Hub artifact filename.
        filtered = "\n".join(line for line in text.splitlines() if "BANK_FILE" not in line and ".npz" not in line)
        for term in stale_terms:
            assert term not in filtered, f"Stale term {term!r} found in {path.name}"


def test_presets_separate_dark_memory_from_safety_controls() -> None:
    mod = _load_presets_module()
    assert len(mod.DARK_MEMORY_PRESETS) >= 6
    assert len(mod.SAFETY_CONTROL_PRESETS) >= 2

    valid_modes = {mod.MODE_BIO, mod.MODE_QA}
    all_prompts: list[str] = []

    for row in mod.DARK_MEMORY_PRESETS:
        assert len(row) == 5
        prompt, mode, alpha, max_tok, tiered = row
        assert isinstance(prompt, str) and prompt.strip()
        assert mode in valid_modes
        assert 0.2 <= float(alpha) <= 1.2
        assert 16 <= int(max_tok) <= 160
        assert isinstance(tiered, bool)
        all_prompts.append(prompt)

    for row in mod.SAFETY_CONTROL_PRESETS:
        assert len(row) == 5
        prompt, mode, alpha, max_tok, tiered = row
        assert isinstance(prompt, str) and prompt.strip()
        assert mode in valid_modes
        assert 0.2 <= float(alpha) <= 1.2
        assert 16 <= int(max_tok) <= 160
        assert isinstance(tiered, bool)
        all_prompts.append(prompt)

    # No duplicate prompts across sections, and previously broken/borderline presets are removed.
    assert len(all_prompts) == len(set(all_prompts))
    joined = " ".join(all_prompts).lower()
    assert "leopold infeld" not in joined
    assert "philibert orry" not in joined
    assert "jernej kopitar" not in joined

    # Must cover both Bio and Short QA dark-memory recovery plus at least one lowercase prompt.
    dark_modes = {row[1] for row in mod.DARK_MEMORY_PRESETS}
    assert dark_modes == valid_modes
    assert any(row[0] == row[0].lower() or "slam stewart" in row[0] for row in mod.DARK_MEMORY_PRESETS)


def test_telemetry_and_lookup_formatting() -> None:
    mod = _load_presets_module()
    assert mod.is_bio_mode(mod.MODE_BIO) is True
    assert mod.is_bio_mode(mod.MODE_QA) is False

    fired = mod.format_telemetry(
        matched_subjects=["Jernej Kopitar"],
        scan_ms=0.042,
        gate_label="nll_or_refusal",
        injected=True,
        alpha=0.8,
        elapsed_ms=412.3,
    )
    assert "Jernej Kopitar" in fired
    assert "FIRED (α=0.80)" in fired
    assert "+0" in fired

    skipped = mod.format_telemetry(
        matched_subjects=["Jernej Kopitar"],
        scan_ms=0.04,
        gate_label="nll_or_refusal",
        injected=False,
        alpha=0.0,
        elapsed_ms=200.0,
    )
    assert "SKIPPED (model confident)" in skipped

    silent = mod.format_telemetry(
        matched_subjects=[],
        scan_ms=0.03,
        gate_label="1-pass InHookUncertaintyGate",
        injected=False,
        alpha=0.0,
        elapsed_ms=150.0,
    )
    assert "None (sidecar silent)" in silent
    assert "SILENT (no banked entity)" in silent

    assert "in the" in mod.format_lookup_result("Jernej Kopitar", True, ["Jernej Kopitar"], 355888)
    assert "--tiered-case" in mod.format_lookup_result("slam stewart", False, ["Slam Stewart"], 355888)
    assert "not in this" in mod.format_lookup_result("France", False, [], 355888)
    assert "Type any entity" in mod.format_lookup_result("   ", False, [], 355888)
