"""Phase R21c unit tests: tiered case-sensitivity, common-word collision defense, and backend selection."""

from __future__ import annotations

import numpy as np
import pytest

from platos_key import (
    TIERED_COMMON_WORDS,
    SidecarConfig,
    SubjectDeltaBank,
    SubjectMatcher,
)
from platos_key.cli import build_parser
from platos_key.matcher import _needs_exact_case


def test_tiered_case_rescues_lowercase_multiword_proper_names() -> None:
    subjects = [
        "Brice Dulin",
        "Francisco Silvela",
        "Jernej Kopitar",
        "University of Bologna",
        "Battle of Trafalgar",
        "Occupation",
        "Falling",
        "Switch",
        "New World",
        "The Office",
        "Common Law",
        "The Boys",
        "Falling Rocks",
        "pembrolizumab",
        "myasthenia gravis",
        "torch.nn.Linear",
    ]
    m = SubjectMatcher(subjects, tiered_case=True)
    st = m.stats()
    assert st["tiered_case"] is True
    assert st["case_sensitive"] is False
    assert st["case_sensitive_patterns"] > 0
    assert st["case_insensitive_patterns"] > 0

    # Lowercase unambiguous multi-word proper names MUST match
    assert [h.subject for h in m.find_all("tell me about brice dulin and francisco silvela")] == [
        "Brice Dulin",
        "Francisco Silvela",
    ]
    assert [h.subject for h in m.find_all("who studied at the university of bologna?")] == [
        "University of Bologna",
    ]
    assert [h.subject for h in m.find_all("what happened at the battle of trafalgar?")] == [
        "Battle of Trafalgar",
    ]

    # Single-word cased titles & all-common-word multi-word titles MUST NOT match lowercase prose
    assert m.find_all("her occupation is falling behind when flipping a switch") == []
    assert m.find_all("they moved to a new world after leaving the office under common law") == []
    assert m.find_all("the boys watched falling rocks on the trail") == []

    # Exact Title-Case of those same titles MUST STILL match
    assert [h.subject for h in m.find_all("Who directed New World and The Office?")] == [
        "New World",
        "The Office",
    ]
    assert [h.subject for h in m.find_all("What is the genre of Occupation?")] == ["Occupation"]
    assert [h.subject for h in m.find_all("Who created The Boys?")] == ["The Boys"]

    # Lowercase specialist terms and qualified symbols match regardless of case
    assert [h.subject for h in m.find_all("How does pembrolizumab work?")] == ["pembrolizumab"]
    assert [h.subject for h in m.find_all("Pembrolizumab treats melanoma.")] == ["pembrolizumab"]
    assert [h.subject for h in m.find_all("Explain myasthenia gravis.")] == ["myasthenia gravis"]
    assert [h.subject for h in m.find_all("Use torch.nn.Linear in PyTorch.")] == ["torch.nn.Linear"]


def test_tiered_case_multi_whitespace_exact_check() -> None:
    m = SubjectMatcher(["New World", "Brice Dulin"], tiered_case=True)
    # Double whitespace in exact-case match normalizes properly
    hits = m.find_all("Watch  New  World  tonight")
    assert len(hits) == 1
    assert hits[0].subject == "New World"
    # Lowercase with double whitespace stays blocked
    assert m.find_all("in a  new  world") == []
    # Lowercase proper name with newline still matches
    hits2 = m.find_all("Who is\nbrice\tdulin?")
    assert len(hits2) == 1
    assert hits2[0].subject == "Brice Dulin"


def test_case_sensitive_overrides_tiered_case() -> None:
    m = SubjectMatcher(["Brice Dulin"], case_sensitive=True, tiered_case=True)
    assert m.case_sensitive is True
    assert m.tiered_case is False
    assert m.find_all("brice dulin") == []
    assert [h.subject for h in m.find_all("Brice Dulin")] == ["Brice Dulin"]


def test_needs_exact_case_helper_rules() -> None:
    assert _needs_exact_case("Switch", TIERED_COMMON_WORDS) is True
    assert _needs_exact_case("Paris", TIERED_COMMON_WORDS) is True
    assert _needs_exact_case("GeneRally", TIERED_COMMON_WORDS) is True
    assert _needs_exact_case("New World", TIERED_COMMON_WORDS) is True
    assert _needs_exact_case("The Greatest", TIERED_COMMON_WORDS) is True
    assert _needs_exact_case("The Fossil", TIERED_COMMON_WORDS) is True
    assert _needs_exact_case("100 Years", TIERED_COMMON_WORDS) is True
    assert _needs_exact_case("The Boys", TIERED_COMMON_WORDS) is True
    assert _needs_exact_case("Brice Dulin", TIERED_COMMON_WORDS) is False
    assert _needs_exact_case("pembrolizumab", TIERED_COMMON_WORDS) is False
    assert _needs_exact_case("torch.nn.Linear", TIERED_COMMON_WORDS) is False


def test_subject_bank_and_cli_wire_tiered_case() -> None:
    rng = np.random.default_rng(0)
    bank = SubjectDeltaBank.from_deltas(
        subjects=["Brice Dulin", "Occupation"],
        deltas=rng.standard_normal((2, 16)).astype(np.float32),
        recipient_layer=12,
        storage="int8",
    )
    m = bank.build_matcher(tiered_case=True)
    assert m.tiered_case is True
    assert [h.subject for h in m.find_all("brice dulin")] == ["Brice Dulin"]
    assert m.find_all("her occupation") == []

    cfg = SidecarConfig(tiered_case_matcher=True)
    assert cfg.tiered_case_matcher is True

    parser = build_parser()
    args = parser.parse_args(["serve", "--bank", "dummy.npz", "--tiered-case"])
    assert args.tiered_case is True
    assert args.case_sensitive is False


def test_python_backend_explicit_and_missing_ahocorasick_guard() -> None:
    m = SubjectMatcher(["Brice Dulin"], tiered_case=True, backend="python")
    assert m.backend_name == "python"
    assert [h.subject for h in m.find_all("brice dulin")] == ["Brice Dulin"]

    try:
        import ahocorasick  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="pyahocorasick"):
            SubjectMatcher(["Brice Dulin"], backend="ahocorasick")
