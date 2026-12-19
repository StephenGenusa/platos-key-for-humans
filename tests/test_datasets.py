"""Unit tests for platos_key.datasets and recall matching."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from platos_key.datasets import (
    Fact,
    build_few_shot_prompt,
    download_counterfact,
    ensure_facts,
    is_answer_settled,
    load_counterfact,
    load_facts_jsonl,
    matches_answer,
    same_relation_candidates,
    sample_swap_partners,
    save_facts_jsonl,
    split_by_subject,
)


@pytest.mark.parametrize(
    "generated,answer,expected",
    [
        (" Paris.", "Paris", True),
        ("paris, France", "Paris", True),
        ("Paris", "Paris", True),
        ("  United Kingdom is", "United Kingdom", True),
        (" United States", "United Kingdom", False),
        (" United States", "United", True),
        (" Frances", "France", False),
        ("Parisian", "Paris", False),
        ("", "Paris", False),
    ],
)
def test_matches_answer(generated: str, answer: str, expected: bool) -> None:
    assert matches_answer(generated, answer) is expected


def test_is_answer_settled() -> None:
    assert is_answer_settled(" Ber", "Paris") is False
    assert is_answer_settled(" Par", "Paris") is None
    assert is_answer_settled(" Paris", "Paris") is None  # boundary char not yet seen
    assert is_answer_settled(" Paris.", "Paris") is True
    assert is_answer_settled(" Parisian", "Paris") is False
    assert is_answer_settled(" Par\ufffd", "Paris") is None


def test_split_and_partner_sampling() -> None:
    facts = [
        Fact(i, "P1", f"Subj{i // 2}", f"The capital of Subj{i // 2} is", f"Ans{i}", True)
        for i in range(40)
    ]
    splits = split_by_subject(facts, seed=0)
    by_split = {s: {facts[i].subject for i, sp in enumerate(splits) if sp == s} for s in ("train", "val", "test")}
    # Zero subject leakage across splits
    assert by_split["train"].isdisjoint(by_split["val"])
    assert by_split["train"].isdisjoint(by_split["test"])
    assert by_split["val"].isdisjoint(by_split["test"])

    # Assign shared first token for even/odd pairs to verify first-token exclusion
    first_tok = [i // 4 for i in range(len(facts))]
    pairs = sample_swap_partners(facts, list(range(len(facts))), first_tok, cap=25, seed=1)
    assert len(pairs) == 25
    for i, j in pairs:
        assert facts[i].relation == facts[j].relation
        assert facts[i].subject != facts[j].subject
        assert facts[i].answer.lower() != facts[j].answer.lower()
        assert first_tok[i] != first_tok[j]


def test_few_shot_and_candidates_and_jsonl(tmp_path: Path) -> None:
    facts = [
        Fact(i, "P36", f"Country{i}", f"The capital of Country{i} is", f"City{i}", True, (f"Capital of Country{i}:",))
        for i in range(10)
    ]
    fs = build_few_shot_prompt(facts[0], facts, num_shots=3, seed=0)
    assert fs.endswith(facts[0].prompt)
    assert fs.count("\n") == 3
    assert "City0" not in fs

    cands = same_relation_candidates(facts, facts[0], max_candidates=5, seed=0)
    assert len(cands) == 5
    assert cands[0] == "City0"
    assert len(set(cands)) == 5

    out = save_facts_jsonl(facts, tmp_path / "facts.jsonl")
    reloaded = load_facts_jsonl(out)
    assert reloaded == facts


def test_local_counterfact_loading() -> None:
    cf_path = Path(__file__).resolve().parents[1] / "research" / "counterfact.json"
    if not cf_path.exists():
        pytest.skip("local research/counterfact.json not present")
    facts = load_counterfact(cf_path, max_mode_share=0.15)
    assert len(facts) == 21232
    assert len({f.relation for f in facts}) == 34
    eval_facts = [f for f in facts if f.is_eval]
    assert len(eval_facts) == 9645
    assert len({f.relation for f in eval_facts}) == 15
    assert sum(1 for f in facts if f.paraphrases) > 15000


def test_download_counterfact_and_ensure_facts_offline(tmp_path: Path) -> None:
    # Build a tiny local CounterFact JSON and serve it via file:// URL (no network required)
    mini_cf = [
        {
            "requested_rewrite": {
                "relation_id": "P36",
                "subject": "France",
                "prompt": "The capital of {} is",
                "target_true": {"str": "Paris"},
            },
            "paraphrase_prompts": ["Capital city of France is"],
        },
        {
            "requested_rewrite": {
                "relation_id": "P36",
                "subject": "Germany",
                "prompt": "The capital of {} is",
                "target_true": {"str": "Berlin"},
            },
            "paraphrase_prompts": [],
        },
    ]
    src = tmp_path / "source_cf.json"
    raw = json.dumps(mini_cf).encode("utf-8")
    src.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    file_url = src.as_uri()

    dest = tmp_path / "nested" / "counterfact.json"

    # Missing file without download=True raises helpful error mentioning --download-facts
    with pytest.raises(FileNotFoundError, match="--download-facts"):
        ensure_facts(dest, download=False)

    # Bad SHA-256 rejects download and leaves no partial file behind
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_counterfact(dest, url=file_url, expected_sha256="0" * 64)
    assert not dest.exists()

    # Valid download + ensure_facts loads both records cleanly
    facts = ensure_facts(dest, download=True, url=file_url, expected_sha256=sha)
    assert dest.exists()
    assert len(facts) == 2
    assert facts[0].subject == "France" and facts[0].answer == "Paris"

    # Subsequent call skips download when file already exists
    assert download_counterfact(dest, url="http://invalid.example/unused", expected_sha256="0" * 64) == dest
