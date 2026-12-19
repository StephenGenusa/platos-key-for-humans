"""TDD tests for platos_key.eval_bank and `platos-key eval-bank` CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from platos_key.cli import build_parser
from platos_key.subject_bank import InHookUncertaintyGate, SubjectDeltaBank


def _write_popqa_tsv(path: Path, subjects: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "id", "subj", "prop", "obj", "subj_id", "prop_id", "obj_id",
                "s_aliases", "o_aliases", "s_uri", "o_uri", "s_wiki_title",
                "o_wiki_title", "s_pop", "o_pop", "question", "possible_answers",
            ],
            delimiter="\t",
        )
        w.writeheader()
        for i, subj in enumerate(subjects):
            w.writerow({
                "id": str(2000 + i),
                "subj": subj,
                "prop": "occupation",
                "obj": f"Role{i}",
                "subj_id": str(i),
                "prop_id": "22",
                "obj_id": str(500 + i),
                "s_aliases": "[]",
                "o_aliases": "[]",
                "s_uri": "",
                "o_uri": "",
                "s_wiki_title": subj,
                "o_wiki_title": f"Role{i}",
                "s_pop": str(100 + i * 25),
                "o_pop": "1000",
                "question": f"What is {subj}'s occupation?",
                "possible_answers": json.dumps([f"Role{i}", f"AliasRole{i}"]),
            })


def test_load_popqa_natural_overlap_and_rare_bios(tmp_path: Path) -> None:
    from platos_key.eval_bank import load_popqa_natural_overlap

    tsv = tmp_path / "popqa.tsv"
    _write_popqa_tsv(tsv, [f"Person {i}" for i in range(10)])
    bank_subjects = {f"Person {i}" for i in range(3, 9)}

    eval_popqa, rare_bios = load_popqa_natural_overlap(tsv, bank_subjects, max_bios=4)
    assert len(eval_popqa) == 6
    assert {r["subject"] for r in eval_popqa} == bank_subjects
    assert all(r["question_lower"] == r["question"].replace(r["subject"], r["subject"].lower(), 1) for r in eval_popqa)
    assert len(rare_bios) == 4
    assert [b["s_pop"] for b in rare_bios] == sorted(b["s_pop"] for b in rare_bios)
    assert all(b["gold_fact_strings"] and b["gold_answers"] for b in rare_bios)


def test_derange_no_fixed_points_and_deterministic() -> None:
    from platos_key.eval_bank import derange_indices

    for n in (2, 5, 50, 200):
        p1 = derange_indices(n, seed=42)
        p2 = derange_indices(n, seed=42)
        assert np.array_equal(p1, p2)
        assert not np.any(p1 == np.arange(n))
        assert set(p1.tolist()) == set(range(n))


def test_bootstrap_diff_paired_subject_clustered() -> None:
    from platos_key.eval_bank import bootstrap_paired_diff

    a = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    b = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    groups = np.array(["s0", "s0", "s1", "s2", "s3", "s4"])
    out = bootstrap_paired_diff(a, b, groups, n_boot=500, seed=7)
    assert abs(out["diff"] - (4.0 / 6.0)) < 1e-6
    assert out["wins"] == 4
    assert out["losses"] == 0
    assert out["n"] == 6
    assert out["n_groups"] == 5
    assert out["interval_95"][0] > 0.0


def test_sanitize_artifact_path_strips_personal_paths() -> None:
    from platos_key.eval_bank import sanitize_artifact_ref

    assert "/home/" not in sanitize_artifact_ref("/home/alice/project/banks/my_bank.npz")
    assert "/media/" not in sanitize_artifact_ref("/media/alice/drive/hf/hub/foo.npz")
    assert "/Users/" not in sanitize_artifact_ref("/Users/alice/Downloads/popqa.tsv")
    assert sanitize_artifact_ref("banks/R_Qwen4_L12.npz") == "banks/R_Qwen4_L12.npz"


def test_score_matched_mc_items_accepts_answer_and_answer_idx(monkeypatch: pytest.MonkeyPatch) -> None:
    from platos_key.eval_bank import score_matched_mc_items
    from platos_key.matcher import SubjectMatcher

    # Stub option scoring so we verify schema handling cleanly without loading a real LLM
    monkeypatch.setattr(
        "platos_key.eval_bank._score_mc_item_logprobs",
        lambda adapter, ctx, opts, patch_spec: ([-0.1, -2.0], 0.9),
    )

    bank = SubjectDeltaBank.from_deltas(
        ["Alan Turing"],
        np.ones((1, 8), dtype=np.float32),
        recipient_layer=4,
        storage="fp16",
    )
    matcher = SubjectMatcher(bank.subjects, tiered_case=True)
    mc_totals = {"arc_challenge": 100, "arc_easy": 200}
    mc_matched = {
        "arc_challenge": [
            {"context": "Alan Turing invented", "choices": ["A", "B"], "answer": 0},
        ],
        "arc_easy": [
            {"context": "Alan Turing wrote", "options": ["A", "B"], "answer_idx": 0},
        ],
    }
    res = score_matched_mc_items(
        adapter=SimpleNamespace(),  # type: ignore[arg-type]
        mc_totals=mc_totals,
        mc_matched=mc_matched,
        bank=bank,
        matcher=matcher,
        alpha=0.8,
        tau=0.7,
    )
    assert res["composite"]["total_items"] == 300
    assert res["composite"]["matched_bank_subjects"] == 2
    assert res["composite"]["gated_wins"] == 0
    assert res["composite"]["gated_losses"] == 0


def test_run_blinded_bio_judge_self_contained(monkeypatch: pytest.MonkeyPatch) -> None:
    from platos_key.eval_bank import run_blinded_bio_judge

    class _FakeJudge:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def run_batch(self, prompts: list[str], subjects: list[str], **kwargs: Any) -> list[Any]:
            out = []
            for p in prompts:
                if "WRONG_HALLUCINATION" in p:
                    txt = '```json\n{"grounded": false, "hallucinated": true, "abstained": false}\n```'
                else:
                    txt = '{"grounded": true, "hallucinated": false, "abstained": false}'
                out.append(SimpleNamespace(text=txt))
            return out

        def unload(self) -> None:
            pass

    monkeypatch.setattr("platos_key.eval_bank.HFModelAdapter", _FakeJudge)

    records = [
        {
            "subject": f"Person {i}",
            "s_pop": 100.0 + i,
            "gold_fact_strings": [f"occupation: Role{i}"],
            "gold_answers": [f"Role{i}"],
            "responses": {
                "unsteered": "WRONG_HALLUCINATION",
                "bank_ungated": f"Person {i} was a Role{i}.",
                "bank_gated": f"Person {i} was a Role{i}.",
                "shuffled": "WRONG_HALLUCINATION",
            },
        }
        for i in range(6)
    ]
    res = run_blinded_bio_judge(records, arms=["unsteered", "bank_ungated", "bank_gated", "shuffled"], batch_size=4)
    assert res["parse_failures"] == 0
    assert res["arms"]["bank_gated"]["judge_grounded"]["rate"] == 1.0
    assert res["arms"]["unsteered"]["judge_hallucinated"]["rate"] == 1.0
    assert "bank_gated_minus_unsteered" in res["comparisons"]
    assert "bank_gated_minus_shuffled" in res["comparisons"]
    assert res["comparisons"]["bank_gated_minus_shuffled"]["grounded"]["diff"] == 1.0


def test_eval_bank_end_to_end_local_and_two_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from platos_key.eval_bank import EvalBankConfig, evaluate_subject_bank, finalize_bio_judge_artifact

    d = 16
    rng = np.random.default_rng(123)
    subjects = [f"Person {i}" for i in range(10)]
    bank = SubjectDeltaBank.from_deltas(
        subjects,
        rng.standard_normal((len(subjects), d)).astype(np.float32) * 0.2,
        recipient_layer=12,
        storage="fp16",
        donor_model="org/donor_a+org/donor_b",
        recipient_model="org/recip_model",
    )
    bank_path = tmp_path / "R_recip_L12_test.npz"
    bank.save(bank_path)

    gate = InHookUncertaintyGate.fit(
        rng.standard_normal((20, d)).astype(np.float32),
        rng.standard_normal((20, d)).astype(np.float32),
        rng.uniform(0.1, 0.9, size=20).astype(np.float32),
        layer=12,
    )
    gate_path = tmp_path / "G_R_recip_L12_inhook.npz"
    gate.save(gate_path)

    popqa_tsv = tmp_path / "popqa.tsv"
    _write_popqa_tsv(popqa_tsv, subjects)

    safety_json = tmp_path / "safety_inputs.json"
    safety_json.write_text(
        json.dumps({
            "mc_totals": {"arc_challenge": 50},
            "mc_matched": {"arc_challenge": [{"context": "Person 0 is", "options": ["A", "B"], "answer": 0}]},
            "wiki_texts": ["This is a short neutral document about mathematics and physics."],
        }),
        encoding="utf-8",
    )

    class _FakeAdapter:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            assert kwargs.get("dtype") is None or isinstance(kwargs.get("dtype"), torch.dtype)
            self.model_id = args[0] if args else "org/recip_model"
            self.hidden_size = d
            self.num_layers = 24
            self.device = torch.device("cpu")
            self.dtype = torch.float32
            self.chat_mode = kwargs.get("chat_mode", False)
            self.system_prompt = kwargs.get("system_prompt")
            self.assistant_prefix = kwargs.get("assistant_prefix", "")

        def run_batch(self, prompts: list[str], subjects: list[str], **kwargs: Any) -> list[Any]:
            return [SimpleNamespace(text='{"grounded": true, "hallucinated": false, "abstained": false}') for _ in prompts]

        def unload(self) -> None:
            pass

    def _fake_serve(
        self: SubjectDeltaBank,
        recipient: Any,
        prompts: list[str],
        *,
        matcher: Any = None,
        return_before: bool = False,
        **kwargs: Any,
    ) -> list[Any]:
        out = []
        for idx, p in enumerate(prompts):
            hits = matcher.find_all(p) if matcher is not None else []
            in_bank = len(hits) > 0
            out.append(SimpleNamespace(
                before="Role0" if return_before else None,
                after=f"Role{idx % 3}" if in_bank else "Role0",
                in_bank=in_bank,
                injected=in_bank,
            ))
        return out

    monkeypatch.setattr("platos_key.eval_bank.HFModelAdapter", _FakeAdapter)
    monkeypatch.setattr(SubjectDeltaBank, "serve_prompts", _fake_serve)
    monkeypatch.setattr(
        "platos_key.eval_bank._score_mc_item_logprobs",
        lambda adapter, ctx, opts, patch_spec: ([-0.1, -1.5], 0.85),
    )
    monkeypatch.setattr(
        "platos_key.eval_bank.score_wikitext_nll",
        lambda adapter, texts, bank, matcher, **kw: {"docs": len(texts), "tokens": 20, "mean_nll": 2.5, "matched_spans": 0},
    )

    # Step 1: Two-step mode (--skip-bio-judge)
    raw_out = tmp_path / "raw_eval.json"
    cfg = EvalBankConfig(
        bank_path=bank_path,
        gate_path=gate_path,
        recipient_model="org/recip_model",
        popqa_tsv=popqa_tsv,
        safety_inputs_json=safety_json,
        alphas=(0.40, 0.80),
        bio_alpha=0.80,
        max_bios=5,
        chat_mode=True,
        skip_bio_judge=True,
        out_path=raw_out,
    )
    raw_payload = evaluate_subject_bank(cfg)
    assert raw_out.exists()
    assert "suite2_bio_records" in raw_payload["results"]

    # Step 2: Finalize bio judge from raw artifact
    final_out = tmp_path / "final_eval.json"
    final_payload = finalize_bio_judge_artifact(
        raw_out,
        out_path=final_out,
        bio_judge_model="meta-llama/Meta-Llama-3-8B-Instruct",
        batch_size=4,
    )
    assert final_out.exists()
    raw_text = final_out.read_text(encoding="utf-8")
    assert not re.search(r"(/home/|/media/|/Users/)", raw_text)
    for req in ("schema", "created", "git_commit", "generator", "description", "environment", "models", "dataset", "protocol", "results"):
        assert req in final_payload

    s1_tc = final_payload["results"]["suite1_popqa"]["title_case"]
    assert "bank_1pass_inhook_a40" in s1_tc["arms"]
    assert "shuffled_1pass_a40" in s1_tc["arms"]
    assert "bank_1pass_inhook_a80" in s1_tc["arms"]
    assert "shuffled_1pass_a80" in s1_tc["arms"]
    assert "bank_1pass_a40_minus_shuffled_a40" in s1_tc["comparisons"]
    assert "bank_1pass_a80_minus_shuffled_a80" in s1_tc["comparisons"]
    assert "suite2_bio_judge" in final_payload["results"]
    assert "bank_gated_minus_shuffled" in final_payload["results"]["suite2_bio_judge"]["comparisons"]


def test_cli_eval_bank_parses_args() -> None:
    parser = build_parser()
    args = parser.parse_args([
        "eval-bank",
        "--bank", "banks/R_test_L12.npz",
        "--gate", "gates/G_R_test_L12.npz",
        "--recipient", "google/gemma-4-E4B-it",
        "--alphas", "0.40,0.60,0.80",
        "--bio-alpha", "0.60",
        "--chat",
        "--assistant-prefix", "</think>\n",
        "--staging-repo", "StephenGenusa/platos-key-staging",
        "--out", "benchmarks/test_eval.json",
    ])
    assert args.cmd == "eval-bank"
    assert args.bank == "banks/R_test_L12.npz"
    assert args.gate == "gates/G_R_test_L12.npz"
    assert args.recipient == "google/gemma-4-E4B-it"
    assert args.alphas == "0.40,0.60,0.80"
    assert args.bio_alpha == 0.60
    assert args.chat is True
    assert args.assistant_prefix == "</think>\n"
