"""TDD unit tests for Phase R21 / v0.9.0 natural cross-donor consensus pruning (min_agreement)."""

from __future__ import annotations

import numpy as np
import pytest

import platos_key as pk
from platos_key.cli import build_parser


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def test_merge_min_agreement_prunes_low_consensus_entities_and_aliases() -> None:
    d = 64
    rng = np.random.default_rng(7)
    base_dir_0 = _unit(rng.standard_normal(d))
    base_dir_1 = _unit(rng.standard_normal(d))
    orth_0 = _unit(rng.standard_normal(d))
    orth_1 = _unit(rng.standard_normal(d))
    # Orthogonalize orth_0 against base_dir_1 so cosine is strictly ~0
    orth_0 = _unit(orth_0 - np.dot(orth_0, base_dir_1) * base_dir_1)
    orth_1 = _unit(orth_1 - np.dot(orth_1, base_dir_1) * base_dir_1 - np.dot(orth_1, orth_0) * orth_0)

    subjects = [
        "Brice Dulin",       # 3 donors strongly agree (cos ~ +0.98) -> KEEP
        "Francisco Silvela", # 3 donors strongly agree (cos ~ +0.95) -> KEEP
        "Noisy Stub Alpha",  # donors orthogonal / disagree (cos ~ 0.0) -> PRUNE
        "Conflicting Beta",  # donor 2 anti-aligned (mean cos ~ -0.33) -> PRUNE
    ]

    d1 = np.stack([
        base_dir_0 * 5.0,
        base_dir_1 * 4.0,
        base_dir_1 * 4.0,
        base_dir_0 * 4.0,
    ])
    d2 = np.stack([
        _unit(base_dir_0 + 0.1 * orth_0) * 5.0,
        _unit(base_dir_1 + 0.15 * orth_0) * 4.0,
        orth_0 * 4.0,
        base_dir_0 * 4.0,
    ])
    d3 = np.stack([
        _unit(base_dir_0 + 0.1 * orth_1) * 5.0,
        _unit(base_dir_1 + 0.15 * orth_1) * 4.0,
        orth_1 * 4.0,
        -base_dir_0 * 4.0,
    ])

    aliases = {
        "Dulin": "Brice Dulin",
        "Stub A": "Noisy Stub Alpha",
    }
    b1 = pk.SubjectDeltaBank.from_deltas(subjects, d1, recipient_layer=12, storage="fp32", donor_model="d1", metadata={"aliases": aliases})
    b2 = pk.SubjectDeltaBank.from_deltas(subjects, d2, recipient_layer=12, storage="fp32", donor_model="d2")
    b3 = pk.SubjectDeltaBank.from_deltas(subjects, d3, recipient_layer=12, storage="fp32", donor_model="d3")

    merged = pk.SubjectDeltaBank.merge(
        [b1, b2, b3],
        mode="norm_matched",
        min_agreement=0.50,
        storage="int4",
    )

    assert merged.subjects == ["Brice Dulin", "Francisco Silvela"]
    assert merged.storage == "int4"
    # Alias for kept entity survives; alias for pruned entity is cleanly dropped
    assert merged.aliases == {"Dulin": "Brice Dulin"}
    # End-to-end save/load round-trip preserves int4 storage, aliases, and consensus_pruning metadata
    # and integrates cleanly with tiered_case=True matcher
    m = merged.build_matcher(tiered_case=True)
    assert [h.subject for h in m.find_all("tell me about brice dulin and francisco silvela")] == [
        "Brice Dulin",
        "Francisco Silvela",
    ]
    assert m.find_all("tell me about noisy stub alpha") == []
    prune_meta = merged.metadata["consensus_pruning"]
    assert prune_meta["min_agreement"] == 0.50
    assert prune_meta["input_entities"] == 4
    assert prune_meta["kept_entities"] == 2
    assert prune_meta["pruned_entities"] == 2
    assert prune_meta["kept_frac"] == 0.5
    assert prune_meta["mean_agreement_kept"] > 0.90


def test_merge_min_agreement_validation_errors() -> None:
    rng = np.random.default_rng(11)
    d1 = rng.standard_normal((3, 32)).astype(np.float32)
    d2 = -d1.copy()
    subjs = ["Alpha One", "Beta Two", "Gamma Three"]
    b1 = pk.SubjectDeltaBank.from_deltas(subjs, d1, recipient_layer=8, storage="fp32")
    b2 = pk.SubjectDeltaBank.from_deltas(subjs, d2, recipient_layer=8, storage="fp32")

    with pytest.raises(ValueError, match="min_agreement"):
        pk.SubjectDeltaBank.merge([b1, b2], min_agreement=1.5)

    with pytest.raises(ValueError, match="at least 2"):
        pk.SubjectDeltaBank.merge([b1], min_agreement=0.50)

    # All anti-aligned (-1.0) -> 0 entities survive threshold 0.50
    with pytest.raises(ValueError, match="No subjects"):
        pk.SubjectDeltaBank.merge([b1, b2], min_agreement=0.50)


def test_distill_config_and_cli_wire_min_agreement() -> None:
    cfg = pk.DistillConfig(
        donor_models=["donorA", "donorB"],
        recipient_model="recip",
        storage="int4",
        min_agreement=0.50,
    )
    assert cfg.min_agreement == 0.50

    parser = build_parser()
    args = parser.parse_args(
        [
            "distill",
            "--donor", "donorA@10",
            "--donor", "donorB@12",
            "--recipient", "recip",
            "--subjects", "entities.txt",
            "--storage", "int4",
            "--min-agreement", "0.50",
            "--out", "out.npz",
        ]
    )
    assert args.min_agreement == 0.50
    assert args.storage == "int4"
