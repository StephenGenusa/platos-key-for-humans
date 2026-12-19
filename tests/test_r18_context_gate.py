"""CPU unit tests for Phase R18c ContextGatedMatcher (polysemy disambiguation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import platos_key as pk


def test_is_qualified_symbol() -> None:
    assert pk.is_qualified_symbol("graphlib.TopologicalSorter")
    assert pk.is_qualified_symbol("itertools.batched")
    assert pk.is_qualified_symbol("std::vector")
    assert pk.is_qualified_symbol("FlashAttention")
    assert pk.is_qualified_symbol("QK-Norm")
    assert pk.is_qualified_symbol("drain_oldest")
    assert not pk.is_qualified_symbol("map")
    assert not pk.is_qualified_symbol("yield")
    assert not pk.is_qualified_symbol("Transformer")
    assert not pk.is_qualified_symbol("Adam")


def test_context_gated_matcher_domain_entity_hybrid_and_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    d = 32
    # In-domain cluster centered at +e0, out-of-domain cluster centered at -e0
    dir_dom = np.zeros(d, dtype=np.float32)
    dir_dom[0] = 3.0
    H_pos = rng.normal(0.0, 0.4, size=(40, d)).astype(np.float32) + dir_dom
    H_neg = rng.normal(0.0, 0.4, size=(40, d)).astype(np.float32) - dir_dom

    matcher = pk.SubjectMatcher(
        ["yield", "Transformer", "Adam", "graphlib.TopologicalSorter"],
        denylist=frozenset(),
    )
    cgm = pk.ContextGatedMatcher.fit_domain_gate(matcher, H_pos, H_neg, ridge=0.20)

    # Fit per-entity prototypes
    H_ent = np.stack(
        [
            dir_dom + np.eye(d, dtype=np.float32)[1] * 2.0,
            dir_dom + np.eye(d, dtype=np.float32)[2] * 2.0,
            dir_dom + np.eye(d, dtype=np.float32)[3] * 2.0,
        ],
        axis=0,
    )
    cgm.fit_entity_prototypes(["yield", "Transformer", "Adam"], H_ent, H_neg, ridge=0.20)

    # Polysemous term in-domain vs out-of-domain
    m_yield = matcher.match("Use Python yield inside a generator.")
    assert m_yield is not None
    d_in = cgm.decide(m_yield, H_ent[0], mode="domain")
    d_out = cgm.decide(m_yield, H_neg[0], mode="domain")
    assert d_in.accepted is True and d_in.score > 0.0
    assert d_out.accepted is False and d_out.score < 0.0

    # Entity prototype mode
    e_in = cgm.decide(m_yield, H_ent[0], mode="entity")
    e_out = cgm.decide(m_yield, H_neg[1], mode="entity")
    assert e_in.accepted is True
    assert e_out.accepted is False

    # Hybrid fast path accepts qualified dotted symbol even with out-of-domain vector
    m_qual = matcher.match("Check graphlib.TopologicalSorter for DAGs.")
    assert m_qual is not None
    h_dec = cgm.decide(m_qual, H_neg[0], mode="hybrid")
    assert h_dec.accepted is True and h_dec.reason == "qualified_fastpath"

    # Save / load round-trip
    gate_path = cgm.save_gate(tmp_path / "gate.npz")
    reloaded = pk.ContextGatedMatcher.load_gate(gate_path, matcher)
    assert np.isclose(reloaded.score_domain(H_ent[0]), cgm.score_domain(H_ent[0]), atol=1e-5)
    assert np.isclose(reloaded.score_entity("yield", H_ent[0]) or 0.0, cgm.score_entity("yield", H_ent[0]) or 0.0, atol=1e-5)
