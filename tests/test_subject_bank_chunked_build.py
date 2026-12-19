"""TDD tests for chunked low-RAM SubjectDeltaBank.build()."""

from __future__ import annotations

import numpy as np
import pytest

from platos_key.maps import ProcrustesMap
from platos_key.subject_bank import SubjectDeltaBank


def test_subject_delta_bank_build_chunked_matches_unchunked_and_bounds_chunk_rows() -> None:
    rng = np.random.default_rng(11)
    n, d_in, d_out = 73, 24, 16
    subjects = [f"Entity {i}" for i in range(n)]
    z_a = rng.standard_normal((n, d_in)).astype(np.float32)
    z_b = rng.standard_normal((n, d_out)).astype(np.float32)
    # Induce Gemma-4-style recipient anisotropy so channel_scale is exercised
    ch = np.ones(d_out, dtype=np.float32)
    ch[:2] = 0.002
    z_b = z_b * ch[None, :]

    km = ProcrustesMap.fit(
        z_a,
        z_b,
        scale_mode="projected_frobenius",
        channel_standardize="auto",
        donor_channel_standardize="auto",
    )
    assert km.channel_scale is not None

    seen_chunk_sizes: list[int] = []

    class _SpyMap:
        def transform(self, x: np.ndarray) -> np.ndarray:
            arr = np.asarray(x)
            seen_chunk_sizes.append(int(arr.shape[0]))
            return km.transform(arr)

    for storage in ("fp32", "fp16", "int8", "int4"):
        seen_chunk_sizes.clear()
        b_full = SubjectDeltaBank.build(
            subjects, z_a, z_b, km, recipient_layer=12, storage=storage, chunk_size=10_000
        )
        b_chunked = SubjectDeltaBank.build(
            subjects, z_a, z_b, _SpyMap(), recipient_layer=12, storage=storage, chunk_size=17  # type: ignore[arg-type]
        )
        assert seen_chunk_sizes == [17, 17, 17, 17, 5]
        assert np.array_equal(b_chunked.all_deltas(), b_full.all_deltas())


def test_subject_delta_bank_build_rejects_invalid_chunk_size() -> None:
    rng = np.random.default_rng(0)
    z = rng.standard_normal((8, 8)).astype(np.float32)
    km = ProcrustesMap.fit(z, z)
    with pytest.raises(ValueError, match="chunk_size"):
        SubjectDeltaBank.build([f"E{i}" for i in range(8)], z, z, km, recipient_layer=4, chunk_size=0)
