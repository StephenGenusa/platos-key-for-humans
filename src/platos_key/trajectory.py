"""Contiguous multi-layer band trajectory alignment for cross-model transfer."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from platos_key.maps import (
    AffineMap,
    ProcrustesMap,
    ScaleMode,
    _npz_path,
    fit_read_aware_procrustes,
    fit_soft_whitened_procrustes,
)

FloatArray = NDArray[np.float64]
TrajectoryMapKind = Literal["procrustes", "soft_whitened", "read_aware"]


def select_layer_band(
    num_layers: int,
    *,
    low_frac: float = 0.20,
    high_frac: float = 0.80,
    step: int = 1,
) -> list[int]:
    """Return 1-indexed layer numbers spanning ``[low_frac, high_frac]`` of ``num_layers``."""
    n = int(num_layers)
    if n < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if not (0.0 < float(low_frac) <= float(high_frac) <= 1.0):
        raise ValueError(f"Invalid band bounds: low_frac={low_frac}, high_frac={high_frac}")
    if int(step) < 1:
        raise ValueError(f"step must be >= 1, got {step}")

    lo = max(1, int(math.floor(float(low_frac) * n + 0.5)))
    hi = min(n, int(math.floor(float(high_frac) * n + 0.5)))
    if hi < lo:
        hi = lo
    return list(range(lo, hi + 1, int(step)))


def _default_layer_pairs(
    donor_layers: Sequence[int],
    recip_layers: Sequence[int],
) -> list[tuple[int, int]]:
    """Pair sorted recipient layers with proportional donor layers."""
    d_sorted = sorted(int(l) for l in donor_layers)
    r_sorted = sorted(int(l) for l in recip_layers)
    if not d_sorted or not r_sorted:
        raise ValueError("donor_layers and recip_layers must be non-empty.")
    if len(d_sorted) == len(r_sorted):
        return list(zip(d_sorted, r_sorted))
    pairs: list[tuple[int, int]] = []
    n_r = len(r_sorted)
    n_d = len(d_sorted)
    for i, lb in enumerate(r_sorted):
        frac = i / max(1, n_r - 1)
        idx_d = int(round(frac * (n_d - 1)))
        pairs.append((d_sorted[idx_d], lb))
    return pairs


@dataclass(frozen=True)
class TrajectoryMap:
    """Multi-layer contiguous band alignment map across ``(layer_a, layer_b)`` pairs."""

    layer_pairs: list[tuple[int, int]]
    maps: dict[int, ProcrustesMap | AffineMap]  # keyed by recipient layer_b
    map_kind: TrajectoryMapKind = "soft_whitened"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def donor_layers(self) -> list[int]:
        return [la for la, _ in self.layer_pairs]

    @property
    def recipient_layers(self) -> list[int]:
        return [lb for _, lb in self.layer_pairs]

    @classmethod
    def fit(
        cls,
        donor_layers: Mapping[int, ArrayLike],
        recip_layers: Mapping[int, ArrayLike],
        *,
        layer_pairs: Sequence[tuple[int, int]] | None = None,
        map_kind: TrajectoryMapKind = "soft_whitened",
        scale_mode: ScaleMode = "frobenius",
        alpha: float = 0.5,
        gamma: float = 0.02,
        metadata: dict[str, Any] | None = None,
    ) -> TrajectoryMap:
        """Fit per-layer aligned maps over a contiguous band of ``(layer_a, layer_b)`` pairs."""
        pairs = (
            [(int(la), int(lb)) for la, lb in layer_pairs]
            if layer_pairs is not None
            else _default_layer_pairs(list(donor_layers.keys()), list(recip_layers.keys()))
        )
        if not pairs:
            raise ValueError("layer_pairs must be non-empty.")

        fitted: dict[int, ProcrustesMap | AffineMap] = {}
        for la, lb in pairs:
            if la not in donor_layers:
                raise KeyError(f"Donor layer {la} missing from donor_layers.")
            if lb not in recip_layers:
                raise KeyError(f"Recipient layer {lb} missing from recip_layers.")
            Za = donor_layers[la]
            Zb = recip_layers[lb]
            lmeta = {"layer_a": la, "layer_b": lb}
            if map_kind == "procrustes":
                mp: ProcrustesMap | AffineMap = ProcrustesMap.fit(Za, Zb, scale_mode=scale_mode, metadata=lmeta)
            elif map_kind == "soft_whitened":
                mp = fit_soft_whitened_procrustes(Za, Zb, alpha=alpha, gamma=gamma, rescale=True, metadata=lmeta)
            elif map_kind == "read_aware":
                mp = fit_read_aware_procrustes(Za, Zb, scale_mode=scale_mode, metadata=lmeta)
            else:
                raise ValueError(f"Unknown map_kind: {map_kind!r}")
            fitted[lb] = mp

        return cls(
            layer_pairs=pairs,
            maps=fitted,
            map_kind=map_kind,
            metadata=dict(metadata or {}),
        )

    def transform(self, donor_layer_states: Mapping[int, ArrayLike]) -> list[tuple[int, FloatArray]]:
        """Map donor per-layer states into recipient ``[(layer_b, mapped_vec), ...]`` patch tuples."""
        out: list[tuple[int, FloatArray]] = []
        for la, lb in self.layer_pairs:
            if la not in donor_layer_states:
                raise KeyError(f"Missing donor state for layer {la}.")
            mapped = self.maps[lb].transform(donor_layer_states[la])
            out.append((lb, np.asarray(mapped, dtype=np.float64)))
        return out

    def save(self, path: str | Path) -> Path:
        p = _npz_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {
            "trajectory_kind": "trajectory_map",
            "layer_pairs": np.asarray(self.layer_pairs, dtype=np.int64),
            "map_kind": np.array(self.map_kind),
            "metadata": np.array(json.dumps(self.metadata)),
        }
        for idx, (_la, lb) in enumerate(self.layer_pairs):
            aff = self.maps[lb].to_affine()
            arrays[f"w_{idx}"] = aff.weight
            arrays[f"b_{idx}"] = aff.bias
            arrays[f"m_{idx}"] = np.array(json.dumps(aff.metadata))
        np.savez_compressed(p, **arrays)
        return p

    @classmethod
    def load(cls, path: str | Path) -> TrajectoryMap:
        with np.load(path, allow_pickle=False) as d:
            raw_pairs = np.asarray(d["layer_pairs"], dtype=np.int64)
            pairs = [(int(r[0]), int(r[1])) for r in raw_pairs]
            maps: dict[int, ProcrustesMap | AffineMap] = {}
            for idx, (_la, lb) in enumerate(pairs):
                maps[lb] = AffineMap(
                    weight=np.asarray(d[f"w_{idx}"], dtype=np.float64),
                    bias=np.asarray(d[f"b_{idx}"], dtype=np.float64),
                    metadata=json.loads(str(d[f"m_{idx}"])),
                )
            return cls(
                layer_pairs=pairs,
                maps=maps,
                map_kind=str(d["map_kind"]),  # type: ignore[arg-type]
                metadata=json.loads(str(d["metadata"])),
            )
