"""Lossless Prefix-KV cassettes and bridged cross-model probe routing.

Implements zero-regression Prefix-KV cassette hot-patching paired with zero-label
cross-model probe routing:
- ``KVCassette`` stores lossless per-layer prefix Key/Value tensors with canonical
  SHA-256 integrity hashing and round-trip ``.npz`` persistence.
- ``KVCassetteStore`` manages per-cell cassettes with isolated incremental rebuilds
  (untouched cells stay bit-identical) and lossless sequence-axis concatenation.
- ``BridgedCassetteRouter`` evaluates target-space ``MeanShiftProbe`` sensors
  (ported offline from a donor and calibrated on unlabeled target negatives) to
  route matching prompts to cassettes while keeping unrelated prompts strictly
  unpatched (bit-identical to baseline inference).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray

from platos_key.probes import MeanShiftProbe


def _normalize_kv_tensor(arr: ArrayLike) -> NDArray[np.floating[Any]]:
    """Normalize a KV tensor to contiguous 4D ``(1, n_heads, seq_len, head_dim)`` numpy array."""
    if isinstance(arr, torch.Tensor):
        np_arr = arr.detach().cpu().numpy()
    else:
        np_arr = np.asarray(arr)
    if np_arr.ndim == 3:
        np_arr = np_arr[None, ...]
    if np_arr.ndim != 4 or np_arr.shape[0] != 1:
        raise ValueError(
            f"Expected KV tensor of shape (n_heads, seq_len, head_dim) or "
            f"(1, n_heads, seq_len, head_dim), got {np_arr.shape}"
        )
    return np.ascontiguousarray(np_arr)


def _compute_cassette_sha256(
    cassette_id: str,
    domain: str,
    prefix_text: str,
    keys: Sequence[NDArray[np.floating[Any]]],
    values: Sequence[NDArray[np.floating[Any]]],
) -> str:
    h = hashlib.sha256()
    header = json.dumps(
        {
            "cassette_id": cassette_id,
            "domain": domain,
            "prefix_text": prefix_text,
            "n_layers": len(keys),
        },
        sort_keys=True,
    ).encode("utf-8")
    h.update(header)
    for k, v in zip(keys, values, strict=True):
        kc = np.ascontiguousarray(k)
        vc = np.ascontiguousarray(v)
        h.update(str(kc.dtype).encode("ascii"))
        h.update(str(kc.shape).encode("ascii"))
        h.update(kc.tobytes())
        h.update(str(vc.dtype).encode("ascii"))
        h.update(str(vc.shape).encode("ascii"))
        h.update(vc.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class KVCassette:
    """Lossless precompiled Prefix-KV cassette with SHA-256 integrity hash."""

    cassette_id: str
    domain: str
    prefix_text: str
    prefix_token_count: int
    keys: tuple[NDArray[np.floating[Any]], ...]
    values: tuple[NDArray[np.floating[Any]], ...]
    sha256: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_layers(self) -> int:
        return len(self.keys)

    @classmethod
    def from_kv_pairs(
        cls,
        cassette_id: str,
        prefix_text: str,
        kv_pairs: Sequence[tuple[ArrayLike, ArrayLike]],
        *,
        domain: str = "default",
        metadata: dict[str, Any] | None = None,
    ) -> KVCassette:
        if not kv_pairs:
            raise ValueError("kv_pairs must contain at least one layer")
        keys = tuple(_normalize_kv_tensor(k) for k, _ in kv_pairs)
        values = tuple(_normalize_kv_tensor(v) for _, v in kv_pairs)
        seq_len = int(keys[0].shape[-2])
        for i, (k, v) in enumerate(zip(keys, values, strict=True)):
            if k.shape != v.shape:
                raise ValueError(f"Layer {i} key/value shape mismatch: {k.shape} vs {v.shape}")
            if int(k.shape[-2]) != seq_len:
                raise ValueError(
                    f"Layer {i} seq_len {k.shape[-2]} does not match layer 0 seq_len {seq_len}"
                )
        digest = _compute_cassette_sha256(cassette_id, domain, prefix_text, keys, values)
        return cls(
            cassette_id=cassette_id,
            domain=domain,
            prefix_text=prefix_text,
            prefix_token_count=seq_len,
            keys=keys,
            values=values,
            sha256=digest,
            metadata=dict(metadata) if metadata else {},
        )

    def verify_integrity(self) -> bool:
        """Return True iff stored tensors and metadata match ``self.sha256`` bit-for-bit."""
        expected = _compute_cassette_sha256(
            self.cassette_id, self.domain, self.prefix_text, self.keys, self.values
        )
        return expected == self.sha256

    def to_past_key_values(
        self,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Convert to Hugging Face ``past_key_values`` tuple of ``(K, V)`` torch tensors."""
        out: list[tuple[torch.Tensor, torch.Tensor]] = []
        for k, v in zip(self.keys, self.values, strict=True):
            tk = torch.from_numpy(np.array(k, copy=True))
            tv = torch.from_numpy(np.array(v, copy=True))
            if dtype is not None:
                tk = tk.to(dtype=dtype)
                tv = tv.to(dtype=dtype)
            if device is not None:
                tk = tk.to(device=device)
                tv = tv.to(device=device)
            out.append((tk, tv))
        return tuple(out)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        if p.suffix != ".npz":
            p = p.with_name(p.name + ".npz")
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "meta_json": np.array(
                json.dumps(
                    {
                        "cassette_id": self.cassette_id,
                        "domain": self.domain,
                        "prefix_text": self.prefix_text,
                        "prefix_token_count": self.prefix_token_count,
                        "n_layers": self.n_layers,
                        "sha256": self.sha256,
                        "metadata": self.metadata,
                    }
                )
            )
        }
        for i, (k, v) in enumerate(zip(self.keys, self.values, strict=True)):
            payload[f"k_{i}"] = k
            payload[f"v_{i}"] = v
        np.savez(p, **payload)
        return p

    @classmethod
    def load(cls, path: str | Path, *, verify: bool = True) -> KVCassette:
        p = Path(path)
        with np.load(p, allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"]))
            n_layers = int(meta["n_layers"])
            keys = tuple(np.ascontiguousarray(data[f"k_{i}"]) for i in range(n_layers))
            values = tuple(np.ascontiguousarray(data[f"v_{i}"]) for i in range(n_layers))
        cas = cls(
            cassette_id=str(meta["cassette_id"]),
            domain=str(meta["domain"]),
            prefix_text=str(meta["prefix_text"]),
            prefix_token_count=int(meta["prefix_token_count"]),
            keys=keys,
            values=values,
            sha256=str(meta["sha256"]),
            metadata=dict(meta.get("metadata", {})),
        )
        if verify and not cas.verify_integrity():
            raise ValueError(f"KVCassette integrity check failed for {p}")
        return cas


class KVCassetteStore:
    """Collection of independent Prefix-KV cassette cells with isolated cell rebuilds."""

    def __init__(self, cassettes: Sequence[KVCassette] | None = None) -> None:
        self._cells: dict[str, KVCassette] = {}
        if cassettes:
            for c in cassettes:
                self.add(c)

    def add(self, cassette: KVCassette) -> None:
        if not cassette.verify_integrity():
            raise ValueError(f"Refusing to add corrupted cassette '{cassette.cassette_id}'")
        self._cells[cassette.cassette_id] = cassette

    def get(self, cell_id: str) -> KVCassette:
        if cell_id not in self._cells:
            raise KeyError(f"Unknown cassette cell '{cell_id}'")
        return self._cells[cell_id]

    def __contains__(self, cell_id: str) -> bool:
        return cell_id in self._cells

    def list_ids(self) -> list[str]:
        return list(self._cells.keys())

    def hashes(self) -> dict[str, str]:
        return {cid: cas.sha256 for cid, cas in self._cells.items()}

    def rebuild_cell(self, cell_id: str, new_cassette: KVCassette) -> dict[str, str]:
        """Replace only ``cell_id`` while leaving all untouched cells bit-identical."""
        if new_cassette.cassette_id != cell_id:
            raise ValueError(
                f"new_cassette.cassette_id ({new_cassette.cassette_id!r}) != cell_id ({cell_id!r})"
            )
        if not new_cassette.verify_integrity():
            raise ValueError(f"Refusing to store corrupted cassette '{cell_id}'")
        self._cells[cell_id] = new_cassette
        return self.hashes()

    def concat_cassettes(
        self,
        cell_ids: Sequence[str],
        *,
        cassette_id: str = "composed",
        domain: str = "composed",
    ) -> KVCassette:
        """Losslessly concatenate multiple cassettes along the sequence axis."""
        if not cell_ids:
            raise ValueError("cell_ids must be non-empty")
        items = [self.get(cid) for cid in cell_ids]
        n_layers = items[0].n_layers
        for c in items[1:]:
            if c.n_layers != n_layers:
                raise ValueError(
                    f"Cannot concatenate cassettes with different layer counts: "
                    f"{n_layers} vs {c.n_layers}"
                )
        kv_pairs: list[tuple[NDArray[np.floating[Any]], NDArray[np.floating[Any]]]] = []
        for layer_idx in range(n_layers):
            k_cat = np.concatenate([c.keys[layer_idx] for c in items], axis=-2)
            v_cat = np.concatenate([c.values[layer_idx] for c in items], axis=-2)
            kv_pairs.append((k_cat, v_cat))
        prefix_text = "\n".join(c.prefix_text for c in items)
        return KVCassette.from_kv_pairs(
            cassette_id=cassette_id,
            prefix_text=prefix_text,
            kv_pairs=kv_pairs,
            domain=domain,
            metadata={"composed_from": list(cell_ids)},
        )

    def save(self, directory: str | Path) -> Path:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        manifest: dict[str, Any] = {"cells": []}
        for cid, cas in self._cells.items():
            fname = f"{cid}.npz"
            cas.save(root / fname)
            manifest["cells"].append({"cassette_id": cid, "file": fname, "sha256": cas.sha256})
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return root

    @classmethod
    def load(cls, directory: str | Path, *, verify: bool = True) -> KVCassetteStore:
        root = Path(directory)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        store = cls()
        for entry in manifest["cells"]:
            cas = KVCassette.load(root / entry["file"], verify=verify)
            if verify and cas.sha256 != entry["sha256"]:
                raise ValueError(f"Manifest SHA-256 mismatch for cassette '{entry['cassette_id']}'")
            store.add(cas)
        return store


@dataclass(frozen=True)
class RouteDecision:
    """Routing decision for one prompt evaluated by ``BridgedCassetteRouter``."""

    score: float
    threshold: float
    routed: bool
    cassette_id: str | None
    sha256: str | None


class BridgedCassetteRouter:
    """Zero-regression Prefix-KV router driven by target-space ``MeanShiftProbe`` sensors."""

    def __init__(self, store: KVCassetteStore) -> None:
        self.store = store
        self._routes: list[tuple[str, MeanShiftProbe, float]] = []

    def add_route(
        self,
        cassette_id: str,
        probe: MeanShiftProbe,
        *,
        threshold: float,
    ) -> None:
        if cassette_id not in self.store:
            raise KeyError(f"Cassette '{cassette_id}' is not present in store")
        self._routes.append((cassette_id, probe, float(threshold)))

    def route(self, hidden_state: ArrayLike) -> RouteDecision:
        """Select the highest-margin cassette exceeding its calibrated threshold, or None."""
        h = np.asarray(hidden_state, dtype=np.float64)
        if h.ndim != 1:
            raise ValueError(f"Expected 1D hidden state (d,), got shape {h.shape}")
        if not self._routes:
            return RouteDecision(
                score=float("-inf"),
                threshold=float("inf"),
                routed=False,
                cassette_id=None,
                sha256=None,
            )

        best_margin = float("-inf")
        best_choice: tuple[str, float, float] | None = None
        top_score = float("-inf")
        top_thr = float("inf")

        for cid, probe, thr in self._routes:
            s = float(np.asarray(probe.score(h)).item())
            margin = s - thr
            if margin > best_margin:
                best_margin = margin
                top_score = s
                top_thr = thr
                if s > thr:
                    best_choice = (cid, s, thr)

        if best_choice is not None:
            cid, s, thr = best_choice
            return RouteDecision(
                score=s,
                threshold=thr,
                routed=True,
                cassette_id=cid,
                sha256=self.store.get(cid).sha256,
            )
        return RouteDecision(
            score=top_score,
            threshold=top_thr,
            routed=False,
            cassette_id=None,
            sha256=None,
        )

    def hot_patch_forward(
        self,
        forward_fn: Callable[..., Any],
        prompt_inputs: Any,
        hidden_state: ArrayLike,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[Any, RouteDecision]:
        """Run ``forward_fn`` with routed cassette KV or strictly unpatched (``past_key_values=None``)."""
        decision = self.route(hidden_state)
        if decision.routed and decision.cassette_id is not None:
            pkv = self.store.get(decision.cassette_id).to_past_key_values(
                device=device, dtype=dtype
            )
            return forward_fn(prompt_inputs, past_key_values=pkv), decision
        return forward_fn(prompt_inputs, past_key_values=None), decision
