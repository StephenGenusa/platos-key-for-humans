"""Zero-training cross-modal bridges: Centroid Shift, Early Socket & Jacobian Lens.

Primitives for connecting vision, audio, DNA, and other non-text encoders to
frozen LLMs without retraining the host:
- ``pool_visual_mean`` + ``CentroidShiftMap`` / ``fit_centroid_shift_map``: early VLM
  visual-patch mean pooling + single modality-gap centroid shift ``R_text(z) + delta_mu``.
- ``select_early_socket_layers`` + ``EarlySocketPlug``: half-max readability early-socket
  selector (9–27% depth) + closed-form Ridge with deviation-norm matching and zero-training
  cross-host transfer via text-only maps.
- ``pullback_unembeddings`` + ``JacobianLensMap``: pull output-facing unembeddings back
  through context-averaged layer Jacobians (``v_t = J_l^T (g * u_t)``) and align models in
  Jacobian output space without paired input corpora.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from platos_key.maps import (
    AffineMap,
    DeviationNormRidgeMap,
    FloatArray,
    KeyMap,
    ProcrustesMap,
    fit_deviation_norm_ridge,
)


def pool_visual_mean(
    patch_states: ArrayLike,
    *,
    mask: ArrayLike | None = None,
) -> FloatArray:
    """Mean-pool visual patch token states ``(..., n_patches, d)`` into ``(..., d)``.

    When ``mask`` is provided (boolean or 0/1 array of shape ``(..., n_patches)``), only
    active patches contribute to the mean.
    """
    arr = np.asarray(patch_states, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(f"Expected patch_states with ndim >= 2, got shape {arr.shape}")
    if mask is None:
        return np.mean(arr, axis=-2)

    m = np.asarray(mask, dtype=np.float64)
    if m.shape != arr.shape[:-1]:
        raise ValueError(f"mask shape {m.shape} must match patch_states[:-1] {arr.shape[:-1]}")
    weights = m[..., None]
    denom = np.maximum(np.sum(weights, axis=-2), 1e-12)
    return np.sum(arr * weights, axis=-2) / denom


def _serialize_submap(mp: KeyMap) -> dict[str, Any]:
    if isinstance(mp, ProcrustesMap):
        payload: dict[str, Any] = {
            "submap_kind": np.array("procrustes"),
            "sub_mu_a": mp.mu_a,
            "sub_mu_b": mp.mu_b,
            "sub_rotation": mp.rotation,
            "sub_scale": np.array(mp.scale, dtype=np.float64),
            "sub_scale_mode": np.array(mp.scale_mode),
            "sub_meta": np.array(json.dumps(mp.metadata)),
        }
        if mp.channel_scale is not None:
            payload["sub_channel_scale"] = mp.channel_scale
        if mp.donor_channel_scale is not None:
            payload["sub_donor_channel_scale"] = mp.donor_channel_scale
        return payload
    if isinstance(mp, AffineMap):
        return {
            "submap_kind": np.array("affine"),
            "sub_weight": mp.weight,
            "sub_bias": mp.bias,
            "sub_meta": np.array(json.dumps(mp.metadata)),
        }
    if isinstance(mp, DeviationNormRidgeMap):
        return {
            "submap_kind": np.array("deviation_norm_ridge"),
            "sub_mu_a": mp.mu_a,
            "sub_mu_b": mp.mu_b,
            "sub_weight": mp.weight,
            "sub_target_dev_norm": np.array(mp.target_dev_norm, dtype=np.float64),
            "sub_alpha": np.array(mp.alpha, dtype=np.float64),
            "sub_meta": np.array(json.dumps(mp.metadata)),
        }
    raise TypeError(f"Unsupported sub-map type for serialization: {type(mp).__name__}")


def _deserialize_submap(data: Any) -> KeyMap:
    kind = str(data["submap_kind"])
    meta = json.loads(str(data["sub_meta"]))
    if kind == "procrustes":
        return ProcrustesMap(
            mu_a=np.asarray(data["sub_mu_a"], dtype=np.float64),
            mu_b=np.asarray(data["sub_mu_b"], dtype=np.float64),
            rotation=np.asarray(data["sub_rotation"], dtype=np.float64),
            scale=float(data["sub_scale"]),
            scale_mode=str(data["sub_scale_mode"]),  # type: ignore[arg-type]
            metadata=meta,
            channel_scale=(
                np.asarray(data["sub_channel_scale"], dtype=np.float64)
                if "sub_channel_scale" in data
                else None
            ),
            donor_channel_scale=(
                np.asarray(data["sub_donor_channel_scale"], dtype=np.float64)
                if "sub_donor_channel_scale" in data
                else None
            ),
        )
    if kind == "affine":
        return AffineMap(
            weight=np.asarray(data["sub_weight"], dtype=np.float64),
            bias=np.asarray(data["sub_bias"], dtype=np.float64),
            metadata=meta,
        )
    if kind == "deviation_norm_ridge":
        return DeviationNormRidgeMap(
            mu_a=np.asarray(data["sub_mu_a"], dtype=np.float64),
            mu_b=np.asarray(data["sub_mu_b"], dtype=np.float64),
            weight=np.asarray(data["sub_weight"], dtype=np.float64),
            target_dev_norm=float(data["sub_target_dev_norm"]),
            alpha=float(data["sub_alpha"]),
            metadata=meta,
        )
    raise ValueError(f"Unknown serialized submap_kind: {kind!r}")


@dataclass(frozen=True)
class CentroidShiftMap:
    """Text-calibrated ``KeyMap`` plus a single modality-gap centroid shift ``delta_mu``.

    Maps visual states ``z_vis`` into target text space via
    ``text_map.transform(z_vis) + delta_mu``.
    """

    text_map: KeyMap
    delta_mu: FloatArray
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def d_in(self) -> int:
        return int(self.text_map.d_in)

    @property
    def d_out(self) -> int:
        return int(self.text_map.d_out)

    def transform(self, z_a: ArrayLike) -> FloatArray:
        mapped = np.asarray(self.text_map.transform(z_a), dtype=np.float64)
        return mapped + self.delta_mu

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        if p.suffix != ".npz":
            p = p.with_name(p.name + ".npz")
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = _serialize_submap(self.text_map)
        payload["delta_mu"] = self.delta_mu
        payload["metadata_json"] = np.array(json.dumps(self.metadata))
        np.savez(p, **payload)
        return p

    @classmethod
    def load(cls, path: str | Path) -> CentroidShiftMap:
        with np.load(Path(path), allow_pickle=False) as d:
            sub = _deserialize_submap(d)
            return cls(
                text_map=sub,
                delta_mu=np.asarray(d["delta_mu"], dtype=np.float64),
                metadata=json.loads(str(d["metadata_json"])),
            )


def fit_centroid_shift_map(
    text_map: KeyMap,
    Z_visual_val: ArrayLike,
    Z_text_val: ArrayLike,
    *,
    metadata: dict[str, Any] | None = None,
) -> CentroidShiftMap:
    """Compute ``delta_mu = mean(Z_text_val) - mean(text_map(Z_visual_val))`` to close the modality gap."""
    zv = np.asarray(Z_visual_val, dtype=np.float64)
    zt = np.asarray(Z_text_val, dtype=np.float64)
    if zv.ndim != 2 or zt.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got {zv.shape} and {zt.shape}")
    mapped_vis = np.asarray(text_map.transform(zv), dtype=np.float64)
    delta_mu = zt.mean(axis=0) - mapped_vis.mean(axis=0)
    meta = dict(metadata) if metadata else {}
    meta.setdefault("method", "centroid_shift")
    meta["delta_mu_norm"] = float(np.linalg.norm(delta_mu))
    return CentroidShiftMap(text_map=text_map, delta_mu=delta_mu, metadata=meta)


def select_early_socket_layers(
    layer_scores: Mapping[int, float],
    *,
    num_layers: int | None = None,
    low_frac: float = 0.09,
    high_frac: float = 0.27,
    half_max_frac: float = 0.5,
) -> list[int]:
    """Select early foreign-modality socket layers via the half-max readability rule.

    Finds all layers meeting ``score >= min_score + half_max_frac * (max_score - min_score)``.
    Prefers passing layers inside the early ``[low_frac, high_frac]`` depth band when any
    exist; otherwise falls back to the passing layers sorted by ascending depth.
    """
    if not layer_scores:
        raise ValueError("layer_scores must be non-empty")
    items = sorted((int(k), float(v)) for k, v in layer_scores.items())
    vals = [v for _, v in items]
    lo_val, hi_val = min(vals), max(vals)
    threshold = lo_val + float(half_max_frac) * (hi_val - lo_val)
    passing = [idx for idx, val in items if val >= threshold]

    total_layers = int(num_layers) if num_layers is not None else max(idx for idx, _ in items) + 1
    lo_layer = int(np.floor(float(low_frac) * total_layers))
    hi_layer = int(np.ceil(float(high_frac) * total_layers))

    early_passing = [idx for idx in passing if lo_layer <= idx <= hi_layer]
    return early_passing if early_passing else passing


@dataclass(frozen=True)
class EarlySocketPlug:
    """Closed-form Ridge + deviation-norm plug for early host LLM socket layers."""

    base_map: DeviationNormRidgeMap
    socket_layer: int
    host_transfer_map: KeyMap | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def d_in(self) -> int:
        return int(self.base_map.d_in)

    @property
    def d_out(self) -> int:
        if self.host_transfer_map is not None:
            return int(self.host_transfer_map.d_out)
        return int(self.base_map.d_out)

    @classmethod
    def fit(
        cls,
        Z_modality: ArrayLike,
        Z_host: ArrayLike,
        *,
        socket_layer: int,
        alpha: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> EarlySocketPlug:
        base_map = fit_deviation_norm_ridge(
            Z_modality, Z_host, alpha=alpha, metadata={"socket_layer": int(socket_layer)}
        )
        meta = dict(metadata) if metadata else {}
        meta.setdefault("method", "early_socket_plug")
        meta["socket_layer"] = int(socket_layer)
        meta["alpha"] = float(alpha)
        return cls(base_map=base_map, socket_layer=int(socket_layer), metadata=meta)

    def transfer_to_host(
        self,
        text_host1_to_host2: KeyMap,
        *,
        target_socket_layer: int,
    ) -> EarlySocketPlug:
        """Zero-training composition with a text-only Host1 -> Host2 alignment map."""
        if int(text_host1_to_host2.d_in) != self.d_out:
            raise ValueError(
                f"text_host1_to_host2.d_in ({text_host1_to_host2.d_in}) != plug.d_out ({self.d_out})"
            )
        meta = dict(self.metadata)
        meta["transferred_from_layer"] = self.socket_layer
        meta["socket_layer"] = int(target_socket_layer)
        return EarlySocketPlug(
            base_map=self.base_map,
            socket_layer=int(target_socket_layer),
            host_transfer_map=text_host1_to_host2,
            metadata=meta,
        )

    def transform(self, z_a: ArrayLike) -> FloatArray:
        out = self.base_map.transform(z_a)
        if self.host_transfer_map is not None:
            return np.asarray(self.host_transfer_map.transform(out), dtype=np.float64)
        return out

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        if p.suffix != ".npz":
            p = p.with_name(p.name + ".npz")
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "base_mu_a": self.base_map.mu_a,
            "base_mu_b": self.base_map.mu_b,
            "base_weight": self.base_map.weight,
            "base_target_dev_norm": np.array(self.base_map.target_dev_norm, dtype=np.float64),
            "base_alpha": np.array(self.base_map.alpha, dtype=np.float64),
            "base_meta": np.array(json.dumps(self.base_map.metadata)),
            "socket_layer": np.array(self.socket_layer, dtype=np.int64),
            "has_transfer": np.array(self.host_transfer_map is not None),
            "metadata_json": np.array(json.dumps(self.metadata)),
        }
        if self.host_transfer_map is not None:
            payload.update(_serialize_submap(self.host_transfer_map))
        np.savez(p, **payload)
        return p

    @classmethod
    def load(cls, path: str | Path) -> EarlySocketPlug:
        with np.load(Path(path), allow_pickle=False) as d:
            base = DeviationNormRidgeMap(
                mu_a=np.asarray(d["base_mu_a"], dtype=np.float64),
                mu_b=np.asarray(d["base_mu_b"], dtype=np.float64),
                weight=np.asarray(d["base_weight"], dtype=np.float64),
                target_dev_norm=float(d["base_target_dev_norm"]),
                alpha=float(d["base_alpha"]),
                metadata=json.loads(str(d["base_meta"])),
            )
            transfer = _deserialize_submap(d) if bool(d["has_transfer"]) else None
            return cls(
                base_map=base,
                socket_layer=int(d["socket_layer"]),
                host_transfer_map=transfer,
                metadata=json.loads(str(d["metadata_json"])),
            )


def pullback_unembeddings(
    jacobian: ArrayLike,
    unembeddings: ArrayLike,
    *,
    norm_gain: ArrayLike | None = None,
) -> FloatArray:
    """Pull output unembeddings back to layer ``l`` via ``v_t = J_l^T (g * u_t)``.

    Parameters
    ----------
    jacobian:
        Context-averaged layer-to-final Jacobian ``J_l`` of shape ``(d_final, d_l)``.
    unembeddings:
        Vocabulary unembedding rows ``U`` of shape ``(V, d_final)``.
    norm_gain:
        Optional final RMSNorm/LayerNorm gain vector ``g`` of shape ``(d_final,)``.
    """
    J = np.asarray(jacobian, dtype=np.float64)
    U = np.asarray(unembeddings, dtype=np.float64)
    if J.ndim != 2 or U.ndim != 2:
        raise ValueError(f"Expected 2D jacobian and unembeddings, got {J.shape} and {U.shape}")
    if U.shape[1] != J.shape[0]:
        raise ValueError(
            f"unembeddings dim {U.shape[1]} must match jacobian output dim {J.shape[0]}"
        )
    if norm_gain is not None:
        g = np.asarray(norm_gain, dtype=np.float64)
        if g.shape != (J.shape[0],):
            raise ValueError(f"norm_gain shape {g.shape} must match ({J.shape[0]},)")
        U = U * g[None, :]
    return U @ J  # (V, d_l): row t is J_l^T @ (g * u_t)


@dataclass(frozen=True)
class JacobianLensMap:
    """Origin-anchored orthogonal alignment fit in pulled-back Jacobian unembedding space."""

    rotation: FloatArray  # (d_b, d_a)
    scale: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def d_in(self) -> int:
        return int(self.rotation.shape[1])

    @property
    def d_out(self) -> int:
        return int(self.rotation.shape[0])

    @classmethod
    def fit(
        cls,
        jacobian_a: ArrayLike,
        unembeddings_a: ArrayLike,
        jacobian_b: ArrayLike,
        unembeddings_b: ArrayLike,
        *,
        norm_gain_a: ArrayLike | None = None,
        norm_gain_b: ArrayLike | None = None,
        rescale: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> JacobianLensMap:
        """Align layer-``l`` spaces directly from pulled-back vocabulary unembeddings."""
        V_a = pullback_unembeddings(jacobian_a, unembeddings_a, norm_gain=norm_gain_a)
        V_b = pullback_unembeddings(jacobian_b, unembeddings_b, norm_gain=norm_gain_b)
        if V_a.shape[0] != V_b.shape[0]:
            raise ValueError(
                f"Shared vocabulary size mismatch: {V_a.shape[0]} vs {V_b.shape[0]}"
            )
        # Origin-anchored orthogonal Procrustes: V_b ≈ scale * V_a @ R.T
        u, _s, vt = np.linalg.svd(V_b.T @ V_a, full_matrices=False)
        R = u @ vt
        if rescale:
            norm_a = float(np.linalg.norm(V_a))
            norm_b = float(np.linalg.norm(V_b))
            scale = norm_b / max(norm_a, 1e-12)
        else:
            scale = 1.0
        meta = dict(metadata) if metadata else {}
        meta.setdefault("method", "jacobian_lens")
        meta["n_vocab"] = int(V_a.shape[0])
        return cls(rotation=R, scale=scale, metadata=meta)

    def transform(self, z_a: ArrayLike) -> FloatArray:
        arr = np.asarray(z_a, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        out = self.scale * (arr @ self.rotation.T)
        return out[0] if single else out

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        if p.suffix != ".npz":
            p = p.with_name(p.name + ".npz")
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            rotation=self.rotation,
            scale=np.array(self.scale, dtype=np.float64),
            metadata_json=np.array(json.dumps(self.metadata)),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> JacobianLensMap:
        with np.load(Path(path), allow_pickle=False) as d:
            return cls(
                rotation=np.asarray(d["rotation"], dtype=np.float64),
                scale=float(d["scale"]),
                metadata=json.loads(str(d["metadata_json"])),
            )
