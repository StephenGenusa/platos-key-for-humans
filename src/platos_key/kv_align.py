"""Pre-RoPE cross-family KV-cache alignment, Two-Block PLS hub, 3-bit packing & Words-Before-KV.

Primitives for portable cross-family KV transfer:
- ``apply_rope`` / ``invert_rope``: exact rotary positional embedding and its pre-RoPE inverse
  (supporting both rotate-half and interleaved layouts), enabling length-generalizing KV rotation.
- ``TwoBlockPLSMap``: regularized two-block Partial Least Squares / canonical hub map that
  isolates shared cross-family variance while discarding private family variance.
- ``quantize_unit_sphere_3bit`` / ``dequantize_unit_sphere_3bit``: 3-bit bit-packed unit-sphere
  quantization with float16 norm storage.
- ``select_high_surprisal_words``, ``format_words_before_kv_prompt``, ``scale_translated_kv``:
  Words-Before-KV hybrid protocol with ``v_scale=0.5`` value scaling.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from platos_key.maps import FloatArray


def _rope_cos_sin(
    seq_len: int,
    head_dim: int,
    *,
    positions: ArrayLike | None = None,
    rope_theta: float = 10000.0,
) -> tuple[FloatArray, FloatArray]:
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    half = head_dim // 2
    if positions is None:
        pos = np.arange(seq_len, dtype=np.float64)
    else:
        pos = np.asarray(positions, dtype=np.float64)
        if pos.ndim != 1 or pos.shape[0] != seq_len:
            raise ValueError(f"positions must be 1D of length {seq_len}, got {pos.shape}")
    inv_freq = 1.0 / (float(rope_theta) ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    angles = np.outer(pos, inv_freq)  # (seq_len, half)
    assert angles.shape == (seq_len, half)
    return np.cos(angles), np.sin(angles)


def _rotate_rope(
    x: ArrayLike,
    *,
    sign: float,
    positions: ArrayLike | None = None,
    rope_theta: float = 10000.0,
    interleaved: bool = False,
) -> FloatArray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(f"Expected tensor of shape (..., seq_len, head_dim), got {arr.shape}")
    seq_len, head_dim = arr.shape[-2], arr.shape[-1]
    cos, sin = _rope_cos_sin(seq_len, head_dim, positions=positions, rope_theta=rope_theta)
    sin = sign * sin
    # Broadcast (seq_len, half) over leading dimensions
    bshape = (1,) * (arr.ndim - 2) + cos.shape
    cos_b = cos.reshape(bshape)
    sin_b = sin.reshape(bshape)

    out = np.empty_like(arr)
    if interleaved:
        x1 = arr[..., 0::2]
        x2 = arr[..., 1::2]
        out[..., 0::2] = x1 * cos_b - x2 * sin_b
        out[..., 1::2] = x1 * sin_b + x2 * cos_b
    else:
        half = head_dim // 2
        x1 = arr[..., :half]
        x2 = arr[..., half:]
        out[..., :half] = x1 * cos_b - x2 * sin_b
        out[..., half:] = x1 * sin_b + x2 * cos_b
    return out


def apply_rope(
    x: ArrayLike,
    *,
    positions: ArrayLike | None = None,
    rope_theta: float = 10000.0,
    interleaved: bool = False,
) -> FloatArray:
    """Apply rotary positional embeddings to ``(..., seq_len, head_dim)`` keys/queries."""
    return _rotate_rope(
        x, sign=1.0, positions=positions, rope_theta=rope_theta, interleaved=interleaved
    )


def invert_rope(
    x: ArrayLike,
    *,
    positions: ArrayLike | None = None,
    rope_theta: float = 10000.0,
    interleaved: bool = False,
) -> FloatArray:
    """Exact pre-RoPE inverse of ``apply_rope`` (rotates by ``-theta``)."""
    return _rotate_rope(
        x, sign=-1.0, positions=positions, rope_theta=rope_theta, interleaved=interleaved
    )


def _inv_sqrt_psd(cov: FloatArray, reg: float) -> FloatArray:
    sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    floor = max(float(reg), 1e-12)
    eigvals_reg = np.maximum(eigvals, 0.0) + floor
    return (eigvecs * (eigvals_reg ** -0.5)[None, :]) @ eigvecs.T


@dataclass(frozen=True)
class TwoBlockPLSMap:
    """Regularized two-block PLS / canonical hub map discarding private family variance.

    Encodes model A states into a shared ``k``-dimensional hub via ``to_hub``, and
    decodes hub coordinates into model B space via ``from_hub`` (satisfying ``KeyMap``).
    """

    mu_a: FloatArray
    mu_b: FloatArray
    encoder_a: FloatArray  # (d_a, k)
    decoder_b: FloatArray  # (k, d_b)
    canonical_correlations: FloatArray  # (k,)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def d_in(self) -> int:
        return int(self.encoder_a.shape[0])

    @property
    def d_out(self) -> int:
        return int(self.decoder_b.shape[1])

    @property
    def hub_dim(self) -> int:
        return int(self.encoder_a.shape[1])

    @classmethod
    def fit(
        cls,
        Z_a: ArrayLike,
        Z_b: ArrayLike,
        *,
        n_components: int = 64,
        reg: float = 1e-3,
        metadata: dict[str, Any] | None = None,
    ) -> TwoBlockPLSMap:
        Za = np.asarray(Z_a, dtype=np.float64)
        Zb = np.asarray(Z_b, dtype=np.float64)
        if Za.ndim != 2 or Zb.ndim != 2:
            raise ValueError(f"Expected 2D arrays, got {Za.shape} and {Zb.shape}")
        if Za.shape[0] != Zb.shape[0]:
            raise ValueError(f"Sample count mismatch: {Za.shape[0]} vs {Zb.shape[0]}")

        n, d_a = Za.shape
        d_b = Zb.shape[1]
        k = min(int(n_components), d_a, d_b, n - 1)
        if k < 1:
            raise ValueError(f"n_components must be >= 1, got usable k={k}")

        mu_a = Za.mean(axis=0)
        mu_b = Zb.mean(axis=0)
        Xa = Za - mu_a
        Xb = Zb - mu_b

        denom = float(max(1, n - 1))
        cov_a = (Xa.T @ Xa) / denom
        cov_b = (Xb.T @ Xb) / denom
        cov_ab = (Xa.T @ Xb) / denom

        # Scale ridge proportionally to mean variance so reg is dimensionless
        reg_a = float(reg) * max(float(np.trace(cov_a)) / d_a, 1e-12)
        reg_b = float(reg) * max(float(np.trace(cov_b)) / d_b, 1e-12)

        inv_sqrt_a = _inv_sqrt_psd(cov_a, reg_a)
        inv_sqrt_b = _inv_sqrt_psd(cov_b, reg_b)

        m_mat = inv_sqrt_a @ cov_ab @ inv_sqrt_b
        u, s, vt = np.linalg.svd(m_mat, full_matrices=False)
        u_k = u[:, :k]
        v_k = vt[:k].T
        rho_k = np.clip(s[:k], 0.0, 1.0)

        encoder_a = inv_sqrt_a @ u_k  # (d_a, k)
        encoder_b = inv_sqrt_b @ v_k  # (d_b, k)

        # Canonical shared-subspace decoder into B via pseudoinverse of encoder_b:
        # Since encoder_b spans only B's shared canonical subspace (orthogonal to private noise),
        # pinv(encoder_b) reconstructs the shared component without amplifying B's private variance.
        decoder_b = rho_k[:, None] * np.linalg.pinv(encoder_b)  # (k, d_b)

        meta = dict(metadata) if metadata else {}
        meta.setdefault("method", "two_block_pls")
        meta["n_components"] = k
        meta["reg"] = float(reg)

        return cls(
            mu_a=mu_a,
            mu_b=mu_b,
            encoder_a=encoder_a,
            decoder_b=decoder_b,
            canonical_correlations=rho_k,
            metadata=meta,
        )

    def to_hub(self, z_a: ArrayLike) -> FloatArray:
        arr = np.asarray(z_a, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        h = (arr - self.mu_a) @ self.encoder_a
        return h[0] if single else h

    def from_hub(self, h: ArrayLike) -> FloatArray:
        arr = np.asarray(h, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        out = arr @ self.decoder_b + self.mu_b
        return out[0] if single else out

    def transform(self, z_a: ArrayLike) -> FloatArray:
        return self.from_hub(self.to_hub(z_a))

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        if p.suffix != ".npz":
            p = p.with_name(p.name + ".npz")
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            mu_a=self.mu_a,
            mu_b=self.mu_b,
            encoder_a=self.encoder_a,
            decoder_b=self.decoder_b,
            canonical_correlations=self.canonical_correlations,
            metadata_json=np.array(json.dumps(self.metadata)),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> TwoBlockPLSMap:
        with np.load(Path(path), allow_pickle=False) as d:
            return cls(
                mu_a=np.asarray(d["mu_a"], dtype=np.float64),
                mu_b=np.asarray(d["mu_b"], dtype=np.float64),
                encoder_a=np.asarray(d["encoder_a"], dtype=np.float64),
                decoder_b=np.asarray(d["decoder_b"], dtype=np.float64),
                canonical_correlations=np.asarray(d["canonical_correlations"], dtype=np.float64),
                metadata=json.loads(str(d["metadata_json"])),
            )


def quantize_unit_sphere_3bit(
    x: ArrayLike,
    *,
    clip_sigma: float = 2.5,
) -> dict[str, Any]:
    """Pack vectors ``(..., d)`` into 3-bit unit-sphere codes + float16 L2 norms."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError("Input must be at least 1D")
    orig_shape = tuple(int(s) for s in arr.shape)
    d = orig_shape[-1]
    flat = arr.reshape(-1, d)

    norms = np.linalg.norm(flat, axis=1)
    unit = flat / np.maximum(norms[:, None], 1e-12)
    # Unit-sphere coordinates have RMS = 1 / sqrt(d) -> rescale to unit RMS
    scaled = np.clip(unit * np.sqrt(float(d)), -float(clip_sigma), float(clip_sigma))
    # Uniformly quantize [-clip_sigma, +clip_sigma] into 8 levels (0..7)
    step = (2.0 * float(clip_sigma)) / 7.0
    codes = np.rint((scaled + float(clip_sigma)) / step).astype(np.uint8)
    codes = np.clip(codes, 0, 7)

    # Bit-pack 3 bits per coordinate via numpy.packbits
    flat_codes = codes.ravel()
    bits = np.stack(
        [(flat_codes >> 2) & 1, (flat_codes >> 1) & 1, flat_codes & 1],
        axis=1,
    ).ravel()
    packed_codes = np.packbits(bits)

    return {
        "packed_codes": packed_codes,
        "norms": norms.astype(np.float16),
        "shape": orig_shape,
        "clip_sigma": float(clip_sigma),
    }


def dequantize_unit_sphere_3bit(packed: dict[str, Any]) -> NDArray[np.float32]:
    """Unpack 3-bit unit-sphere representation back to float32 vectors."""
    orig_shape = tuple(int(s) for s in packed["shape"])
    d = orig_shape[-1]
    clip_sigma = float(packed["clip_sigma"])
    norms = np.asarray(packed["norms"], dtype=np.float64)
    n_elems = int(np.prod(orig_shape))

    bits = np.unpackbits(packed["packed_codes"])[: 3 * n_elems].reshape(n_elems, 3)
    codes = ((bits[:, 0] << 2) | (bits[:, 1] << 1) | bits[:, 2]).astype(np.float64)

    step = (2.0 * clip_sigma) / 7.0
    scaled = codes * step - clip_sigma
    vecs = scaled.reshape(-1, d)
    # Project strictly back onto unit sphere before restoring norms
    v_norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    unit = vecs / np.maximum(v_norms, 1e-12)
    rec = unit * norms[:, None]
    return rec.reshape(orig_shape).astype(np.float32)


def select_high_surprisal_words(
    words: Sequence[str],
    surprisals: Sequence[float],
    *,
    top_k: int = 16,
    preserve_order: bool = True,
) -> list[str]:
    """Select the ``top_k`` highest-surprisal words (preserving original order by default)."""
    if len(words) != len(surprisals):
        raise ValueError(f"Length mismatch: {len(words)} words vs {len(surprisals)} surprisals")
    if top_k <= 0 or not words:
        return []
    k = min(int(top_k), len(words))
    scores = np.asarray(surprisals, dtype=np.float64)
    top_idx = np.argsort(-scores, kind="mergesort")[:k]
    if preserve_order:
        top_idx = np.sort(top_idx)
    return [str(words[int(i)]) for i in top_idx]


def format_words_before_kv_prompt(
    high_surprisal_words: Sequence[str],
    query: str,
    *,
    kv_placeholder_slots: int = 0,
    kv_token: str = "<kv>",
) -> str:
    """Format a Words-Before-KV prompt placing high-surprisal words strictly before KV slots."""
    parts: list[str] = []
    if high_surprisal_words:
        parts.append("Keywords: " + " ".join(high_surprisal_words))
    if kv_placeholder_slots > 0:
        parts.append(" ".join([kv_token] * int(kv_placeholder_slots)))
    parts.append(query)
    return "\n".join(parts)


def scale_translated_kv(
    kv_pairs: Sequence[tuple[ArrayLike, ArrayLike]],
    *,
    v_scale: float = 0.5,
    k_scale: float = 1.0,
) -> list[tuple[NDArray[np.floating[Any]], NDArray[np.floating[Any]]]]:
    """Return a copy of translated ``(K, V)`` pairs with ``v_scale`` applied (default ``0.5``)."""
    out: list[tuple[NDArray[np.floating[Any]], NDArray[np.floating[Any]]]] = []
    for k, v in kv_pairs:
        k_arr = np.array(k, copy=True) * k_scale
        v_arr = np.array(v, copy=True) * v_scale
        out.append((k_arr, v_arr))
    return out
