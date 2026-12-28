"""Closed-form representation alignment maps for Plato's Key.

Implements the exact Plato's Key mapping from Hazy Research (25 Nov 2026):

    z_hat_B = mu_B + s * R @ (z_A - mu_A)
    Z_tilde_B @ Z_tilde_A.T = U @ Sigma @ V.T
    R = U @ V.T
    s = ||Z_tilde_B||_F / ||Z_tilde_A||_F

Note on matrix orientation:
    All public Python APIs accept row-major sample matrices ``Z_a`` of shape
    ``(N, d_a)`` and ``Z_b`` of shape ``(N, d_b)``, where each row is one key.
    In column-major notation (blog Eq. 1), ``Z_tilde_B @ Z_tilde_A.T`` equals
    ``B.T @ A`` for centered row-major ``A = Z_a - mu_a`` and ``B = Z_b - mu_b``.
    ``R`` has shape ``(d_b, d_a)`` so column application ``R @ z_a`` equals
    row-batch application ``z_a @ R.T``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
ScaleMode = Literal["frobenius", "projected_frobenius", "least_squares", "unit"]


def _npz_path(path: str | Path) -> Path:
    """Ensure ``.npz`` suffix without truncating dotted names like ``qwen25_1.5b``."""
    p = Path(path)
    return p if p.suffix == ".npz" else p.with_name(p.name + ".npz")


def _as_2d_float64(x: ArrayLike, name: str) -> FloatArray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D (N, d), got shape {arr.shape}")
    if arr.shape[0] < 2:
        raise ValueError(f"{name} needs at least 2 samples, got {arr.shape[0]}")
    return arr


def _apply_affine(
    z: ArrayLike,
    mu_a: FloatArray,
    mu_b: FloatArray,
    matrix: FloatArray,
    scale: float = 1.0,
) -> FloatArray:
    arr = np.asarray(z, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != mu_a.shape[0]:
        raise ValueError(
            f"Expected input of shape (d_a,) or (M, d_a) with d_a={mu_a.shape[0]}, "
            f"got {arr.shape}"
        )
    out = mu_b + scale * ((arr - mu_a) @ matrix.T)
    return out[0] if single else out


@runtime_checkable
class KeyMap(Protocol):
    """Protocol satisfied by all representation transfer maps."""

    @property
    def d_in(self) -> int: ...

    @property
    def d_out(self) -> int: ...

    def transform(self, z_a: ArrayLike) -> FloatArray: ...


@dataclass(frozen=True)
class ProcrustesMap:
    """Orthogonal (or semi-orthogonal) Procrustes rotation + global scalar scale.

    Maps donor keys ``z_A in R^{d_a}`` into recipient space ``R^{d_b}`` via:
        ``z_hat_B = mu_b + scale * R @ (z_A - mu_a)``
    """

    mu_a: FloatArray
    mu_b: FloatArray
    rotation: FloatArray  # shape (d_b, d_a)
    scale: float
    scale_mode: ScaleMode = "frobenius"
    metadata: dict[str, Any] = field(default_factory=dict)
    channel_scale: FloatArray | None = None  # optional per-channel recipient std (Diagonal-Metric Procrustes)
    donor_channel_scale: FloatArray | None = None  # optional per-channel donor std (R22c anisotropic donors)

    @property
    def d_in(self) -> int:
        return int(self.rotation.shape[1])

    @property
    def d_out(self) -> int:
        return int(self.rotation.shape[0])

    @staticmethod
    def needs_channel_standardization(
        Z_b: ArrayLike,
        *,
        med_over_p01_threshold: float = 10.0,
    ) -> tuple[bool, float]:
        """Detect micro-channel / high-gain LayerNorm anisotropy (e.g., Gemma-4-E2B).

        Normal transformers (Llama, Qwen, Mistral) have ``median(std) / p01(std) ≈ 1.1–1.4``.
        Gemma-4-E2B has ``~100–270`` micro-channels with ``act_std ≈ 0.001–0.004`` paired
        with ``500–800x`` LayerNorm weights (``median / p01 ≈ 80–95``).
        """
        arr = _as_2d_float64(Z_b, "Z_b")
        stds = arr.std(axis=0)
        med = float(np.median(stds))
        if med <= 0.0:
            return False, 0.0
        p01 = float(np.quantile(stds, 0.01))
        ratio = med / max(p01, 1e-12)
        return bool(ratio > float(med_over_p01_threshold)), ratio

    @classmethod
    def fit(
        cls,
        Z_a: ArrayLike,
        Z_b: ArrayLike,
        *,
        scale_mode: ScaleMode = "frobenius",
        channel_standardize: bool | Literal["auto"] = False,
        donor_channel_standardize: bool | Literal["auto"] = False,
        metadata: dict[str, Any] | None = None,
        device: Any = None,
    ) -> ProcrustesMap:
        """Fit closed-form orthogonal Procrustes map on paired training keys.

        When ``N < min(d_a, d_b)`` (common for 7B/8B+ models), uses an exact
        float64 QR-reduced SVD on the ``N x N`` core matrix with full orthogonal
        nullspace completion — yielding the exact same semi-orthogonal optimum
        ``max_{R^T R = I} tr(R^T B^T A)`` up to ~20x faster on GPU.

        When ``channel_standardize=True`` (or ``"auto"`` when recipient states exhibit
        extreme micro-channel anisotropy such as Gemma-4-E2B's ``med/p01 ≈ 90``),
        fits Procrustes on channel-standardized recipient states
        ``(Z_b - mu_b) / sigma_b`` and stores ``channel_scale = sigma_b`` to restore
        every channel's exact natural variance without PCA rank loss.

        When ``donor_channel_standardize=True`` (or ``"auto"`` for anisotropic donors
        such as Gemma-4-E4B with ``med/p01 ≈ 85``), standardizes donor channels by
        ``donor_channel_scale = sigma_a`` before fitting Procrustes and applies the
        same normalization at transform time.
        """
        A_raw = _as_2d_float64(Z_a, "Z_a")
        B_raw = _as_2d_float64(Z_b, "Z_b")
        if A_raw.shape[0] != B_raw.shape[0]:
            raise ValueError(
                f"Z_a and Z_b must have equal sample count, got {A_raw.shape[0]} vs {B_raw.shape[0]}"
            )
        if scale_mode not in ("frobenius", "projected_frobenius", "least_squares", "unit"):
            raise ValueError(f"Unknown scale_mode: {scale_mode!r}")

        if channel_standardize == "auto":
            use_cstd, cstd_ratio = cls.needs_channel_standardization(B_raw)
        elif isinstance(channel_standardize, bool):
            use_cstd = channel_standardize
            _, cstd_ratio = cls.needs_channel_standardization(B_raw)
        else:
            raise ValueError(f"channel_standardize must be bool or 'auto', got {channel_standardize!r}")

        if donor_channel_standardize == "auto":
            use_dcstd, dcstd_ratio = cls.needs_channel_standardization(A_raw)
        elif isinstance(donor_channel_standardize, bool):
            use_dcstd = donor_channel_standardize
            _, dcstd_ratio = cls.needs_channel_standardization(A_raw)
        else:
            raise ValueError(
                f"donor_channel_standardize must be bool or 'auto', got {donor_channel_standardize!r}"
            )

        donor_channel_scale: FloatArray | None = None
        mu_a_orig = A_raw.mean(axis=0)
        if use_dcstd:
            stds_a = A_raw.std(axis=0)
            med_std_a = float(np.median(stds_a))
            floor_a = max(1e-3 * med_std_a, 1e-12)
            donor_channel_scale = np.maximum(stds_a, floor_a).astype(np.float64)
            A_fit = (A_raw - mu_a_orig[None, :]) / donor_channel_scale[None, :]
        else:
            A_fit = A_raw

        channel_scale: FloatArray | None = None
        mu_b_orig = B_raw.mean(axis=0)
        if use_cstd:
            stds_b = B_raw.std(axis=0)
            med_std = float(np.median(stds_b))
            floor = max(1e-3 * med_std, 1e-12)
            channel_scale = np.maximum(stds_b, floor).astype(np.float64)
            B_fit = (B_raw - mu_b_orig[None, :]) / channel_scale[None, :]
        else:
            B_fit = B_raw

        n, d_a = A_fit.shape
        d_b = B_fit.shape[1]
        d_min = min(d_a, d_b)

        use_cuda = False
        if device is not None and str(device) != "cpu":
            import torch

            if torch.cuda.is_available() and torch.device(device).type == "cuda":
                use_cuda = True

        if use_cuda:
            import torch

            with torch.inference_mode():
                At_raw = torch.as_tensor(A_fit, device=device, dtype=torch.float64)
                Bt_raw = torch.as_tensor(B_fit, device=device, dtype=torch.float64)
                mu_a_t = At_raw.mean(dim=0)
                mu_b_t = Bt_raw.mean(dim=0)
                At = At_raw - mu_a_t
                Bt = Bt_raw - mu_b_t
                norm_a = float(torch.linalg.norm(At, ord="fro").item())
                norm_b = float(torch.linalg.norm(Bt, ord="fro").item())
                if norm_a == 0.0:
                    raise ValueError("Centered Z_a has zero Frobenius norm; cannot fit scale.")
                if n < d_min:
                    Qa, Ra = torch.linalg.qr(At.T, mode="complete")
                    Qb, Rb = torch.linalg.qr(Bt.T, mode="complete")
                    Us, sv_t, Vts = torch.linalg.svd(Rb[:n] @ Ra[:n].T, full_matrices=False)
                    R_t = (Qb[:, :n] @ (Us @ Vts)) @ Qa[:, :n].T + Qb[:, n:d_min] @ Qa[:, n:d_min].T
                else:
                    U_t, sv_t, Vt_t = torch.linalg.svd(Bt.T @ At, full_matrices=False)
                    R_t = U_t @ Vt_t
                mu_a = mu_a_orig if use_dcstd else mu_a_t.cpu().numpy()
                mu_b = mu_b_orig if use_cstd else mu_b_t.cpu().numpy()
                R = R_t.cpu().numpy()
                sv_sum = float(sv_t.sum().item())
                proj_norm = (
                    float(torch.linalg.norm(At @ R_t.T, ord="fro").item())
                    if scale_mode == "projected_frobenius"
                    else norm_a
                )
        else:
            mu_a_fit = A_fit.mean(axis=0)
            mu_b_fit = B_fit.mean(axis=0)
            A = A_fit - mu_a_fit
            B = B_fit - mu_b_fit
            norm_a = float(np.linalg.norm(A, ord="fro"))
            norm_b = float(np.linalg.norm(B, ord="fro"))
            if norm_a == 0.0:
                raise ValueError("Centered Z_a has zero Frobenius norm; cannot fit scale.")
            if n < int(0.75 * d_min) and d_min >= 512:
                Qa, Ra = np.linalg.qr(A.T, mode="complete")
                Qb, Rb = np.linalg.qr(B.T, mode="complete")
                Us, singular_values, Vts = np.linalg.svd(Rb[:n] @ Ra[:n].T, full_matrices=False)
                R = (Qb[:, :n] @ (Us @ Vts)) @ Qa[:, :n].T + Qb[:, n:d_min] @ Qa[:, n:d_min].T
            else:
                # Thin SVD of Z_tilde_B @ Z_tilde_A.T (= B.T @ A in row-major)
                U, singular_values, Vt = np.linalg.svd(B.T @ A, full_matrices=False)
                R = U @ Vt
            sv_sum = float(np.sum(singular_values))
            proj_norm = (
                float(np.linalg.norm(A @ R.T, ord="fro"))
                if scale_mode == "projected_frobenius"
                else norm_a
            )
            mu_a = mu_a_orig if use_dcstd else mu_a_fit
            mu_b = mu_b_orig if use_cstd else mu_b_fit

        if scale_mode == "frobenius":
            s = norm_b / norm_a
        elif scale_mode == "projected_frobenius":
            # Exact norm match after semi-orthogonal projection R when d_a > d_b
            s = norm_b / proj_norm if proj_norm > 0.0 else norm_b / norm_a
        elif scale_mode == "least_squares":
            # Minimizes ||B - s * A @ R.T||_F^2 -> tr(Sigma) / ||A||_F^2
            s = float(sv_sum / (norm_a ** 2))
        else:
            s = 1.0

        meta_out = dict(metadata or {})
        if use_cstd:
            meta_out["channel_standardize"] = True
            meta_out["channel_std_med_over_p01"] = round(float(cstd_ratio), 2)
        if use_dcstd:
            meta_out["donor_channel_standardize"] = True
            meta_out["donor_channel_std_med_over_p01"] = round(float(dcstd_ratio), 2)

        return cls(
            mu_a=mu_a,
            mu_b=mu_b,
            rotation=R,
            scale=s,
            scale_mode=scale_mode,
            metadata=meta_out,
            channel_scale=channel_scale,
            donor_channel_scale=donor_channel_scale,
        )

    def transform(self, z_a: ArrayLike) -> FloatArray:
        if self.channel_scale is None and self.donor_channel_scale is None:
            return _apply_affine(z_a, self.mu_a, self.mu_b, self.rotation, self.scale)
        arr = np.asarray(z_a, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.rotation.shape[1]:
            raise ValueError(f"Expected last dim {self.rotation.shape[1]}, got {arr.shape}")
        centered = arr - self.mu_a
        if self.donor_channel_scale is not None:
            centered = centered / self.donor_channel_scale[None, :]
        mapped = self.scale * (centered @ self.rotation.T)
        if self.channel_scale is not None:
            mapped = mapped * self.channel_scale[None, :]
        out = self.mu_b + mapped
        return out[0] if single else out

    def inverse(self) -> ProcrustesMap:
        """Return exact inverse map when d_in == d_out (or transpose pseudo-inverse)."""
        if self.scale == 0.0:
            raise ValueError("Cannot invert map with zero scale.")
        if self.channel_scale is not None or self.donor_channel_scale is not None:
            raise ValueError(
                "Cannot return a pure ProcrustesMap inverse when channel_scale or donor_channel_scale is set; "
                "use to_affine() or fit the reverse direction."
            )
        return ProcrustesMap(
            mu_a=self.mu_b.copy(),
            mu_b=self.mu_a.copy(),
            rotation=self.rotation.T.copy(),
            scale=1.0 / self.scale,
            scale_mode=self.scale_mode,
            metadata={**self.metadata, "inverted": True},
        )

    def to_affine(self) -> AffineMap:
        """Convert to a general AffineMap for exact composition / chaining."""
        W = self.scale * self.rotation
        if self.donor_channel_scale is not None:
            W = W / self.donor_channel_scale[None, :]
        if self.channel_scale is not None:
            W = self.channel_scale[:, None] * W
        b = self.mu_b - W @ self.mu_a
        return AffineMap(weight=W, bias=b, metadata=dict(self.metadata))

    def save(self, path: str | Path) -> Path:
        p = _npz_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "map_type": "procrustes",
            "mu_a": self.mu_a,
            "mu_b": self.mu_b,
            "rotation": self.rotation,
            "scale": np.array(self.scale, dtype=np.float64),
            "scale_mode": np.array(self.scale_mode),
            "metadata": np.array(json.dumps(self.metadata)),
        }
        if self.channel_scale is not None:
            payload["channel_scale"] = self.channel_scale
        if self.donor_channel_scale is not None:
            payload["donor_channel_scale"] = self.donor_channel_scale
        np.savez(p, **payload)
        return p

    @classmethod
    def load(cls, path: str | Path) -> ProcrustesMap:
        with np.load(path, allow_pickle=False) as data:
            return cls(
                mu_a=np.asarray(data["mu_a"], dtype=np.float64),
                mu_b=np.asarray(data["mu_b"], dtype=np.float64),
                rotation=np.asarray(data["rotation"], dtype=np.float64),
                scale=float(data["scale"]),
                scale_mode=str(data["scale_mode"]),  # type: ignore[arg-type]
                metadata=json.loads(str(data["metadata"])),
                channel_scale=(
                    np.asarray(data["channel_scale"], dtype=np.float64)
                    if "channel_scale" in data.files
                    else None
                ),
                donor_channel_scale=(
                    np.asarray(data["donor_channel_scale"], dtype=np.float64)
                    if "donor_channel_scale" in data.files
                    else None
                ),
            )


@dataclass(frozen=True)
class AffineMap:
    """General affine map ``z_hat_B = z_A @ weight.T + bias``.

    Used for exact chaining (``A -> B -> C`` without running model B),
    ridge regression ablations, and whitened rotations.
    """

    weight: FloatArray  # shape (d_out, d_in)
    bias: FloatArray  # shape (d_out,)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def d_in(self) -> int:
        return int(self.weight.shape[1])

    @property
    def d_out(self) -> int:
        return int(self.weight.shape[0])

    def transform(self, z_a: ArrayLike) -> FloatArray:
        arr = np.asarray(z_a, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.d_in:
            raise ValueError(f"Expected last dim {self.d_in}, got {arr.shape}")
        out = arr @ self.weight.T + self.bias
        return out[0] if single else out

    def to_affine(self) -> AffineMap:
        return self

    def save(self, path: str | Path) -> Path:
        p = _npz_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            map_type="affine",
            weight=self.weight,
            bias=self.bias,
            metadata=np.array(json.dumps(self.metadata)),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> AffineMap:
        with np.load(path, allow_pickle=False) as data:
            return cls(
                weight=np.asarray(data["weight"], dtype=np.float64),
                bias=np.asarray(data["bias"], dtype=np.float64),
                metadata=json.loads(str(data["metadata"])),
            )


def compose_maps(*maps: ProcrustesMap | PCACompressedMap | AffineMap) -> AffineMap:
    """Compose a sequence of maps ``m_1, m_2, ..., m_k`` into one exact AffineMap.

    Evaluates ``m_k(...m_2(m_1(z)))`` without running any intermediate model.
    Supports Plato's Key Section 2 chaining (``A -> B -> C``) and hub routing.
    """
    if not maps:
        raise ValueError("compose_maps requires at least one map.")
    cur = maps[0].to_affine()
    chain_meta = [dict(cur.metadata)]
    for nxt_raw in maps[1:]:
        nxt = nxt_raw.to_affine()
        if cur.d_out != nxt.d_in:
            raise ValueError(
                f"Dimension mismatch while composing maps: {cur.d_out} != {nxt.d_in}"
            )
        W = nxt.weight @ cur.weight
        b = nxt.weight @ cur.bias + nxt.bias
        chain_meta.append(dict(nxt.metadata))
        cur = AffineMap(weight=W, bias=b, metadata={"chain": chain_meta})
    return cur


@dataclass(frozen=True)
class PCACompressedMap:
    """Plato's Key Section 2 PCA-compressed Procrustes map.

    Reduces donor and recipient centered training keys to their top ``rank``
    principal components, fits a Procrustes rotation + global scale in the
    compressed space, and reconstructs into recipient space while setting
    discarded recipient components to their training mean (``mu_b``).
    """

    mu_a: FloatArray
    mu_b: FloatArray
    basis_a: FloatArray  # shape (d_a, rank) - orthonormal columns
    basis_b: FloatArray  # shape (d_b, rank) - orthonormal columns
    core_map: ProcrustesMap  # rank -> rank
    rank: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def d_in(self) -> int:
        return int(self.mu_a.shape[0])

    @property
    def d_out(self) -> int:
        return int(self.mu_b.shape[0])

    @classmethod
    def fit(
        cls,
        Z_a: ArrayLike,
        Z_b: ArrayLike,
        rank: int,
        *,
        scale_mode: ScaleMode = "frobenius",
        metadata: dict[str, Any] | None = None,
    ) -> PCACompressedMap:
        A_raw = _as_2d_float64(Z_a, "Z_a")
        B_raw = _as_2d_float64(Z_b, "Z_b")
        if A_raw.shape[0] != B_raw.shape[0]:
            raise ValueError("Z_a and Z_b must have equal sample count.")

        max_rank = min(A_raw.shape[0], A_raw.shape[1], B_raw.shape[1])
        if rank < 1 or rank > max_rank:
            raise ValueError(f"rank must be in [1, {max_rank}], got {rank}")

        mu_a = A_raw.mean(axis=0)
        mu_b = B_raw.mean(axis=0)
        A = A_raw - mu_a
        B = B_raw - mu_b

        # Top-r right singular vectors = top-r principal directions
        _, _, Vt_a = np.linalg.svd(A, full_matrices=False)
        _, _, Vt_b = np.linalg.svd(B, full_matrices=False)
        basis_a = Vt_a[:rank].T  # (d_a, rank)
        basis_b = Vt_b[:rank].T  # (d_b, rank)

        A_proj = A @ basis_a  # (N, rank), already centered
        B_proj = B @ basis_b  # (N, rank), already centered

        core = ProcrustesMap.fit(A_proj, B_proj, scale_mode=scale_mode)
        return cls(
            mu_a=mu_a,
            mu_b=mu_b,
            basis_a=basis_a,
            basis_b=basis_b,
            core_map=core,
            rank=rank,
            metadata=dict(metadata or {}),
        )

    def transform(self, z_a: ArrayLike) -> FloatArray:
        arr = np.asarray(z_a, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        proj_a = (arr - self.mu_a) @ self.basis_a
        proj_b = self.core_map.transform(proj_a)
        # Reconstruct in recipient space; orthogonal complement stays at 0 -> mu_b
        out = self.mu_b + proj_b @ self.basis_b.T
        return out[0] if single else out

    def to_affine(self) -> AffineMap:
        core_aff = self.core_map.to_affine()
        W = self.basis_b @ core_aff.weight @ self.basis_a.T
        b = self.mu_b + self.basis_b @ core_aff.bias - W @ self.mu_a
        return AffineMap(weight=W, bias=b, metadata={**self.metadata, "rank": self.rank})

    def save(self, path: str | Path) -> Path:
        p = _npz_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            map_type="pca_compressed",
            mu_a=self.mu_a,
            mu_b=self.mu_b,
            basis_a=self.basis_a,
            basis_b=self.basis_b,
            core_mu_a=self.core_map.mu_a,
            core_mu_b=self.core_map.mu_b,
            core_rotation=self.core_map.rotation,
            core_scale=np.array(self.core_map.scale, dtype=np.float64),
            core_scale_mode=np.array(self.core_map.scale_mode),
            rank=np.array(self.rank, dtype=np.int64),
            metadata=np.array(json.dumps(self.metadata)),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> PCACompressedMap:
        with np.load(path, allow_pickle=False) as d:
            core = ProcrustesMap(
                mu_a=np.asarray(d["core_mu_a"], dtype=np.float64),
                mu_b=np.asarray(d["core_mu_b"], dtype=np.float64),
                rotation=np.asarray(d["core_rotation"], dtype=np.float64),
                scale=float(d["core_scale"]),
                scale_mode=str(d["core_scale_mode"]),  # type: ignore[arg-type]
            )
            return cls(
                mu_a=np.asarray(d["mu_a"], dtype=np.float64),
                mu_b=np.asarray(d["mu_b"], dtype=np.float64),
                basis_a=np.asarray(d["basis_a"], dtype=np.float64),
                basis_b=np.asarray(d["basis_b"], dtype=np.float64),
                core_map=core,
                rank=int(d["rank"]),
                metadata=json.loads(str(d["metadata"])),
            )


def random_semi_orthogonal(
    d_out: int,
    d_in: int,
    rng: np.random.Generator | int | None = None,
) -> FloatArray:
    """Sample a random Haar-distributed orthogonal or semi-orthogonal matrix."""
    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    m, n = max(d_out, d_in), min(d_out, d_in)
    q, r = np.linalg.qr(gen.standard_normal((m, n)))
    # Sign-fix diagonal of R for uniform Haar measure on Stiefel manifold
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs
    return q if d_out >= d_in else q.T


def random_rotation_control(
    base_map: ProcrustesMap,
    seed: int = 0,
) -> ProcrustesMap:
    """Control map: random semi-orthogonal R with the same mu_a, mu_b, scale, and channel scales."""
    R_rand = random_semi_orthogonal(base_map.d_out, base_map.d_in, rng=seed)
    return ProcrustesMap(
        mu_a=base_map.mu_a.copy(),
        mu_b=base_map.mu_b.copy(),
        rotation=R_rand,
        scale=base_map.scale,
        scale_mode=base_map.scale_mode,
        metadata={**base_map.metadata, "control": "random_rotation", "seed": seed},
        channel_scale=None if base_map.channel_scale is None else base_map.channel_scale.copy(),
        donor_channel_scale=None if base_map.donor_channel_scale is None else base_map.donor_channel_scale.copy(),
    )


def shuffled_fit_control(
    Z_a: ArrayLike,
    Z_b: ArrayLike,
    seed: int = 0,
    scale_mode: ScaleMode = "frobenius",
    *,
    channel_standardize: bool | Literal["auto"] = False,
    donor_channel_standardize: bool | Literal["auto"] = False,
    device: Any = None,
) -> ProcrustesMap:
    """Control map: Procrustes fit after randomly permuting donor-recipient pairs."""
    A_raw = _as_2d_float64(Z_a, "Z_a")
    B_raw = _as_2d_float64(Z_b, "Z_b")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(B_raw.shape[0])
    return ProcrustesMap.fit(
        A_raw,
        B_raw[perm],
        scale_mode=scale_mode,
        channel_standardize=channel_standardize,
        donor_channel_standardize=donor_channel_standardize,
        metadata={"control": "shuffled_fit", "seed": seed},
        device=device,
    )


def fit_ridge_map(
    Z_a: ArrayLike,
    Z_b: ArrayLike,
    *,
    alpha: float = 1.0,
    rescale: bool = False,
) -> AffineMap:
    """Fit ridge regression map (with optional Frobenius rescaling, Fig. 2b ablation)."""
    A_raw = _as_2d_float64(Z_a, "Z_a")
    B_raw = _as_2d_float64(Z_b, "Z_b")
    mu_a = A_raw.mean(axis=0)
    mu_b = B_raw.mean(axis=0)
    A = A_raw - mu_a
    B = B_raw - mu_b

    # Solve (A^T A + alpha I) W^T = A^T B via SVD for numerical stability when d > N
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    filt = s / (s ** 2 + alpha)
    # W^T = V @ diag(filt) @ U^T @ B  =>  W = B^T @ U @ diag(filt) @ V^T
    W = (B.T @ U) * filt[None, :] @ Vt

    scale = 1.0
    if rescale:
        pred_centered = A @ W.T
        norm_pred = float(np.linalg.norm(pred_centered, ord="fro"))
        norm_b = float(np.linalg.norm(B, ord="fro"))
        if norm_pred > 0.0:
            scale = norm_b / norm_pred
            W = W * scale

    b = mu_b - W @ mu_a
    return AffineMap(
        weight=W,
        bias=b,
        metadata={"map": "ridge_rescaled" if rescale else "ridge", "alpha": alpha, "scale": scale},
    )


def fit_whitened_rotation_map(
    Z_a: ArrayLike,
    Z_b: ArrayLike,
    *,
    eps: float = 1e-3,
    rescale: bool = True,
) -> AffineMap:
    """Fit a whitened rotation map (Fig. 2b ablation).

    Whitens both centered spaces using ZCA whitening ``(Cov + eps I)^{-1/2}``,
    fits an orthogonal Procrustes rotation in whitened coordinates, and maps
    back into recipient space.
    """
    A_raw = _as_2d_float64(Z_a, "Z_a")
    B_raw = _as_2d_float64(Z_b, "Z_b")
    n = A_raw.shape[0]
    mu_a = A_raw.mean(axis=0)
    mu_b = B_raw.mean(axis=0)
    A = A_raw - mu_a
    B = B_raw - mu_b

    def zca(X: FloatArray) -> tuple[FloatArray, FloatArray]:
        # Economy SVD of X / sqrt(n)
        _, s, Vt = np.linalg.svd(X / np.sqrt(n), full_matrices=False)
        inv_sqrt = 1.0 / np.sqrt(s ** 2 + eps)
        sqrt_v = np.sqrt(s ** 2 + eps)
        # Whitening matrix W_whiten = V @ diag(inv_sqrt) @ V^T
        # Unwhitening matrix W_unwhiten = V @ diag(sqrt_v) @ V^T
        W_wh = (Vt.T * inv_sqrt[None, :]) @ Vt
        W_un = (Vt.T * sqrt_v[None, :]) @ Vt
        return W_wh, W_un

    Wa_wh, _ = zca(A)
    Wb_wh, Wb_un = zca(B)

    A_w = A @ Wa_wh.T
    B_w = B @ Wb_wh.T
    U, _, Vt = np.linalg.svd(B_w.T @ A_w, full_matrices=False)
    R_w = U @ Vt

    W = Wb_un @ R_w @ Wa_wh
    if rescale:
        pred_norm = float(np.linalg.norm(A @ W.T, ord="fro"))
        b_norm = float(np.linalg.norm(B, ord="fro"))
        if pred_norm > 0.0:
            W = W * (b_norm / pred_norm)

    b = mu_b - W @ mu_a
    return AffineMap(
        weight=W,
        bias=b,
        metadata={"map": "whitened_rotation", "eps": eps, "rescale": rescale},
    )


def compute_read_aware_scales(
    X: ArrayLike,
    norm_gain: ArrayLike | None = None,
    *,
    clip_range: tuple[float, float] = (1.0 / 16.0, 16.0),
) -> FloatArray:
    """Compute read-aware per-coordinate unit scales ``t_i = sqrt(g_i / sigma_i)``.

    Uses next-block input-normalization gains ``g_i`` (defaulting to ``1.0`` when
    unavailable, e.g., models without pre-norm) and per-coordinate activation
    standard deviations ``sigma_i``, clipped relative to the median scale to
    prevent numerical blow-up on dead coordinates.
    """
    arr = _as_2d_float64(X, "X")
    d = arr.shape[1]
    stds = arr.std(axis=0)
    med_std = float(np.median(stds))
    floor = max(1e-6 * med_std, 1e-12)
    sigma = np.maximum(stds, floor)

    if norm_gain is None:
        gain = np.ones(d, dtype=np.float64)
    else:
        gain = np.abs(np.asarray(norm_gain, dtype=np.float64))
        if gain.shape != (d,):
            raise ValueError(f"norm_gain must have shape ({d},), got {gain.shape}")
        med_g = float(np.median(gain))
        gain = np.maximum(gain, max(1e-6 * med_g, 1e-12))

    raw = np.sqrt(gain / sigma)
    med_t = float(np.median(raw))
    if med_t > 0.0:
        lo, hi = float(clip_range[0]), float(clip_range[1])
        raw = np.clip(raw, lo * med_t, hi * med_t)
    return raw.astype(np.float64)


def fit_read_aware_procrustes(
    Z_a: ArrayLike,
    Z_b: ArrayLike,
    *,
    gain_a: ArrayLike | None = None,
    gain_b: ArrayLike | None = None,
    clip_range: tuple[float, float] = (1.0 / 16.0, 16.0),
    scale_mode: ScaleMode = "frobenius",
    metadata: dict[str, Any] | None = None,
) -> AffineMap:
    """Fit orthogonal Procrustes in read-aware scaled coordinates and fold back to an AffineMap."""
    A_raw = _as_2d_float64(Z_a, "Z_a")
    B_raw = _as_2d_float64(Z_b, "Z_b")
    if A_raw.shape[0] != B_raw.shape[0]:
        raise ValueError(f"Sample count mismatch: {A_raw.shape[0]} vs {B_raw.shape[0]}")

    mu_a = A_raw.mean(axis=0)
    mu_b = B_raw.mean(axis=0)
    t_a = compute_read_aware_scales(A_raw, norm_gain=gain_a, clip_range=clip_range)
    t_b = compute_read_aware_scales(B_raw, norm_gain=gain_b, clip_range=clip_range)

    A_scaled = (A_raw - mu_a) * t_a[None, :]
    B_scaled = (B_raw - mu_b) * t_b[None, :]
    core = ProcrustesMap.fit(A_scaled, B_scaled, scale_mode=scale_mode)

    # y_hat = mu_b + diag(1 / t_b) @ (s * R) @ diag(t_a) @ (x - mu_a)
    W = (core.scale / t_b[:, None]) * core.rotation * t_a[None, :]
    b = mu_b - W @ mu_a
    meta = {
        **(metadata or {}),
        "map": "read_aware_procrustes",
        "scale_mode": scale_mode,
        "scale": float(core.scale),
        "clip_range": [float(clip_range[0]), float(clip_range[1])],
    }
    return AffineMap(weight=W, bias=b, metadata=meta)


def fit_soft_whitened_procrustes(
    Z_a: ArrayLike,
    Z_b: ArrayLike,
    *,
    alpha: float = 0.5,
    gamma: float = 0.02,
    rescale: bool = True,
    metadata: dict[str, Any] | None = None,
) -> AffineMap:
    """Fit spectrally damped whitened Procrustes map ``M = s * C_b^{+a/2} R C_a^{-a/2}``.

    Generalizes both pure orthogonal Procrustes (``alpha=0.0``) and full ZCA
    whitened rotation (``alpha=1.0``), using scale-relative eigenvalue damping
    ``gamma_0 = gamma * mean(eigvals)`` to rescue anisotropic / no-BOS spaces.
    """
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if float(gamma) <= 0.0:
        raise ValueError(f"gamma must be positive, got {gamma}")

    A_raw = _as_2d_float64(Z_a, "Z_a")
    B_raw = _as_2d_float64(Z_b, "Z_b")
    if A_raw.shape[0] != B_raw.shape[0]:
        raise ValueError(f"Sample count mismatch: {A_raw.shape[0]} vs {B_raw.shape[0]}")

    if float(alpha) == 0.0:
        mp = ProcrustesMap.fit(
            A_raw,
            B_raw,
            scale_mode="frobenius" if rescale else "unit",
            metadata={**(metadata or {}), "map": "soft_whitened_procrustes", "alpha": 0.0, "gamma": float(gamma)},
        )
        return mp.to_affine()

    n = A_raw.shape[0]
    mu_a = A_raw.mean(axis=0)
    mu_b = B_raw.mean(axis=0)
    A = A_raw - mu_a
    B = B_raw - mu_b

    def _damped_pow(X: FloatArray, power: float) -> FloatArray:
        d = X.shape[1]
        _, s, Vt = np.linalg.svd(X / np.sqrt(n), full_matrices=False)
        eig = s ** 2
        mean_eig = float(np.mean(eig)) if eig.size > 0 else 0.0
        g0 = max(float(gamma) * mean_eig, 1e-12)
        diag_vals = (eig + g0) ** power
        floor_val = g0 ** power
        return (Vt.T * (diag_vals - floor_val)[None, :]) @ Vt + floor_val * np.eye(d, dtype=np.float64)

    half_a = 0.5 * float(alpha)
    Wa_wh = _damped_pow(A, -half_a)
    Wb_wh = _damped_pow(B, -half_a)
    Wb_un = _damped_pow(B, +half_a)

    A_w = A @ Wa_wh.T
    B_w = B @ Wb_wh.T
    U, _, Vt = np.linalg.svd(B_w.T @ A_w, full_matrices=False)
    R_w = U @ Vt

    W = Wb_un @ R_w @ Wa_wh
    scale = 1.0
    if rescale:
        pred_norm = float(np.linalg.norm(A @ W.T, ord="fro"))
        b_norm = float(np.linalg.norm(B, ord="fro"))
        if pred_norm > 0.0:
            scale = b_norm / pred_norm
            W = W * scale

    b = mu_b - W @ mu_a
    meta = {
        **(metadata or {}),
        "map": "soft_whitened_procrustes",
        "alpha": float(alpha),
        "gamma": float(gamma),
        "rescale": bool(rescale),
        "scale": float(scale),
    }
    return AffineMap(weight=W, bias=b, metadata=meta)


@dataclass(frozen=True)
class DeviationNormRidgeMap:
    """Closed-form Ridge map with per-sample deviation-norm matching to training ``rho_bar``.

    Counteracts ridge shrinkage on cross-modal / noisy spaces by projecting each
    predicted deviation ``(z_a - mu_a) @ W^T`` onto the sphere of radius
    ``target_dev_norm = mean(||Z_b - mu_b||_2)`` centered at ``mu_b``.
    """

    mu_a: FloatArray
    mu_b: FloatArray
    weight: FloatArray  # shape (d_out, d_in)
    target_dev_norm: float
    alpha: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def d_in(self) -> int:
        return int(self.weight.shape[1])

    @property
    def d_out(self) -> int:
        return int(self.weight.shape[0])

    def transform(self, z_a: ArrayLike) -> FloatArray:
        arr = np.asarray(z_a, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.d_in:
            raise ValueError(f"Expected last dim {self.d_in}, got {arr.shape}")
        delta = (arr - self.mu_a) @ self.weight.T
        norms = np.linalg.norm(delta, axis=1, keepdims=True)
        safe = np.where(norms > 1e-12, self.target_dev_norm / np.maximum(norms, 1e-12), 0.0)
        out = self.mu_b + delta * safe
        return out[0] if single else out

    def save(self, path: str | Path) -> Path:
        p = _npz_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            map_type="deviation_norm_ridge",
            mu_a=self.mu_a,
            mu_b=self.mu_b,
            weight=self.weight,
            target_dev_norm=np.array(self.target_dev_norm, dtype=np.float64),
            alpha=np.array(self.alpha, dtype=np.float64),
            metadata=np.array(json.dumps(self.metadata)),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> DeviationNormRidgeMap:
        with np.load(path, allow_pickle=False) as d:
            return cls(
                mu_a=np.asarray(d["mu_a"], dtype=np.float64),
                mu_b=np.asarray(d["mu_b"], dtype=np.float64),
                weight=np.asarray(d["weight"], dtype=np.float64),
                target_dev_norm=float(d["target_dev_norm"]),
                alpha=float(d["alpha"]),
                metadata=json.loads(str(d["metadata"])),
            )


def fit_deviation_norm_ridge(
    Z_a: ArrayLike,
    Z_b: ArrayLike,
    *,
    alpha: float = 1.0,
    metadata: dict[str, Any] | None = None,
) -> DeviationNormRidgeMap:
    """Fit a closed-form Ridge map coupled with per-sample deviation-norm matching."""
    A_raw = _as_2d_float64(Z_a, "Z_a")
    B_raw = _as_2d_float64(Z_b, "Z_b")
    if A_raw.shape[0] != B_raw.shape[0]:
        raise ValueError(f"Sample count mismatch: {A_raw.shape[0]} vs {B_raw.shape[0]}")

    mu_a = A_raw.mean(axis=0)
    mu_b = B_raw.mean(axis=0)
    A = A_raw - mu_a
    B = B_raw - mu_b

    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    filt = s / (s ** 2 + float(alpha))
    W = (B.T @ U) * filt[None, :] @ Vt
    rho_bar = float(np.mean(np.linalg.norm(B, axis=1)))

    return DeviationNormRidgeMap(
        mu_a=mu_a,
        mu_b=mu_b,
        weight=W,
        target_dev_norm=rho_bar,
        alpha=float(alpha),
        metadata={**(metadata or {}), "map": "deviation_norm_ridge", "alpha": float(alpha), "rho_bar": rho_bar},
    )


def fit_bures_wasserstein_map(
    Z_a: ArrayLike,
    Z_b: ArrayLike,
    *,
    tau: float = 1e-3,
    metadata: dict[str, Any] | None = None,
) -> AffineMap:
    """Fit covariance-preserving Bures–Wasserstein / CCA-Procrustes linear map.

    Computes ``W_BW = Sigma_y^{1/2} R Sigma_{x,tau}^{-1/2}`` where ``R`` aligns
    the whitened source and target clouds orthogonally, avoiding ridge
    covariance shrinkage on cross-modal and anisotropic targets.
    """
    if float(tau) <= 0.0:
        raise ValueError(f"tau must be positive, got {tau}")
    A_raw = _as_2d_float64(Z_a, "Z_a")
    B_raw = _as_2d_float64(Z_b, "Z_b")
    if A_raw.shape[0] != B_raw.shape[0]:
        raise ValueError(f"Sample count mismatch: {A_raw.shape[0]} vs {B_raw.shape[0]}")

    n = float(A_raw.shape[0])
    mu_a = A_raw.mean(axis=0)
    mu_b = B_raw.mean(axis=0)
    A = A_raw - mu_a
    B = B_raw - mu_b

    cov_x = (A.T @ A) / n + float(tau) * np.eye(A.shape[1], dtype=np.float64)
    cov_y = (B.T @ B) / n + float(tau) * np.eye(B.shape[1], dtype=np.float64)

    eig_x, Q_x = np.linalg.eigh(cov_x)
    eig_y, Q_y = np.linalg.eigh(cov_y)
    eig_x = np.maximum(eig_x, 1e-12)
    eig_y = np.maximum(eig_y, 1e-12)

    inv_sqrt_x = (Q_x * (1.0 / np.sqrt(eig_x))[None, :]) @ Q_x.T
    inv_sqrt_y = (Q_y * (1.0 / np.sqrt(eig_y))[None, :]) @ Q_y.T
    sqrt_y = (Q_y * np.sqrt(eig_y)[None, :]) @ Q_y.T

    # Align whitened source and target via orthogonal Procrustes
    A_w = A @ inv_sqrt_x.T
    B_w = B @ inv_sqrt_y.T
    U, _, Vt = np.linalg.svd(B_w.T @ A_w, full_matrices=False)
    R = U @ Vt

    W = sqrt_y @ R @ inv_sqrt_x
    b = mu_b - W @ mu_a
    return AffineMap(
        weight=W,
        bias=b,
        metadata={**(metadata or {}), "map": "bures_wasserstein", "tau": float(tau)},
    )


def dampen_orthogonal_residual(
    mapped: ArrayLike,
    reference_mean: ArrayLike,
    reference_basis: ArrayLike,
    *,
    shrink: float = 0.5,
) -> FloatArray:
    """Shrink the residual component orthogonal to ``reference_basis`` by ``shrink``.

    Decomposes ``delta = mapped - reference_mean`` into ``delta_par`` (inside the
    orthonormal column span of ``reference_basis``) and ``delta_perp = delta - delta_par``,
    returning ``reference_mean + delta_par + shrink * delta_perp``.
    """
    arr = np.asarray(mapped, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    mu = np.asarray(reference_mean, dtype=np.float64)
    basis = np.asarray(reference_basis, dtype=np.float64)
    if basis.ndim != 2 or basis.shape[0] != arr.shape[1]:
        raise ValueError(f"reference_basis must have shape ({arr.shape[1]}, r), got {basis.shape}")
    if not (0.0 <= float(shrink) <= 1.0):
        raise ValueError(f"shrink must be in [0, 1], got {shrink}")

    delta = arr - mu[None, :]
    par = (delta @ basis) @ basis.T
    perp = delta - par
    out = mu[None, :] + par + float(shrink) * perp
    return out[0] if single else out


@dataclass(frozen=True)
class OrthogonalDampedMap:
    """Wrapper applying orthogonal residual dampening after any base linear map."""

    base_map: ProcrustesMap | AffineMap
    reference_mean: FloatArray
    reference_basis: FloatArray  # shape (d_out, rank), orthonormal columns
    shrink: float = 0.5
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def d_in(self) -> int:
        return self.base_map.d_in

    @property
    def d_out(self) -> int:
        return self.base_map.d_out

    @classmethod
    def from_targets(
        cls,
        base_map: ProcrustesMap | AffineMap,
        Z_target: ArrayLike,
        *,
        rank: int = 256,
        shrink: float = 0.5,
        metadata: dict[str, Any] | None = None,
    ) -> OrthogonalDampedMap:
        """Estimate target subspace basis from ``Z_target`` top-``rank`` PCs and wrap ``base_map``."""
        T = _as_2d_float64(Z_target, "Z_target")
        if T.shape[1] != base_map.d_out:
            raise ValueError(f"Z_target dim {T.shape[1]} != base_map.d_out {base_map.d_out}")
        mu = T.mean(axis=0)
        Tc = T - mu
        r = max(1, min(int(rank), T.shape[0], T.shape[1]))
        _, _, Vt = np.linalg.svd(Tc, full_matrices=False)
        basis = Vt[:r].T
        return cls(
            base_map=base_map,
            reference_mean=mu,
            reference_basis=basis,
            shrink=float(shrink),
            metadata={**(metadata or {}), "rank": r, "shrink": float(shrink)},
        )

    def transform(self, z_a: ArrayLike) -> FloatArray:
        mapped = self.base_map.transform(z_a)
        return dampen_orthogonal_residual(
            mapped, self.reference_mean, self.reference_basis, shrink=self.shrink
        )

    def to_affine(self) -> AffineMap:
        aff = self.base_map.to_affine()
        d = self.d_out
        P = self.reference_basis @ self.reference_basis.T
        D = P + float(self.shrink) * (np.eye(d, dtype=np.float64) - P)
        W = D @ aff.weight
        b = self.reference_mean + D @ (aff.bias - self.reference_mean)
        return AffineMap(weight=W, bias=b, metadata={**aff.metadata, **self.metadata, "orthogonal_damped": True})

    def save(self, path: str | Path) -> Path:
        p = _npz_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        aff = self.base_map.to_affine()
        np.savez(
            p,
            map_type="orthogonal_damped",
            base_weight=aff.weight,
            base_bias=aff.bias,
            reference_mean=self.reference_mean,
            reference_basis=self.reference_basis,
            shrink=np.array(self.shrink, dtype=np.float64),
            metadata=np.array(json.dumps(self.metadata)),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> OrthogonalDampedMap:
        with np.load(path, allow_pickle=False) as d:
            base = AffineMap(
                weight=np.asarray(d["base_weight"], dtype=np.float64),
                bias=np.asarray(d["base_bias"], dtype=np.float64),
            )
            return cls(
                base_map=base,
                reference_mean=np.asarray(d["reference_mean"], dtype=np.float64),
                reference_basis=np.asarray(d["reference_basis"], dtype=np.float64),
                shrink=float(d["shrink"]),
                metadata=json.loads(str(d["metadata"])),
            )


@dataclass
class GeneralizedProcrustesHub:
    """Shared canonical coordinate space aligning N models simultaneously (Fig. 6).

    Fits one forward map ``to_hub[m]: R^{d_m} -> R^{r}`` and one inverse map
    ``from_hub[m]: R^{r} -> R^{d_m}`` per model via Generalized Procrustes
    Analysis (GPA), enabling O(N) storage and hub-mediated transfer between
    any model pair ``(donor, recipient)``.
    """

    dim: int
    consensus: FloatArray  # shape (N, dim)
    to_hub: dict[str, ProcrustesMap]
    from_hub: dict[str, ProcrustesMap]
    history: list[float] = field(default_factory=list)

    @classmethod
    def fit(
        cls,
        model_keys: dict[str, ArrayLike],
        *,
        dim: int = 256,
        max_iter: int = 30,
        tol: float = 1e-6,
        anchor: str | None = None,
    ) -> GeneralizedProcrustesHub:
        if len(model_keys) < 2:
            raise ValueError("GeneralizedProcrustesHub requires at least 2 models.")

        names = list(model_keys.keys())
        matrices = {m: _as_2d_float64(model_keys[m], m) for m in names}
        n_samples = matrices[names[0]].shape[0]
        for m, mat in matrices.items():
            if mat.shape[0] != n_samples:
                raise ValueError(
                    f"All models must share sample count {n_samples}; {m} has {mat.shape[0]}"
                )

        max_dim = min([n_samples] + [mat.shape[1] for mat in matrices.values()])
        hub_dim = min(dim, max_dim)

        # Initialize consensus from top-hub_dim PCs of anchor model (normalized)
        anchor_name = anchor if anchor is not None else names[0]
        if anchor_name not in matrices:
            raise ValueError(f"Unknown anchor model: {anchor_name!r}")
        anc = matrices[anchor_name] - matrices[anchor_name].mean(axis=0)
        _, _, Vt = np.linalg.svd(anc, full_matrices=False)
        C = anc @ Vt[:hub_dim].T
        C = C - C.mean(axis=0)
        C_norm = float(np.linalg.norm(C, ord="fro"))
        if C_norm > 0.0:
            C = C * (np.sqrt(n_samples) / C_norm)

        history: list[float] = []
        to_hub: dict[str, ProcrustesMap] = {}
        for _ in range(max_iter):
            aligned = []
            for m in names:
                mp = ProcrustesMap.fit(
                    matrices[m], C, scale_mode="frobenius", metadata={"donor": m, "recipient": "hub"}
                )
                to_hub[m] = mp
                aligned.append(mp.transform(matrices[m]))

            C_new = np.mean(aligned, axis=0)
            C_new = C_new - C_new.mean(axis=0)
            new_norm = float(np.linalg.norm(C_new, ord="fro"))
            if new_norm > 0.0:
                C_new = C_new * (np.sqrt(n_samples) / new_norm)

            delta = float(np.linalg.norm(C_new - C, ord="fro") / (np.linalg.norm(C, ord="fro") + 1e-12))
            history.append(delta)
            C = C_new
            if delta < tol:
                break

        # Finalize exact maps both into and out of the converged hub
        to_hub = {
            m: ProcrustesMap.fit(
                matrices[m], C, scale_mode="frobenius", metadata={"donor": m, "recipient": "hub"}
            )
            for m in names
        }
        from_hub = {
            m: ProcrustesMap.fit(
                C, matrices[m], scale_mode="frobenius", metadata={"donor": "hub", "recipient": m}
            )
            for m in names
        }
        return cls(dim=hub_dim, consensus=C, to_hub=to_hub, from_hub=from_hub, history=history)

    def transfer_map(self, donor: str, recipient: str) -> AffineMap:
        """Return composed ``donor -> hub -> recipient`` map without running extra fits."""
        if donor not in self.to_hub:
            raise KeyError(f"Unknown donor {donor!r}; available: {list(self.to_hub)}")
        if recipient not in self.from_hub:
            raise KeyError(f"Unknown recipient {recipient!r}; available: {list(self.from_hub)}")
        return compose_maps(self.to_hub[donor], self.from_hub[recipient])

    def project(self, model: str, z: ArrayLike) -> FloatArray:
        """Project one model's hidden state(s) ``(d_m,)`` or ``(N, d_m)`` into hub coordinates."""
        if model not in self.to_hub:
            raise KeyError(f"Unknown model {model!r}; available: {list(self.to_hub)}")
        return self.to_hub[model].transform(z)

    def consensus_spread(self, keys: dict[str, ArrayLike]) -> float | FloatArray:
        """Mean pairwise cosine distance between several models' hub projections of the same item(s).

        ``keys`` maps model name to that model's hidden state for the same entity,
        ``(d_m,)`` each (returns a float) or ``(N, d_m)`` each (returns ``(N,)``).
        Projections are centered on the hub consensus mean before comparing, so
        ``0`` means every model places the entity at the same hub direction and
        larger values mean the models disagree.
        """
        if len(keys) < 2:
            raise ValueError("consensus_spread needs keys from at least 2 models.")
        origin = self.consensus.mean(axis=0)
        units: list[FloatArray] = []
        single = False
        for model, z in keys.items():
            proj = self.project(model, z)
            single = proj.ndim == 1
            proj = np.atleast_2d(proj) - origin
            units.append(proj / np.maximum(np.linalg.norm(proj, axis=1, keepdims=True), 1e-12))
        n_rows = {u.shape[0] for u in units}
        if len(n_rows) != 1:
            raise ValueError(f"All models must supply the same number of rows, got {sorted(n_rows)}")
        total = np.zeros(units[0].shape[0], dtype=np.float64)
        pairs = 0
        for i in range(len(units)):
            for j in range(i + 1, len(units)):
                total += 1.0 - np.sum(units[i] * units[j], axis=1)
                pairs += 1
        spread = np.clip(total / pairs, 0.0, 2.0)
        return float(spread[0]) if single else spread

    def register_model(self, name: str, Z_shared: ArrayLike) -> tuple[ProcrustesMap, ProcrustesMap]:
        """Add a new model into the existing hub in O(1) fits using shared facts."""
        mat = _as_2d_float64(Z_shared, name)
        if mat.shape[0] != self.consensus.shape[0]:
            raise ValueError(
                f"Expected {self.consensus.shape[0]} aligned facts, got {mat.shape[0]}"
            )
        fwd = ProcrustesMap.fit(mat, self.consensus, metadata={"donor": name, "recipient": "hub"})
        rev = ProcrustesMap.fit(self.consensus, mat, metadata={"donor": "hub", "recipient": name})
        self.to_hub[name] = fwd
        self.from_hub[name] = rev
        return fwd, rev

    def save(self, path: str | Path) -> Path:
        """Persist the hub consensus and all model ``to_hub`` / ``from_hub`` maps to one ``.npz``."""
        p = _npz_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        names = sorted(self.to_hub.keys())
        arrays: dict[str, Any] = {
            "dim": np.array(self.dim, dtype=np.int64),
            "consensus": self.consensus.astype(np.float32),
            "model_names": np.array(json.dumps(names)),
            "history": np.asarray(self.history, dtype=np.float64),
        }
        for idx, name in enumerate(names):
            fwd = self.to_hub[name]
            rev = self.from_hub[name]
            arrays[f"to_{idx}_mu_a"] = fwd.mu_a
            arrays[f"to_{idx}_mu_b"] = fwd.mu_b
            arrays[f"to_{idx}_R"] = fwd.rotation
            arrays[f"to_{idx}_s"] = np.array(fwd.scale, dtype=np.float64)
            arrays[f"from_{idx}_mu_a"] = rev.mu_a
            arrays[f"from_{idx}_mu_b"] = rev.mu_b
            arrays[f"from_{idx}_R"] = rev.rotation
            arrays[f"from_{idx}_s"] = np.array(rev.scale, dtype=np.float64)
        np.savez_compressed(p, **arrays)
        return p

    @classmethod
    def load(cls, path: str | Path) -> GeneralizedProcrustesHub:
        """Load a previously saved ``GeneralizedProcrustesHub`` from ``.npz``."""
        with np.load(path, allow_pickle=False) as d:
            dim = int(d["dim"])
            consensus = np.asarray(d["consensus"], dtype=np.float64)
            names: list[str] = json.loads(str(d["model_names"]))
            history = [float(x) for x in np.asarray(d["history"], dtype=np.float64).tolist()]
            to_hub: dict[str, ProcrustesMap] = {}
            from_hub: dict[str, ProcrustesMap] = {}
            for idx, name in enumerate(names):
                to_hub[name] = ProcrustesMap(
                    mu_a=np.asarray(d[f"to_{idx}_mu_a"], dtype=np.float64),
                    mu_b=np.asarray(d[f"to_{idx}_mu_b"], dtype=np.float64),
                    rotation=np.asarray(d[f"to_{idx}_R"], dtype=np.float64),
                    scale=float(d[f"to_{idx}_s"]),
                    metadata={"donor": name, "recipient": "hub"},
                )
                from_hub[name] = ProcrustesMap(
                    mu_a=np.asarray(d[f"from_{idx}_mu_a"], dtype=np.float64),
                    mu_b=np.asarray(d[f"from_{idx}_mu_b"], dtype=np.float64),
                    rotation=np.asarray(d[f"from_{idx}_R"], dtype=np.float64),
                    scale=float(d[f"from_{idx}_s"]),
                    metadata={"donor": "hub", "recipient": name},
                )
        return cls(dim=dim, consensus=consensus, to_hub=to_hub, from_hub=from_hub, history=history)


@dataclass
class LocalProcrustesMap:
    """Closed-form piecewise / mixture-of-local-rotations Procrustes map (zero training).

    Partitions donor keys into ``K`` local neighborhoods (via deterministic k-means
    in a compact PCA subspace) and fits a separate closed-form ``ProcrustesMap``
    for each cluster (with an optional soft mixture temperature or hard routing).
    """

    pca_mean: FloatArray  # (d_a,)
    pca_basis: FloatArray  # (d_a, r_cluster)
    centroids: FloatArray  # (K, r_cluster)
    local_maps: list[ProcrustesMap]
    global_map: ProcrustesMap
    temperature: float | None = None
    blend_global: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def d_in(self) -> int:
        return self.global_map.d_in

    @property
    def d_out(self) -> int:
        return self.global_map.d_out

    @property
    def n_clusters(self) -> int:
        return len(self.local_maps)

    @classmethod
    def fit(
        cls,
        Z_a: ArrayLike,
        Z_b: ArrayLike,
        *,
        n_clusters: int = 8,
        cluster_pca_dim: int = 32,
        min_cluster_size: int = 32,
        temperature: float | None = None,
        blend_global: float = 0.0,
        scale_mode: ScaleMode = "frobenius",
        seed: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> LocalProcrustesMap:
        """Fit a mixture of ``n_clusters`` local closed-form Procrustes maps."""
        from scipy.cluster.vq import kmeans2

        A = _as_2d_float64(Z_a, "Z_a")
        B = _as_2d_float64(Z_b, "Z_b")
        if A.shape[0] != B.shape[0]:
            raise ValueError(f"Sample count mismatch: {A.shape[0]} vs {B.shape[0]}")
        n = A.shape[0]
        global_map = ProcrustesMap.fit(A, B, scale_mode=scale_mode)

        pca_mean = A.mean(axis=0)
        Ac = A - pca_mean
        r = min(cluster_pca_dim, n, A.shape[1])
        _, _, Vt = np.linalg.svd(Ac, full_matrices=False)
        pca_basis = Vt[:r].T  # (d_a, r)
        proj = Ac @ pca_basis  # (n, r)

        # Normalize projected vectors for angular clustering stability
        norms = np.linalg.norm(proj, axis=1, keepdims=True)
        proj_unit = proj / np.maximum(norms, 1e-12)

        k_eff = max(1, min(n_clusters, n // max(min_cluster_size, 2)))
        if k_eff <= 1:
            centroid = proj_unit.mean(axis=0, keepdims=True)
            return cls(
                pca_mean=pca_mean,
                pca_basis=pca_basis,
                centroids=centroid,
                local_maps=[global_map],
                global_map=global_map,
                temperature=temperature,
                blend_global=blend_global,
                metadata={**(metadata or {}), "n_clusters": 1},
            )

        rng = np.random.default_rng(seed)
        centroids, labels = kmeans2(proj_unit, k_eff, minit="++", iter=30, seed=rng)
        # Re-normalize centroids onto unit sphere
        c_norms = np.linalg.norm(centroids, axis=1, keepdims=True)
        centroids = centroids / np.maximum(c_norms, 1e-12)

        kept_centroids: list[FloatArray] = []
        local_maps: list[ProcrustesMap] = []
        for cid in range(k_eff):
            idx = np.where(labels == cid)[0]
            if len(idx) < min_cluster_size:
                continue
            kept_centroids.append(centroids[cid])
            local_maps.append(
                ProcrustesMap.fit(
                    A[idx],
                    B[idx],
                    scale_mode=scale_mode,
                    metadata={"cluster": len(local_maps), "size": int(len(idx))},
                )
            )

        if not local_maps:
            kept_centroids = [proj_unit.mean(axis=0)]
            local_maps = [global_map]

        return cls(
            pca_mean=pca_mean,
            pca_basis=pca_basis,
            centroids=np.stack(kept_centroids, axis=0),
            local_maps=local_maps,
            global_map=global_map,
            temperature=temperature,
            blend_global=blend_global,
            metadata={
                **(metadata or {}),
                "n_clusters": len(local_maps),
                "cluster_pca_dim": r,
            },
        )

    def _route(self, arr: FloatArray) -> FloatArray:
        """Compute cosine similarities ``(N, K)`` between donor rows and cluster centroids."""
        proj = (arr - self.pca_mean) @ self.pca_basis
        proj_unit = proj / np.maximum(np.linalg.norm(proj, axis=1, keepdims=True), 1e-12)
        return proj_unit @ self.centroids.T  # (N, K)

    def transform(self, Z_a: ArrayLike) -> FloatArray:
        arr = np.asarray(Z_a, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]

        sims = self._route(arr)  # (N, K)
        if self.temperature is None or self.temperature <= 0.0:
            assign = sims.argmax(axis=1)
            out = np.empty((arr.shape[0], self.global_map.d_out), dtype=np.float64)
            for cid in range(self.n_clusters):
                mask = assign == cid
                if np.any(mask):
                    out[mask] = self.local_maps[cid].transform(arr[mask])
        else:
            logits = (sims - sims.max(axis=1, keepdims=True)) / self.temperature
            w = np.exp(logits)
            w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
            out = np.zeros((arr.shape[0], self.global_map.d_out), dtype=np.float64)
            for cid, mp in enumerate(self.local_maps):
                out += w[:, cid : cid + 1] * mp.transform(arr)

        if self.blend_global > 0.0:
            out = (1.0 - self.blend_global) * out + self.blend_global * self.global_map.transform(arr)
        return out[0] if single else out

    def save(self, path: str | Path) -> Path:
        p = _npz_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {
            "pca_mean": self.pca_mean,
            "pca_basis": self.pca_basis,
            "centroids": self.centroids,
            "n_clusters": np.array(self.n_clusters, dtype=np.int64),
            "temperature": np.array(-1.0 if self.temperature is None else self.temperature, dtype=np.float64),
            "blend_global": np.array(self.blend_global, dtype=np.float64),
            "metadata": np.array(json.dumps(self.metadata)),
            "g_mu_a": self.global_map.mu_a,
            "g_mu_b": self.global_map.mu_b,
            "g_R": self.global_map.rotation,
            "g_s": np.array(self.global_map.scale, dtype=np.float64),
        }
        for i, mp in enumerate(self.local_maps):
            arrays[f"c_{i}_mu_a"] = mp.mu_a
            arrays[f"c_{i}_mu_b"] = mp.mu_b
            arrays[f"c_{i}_R"] = mp.rotation
            arrays[f"c_{i}_s"] = np.array(mp.scale, dtype=np.float64)
        np.savez_compressed(p, **arrays)
        return p

    @classmethod
    def load(cls, path: str | Path) -> LocalProcrustesMap:
        with np.load(path, allow_pickle=False) as d:
            k = int(d["n_clusters"])
            temp_val = float(d["temperature"])
            temp = None if temp_val < 0.0 else temp_val
            global_map = ProcrustesMap(
                mu_a=np.asarray(d["g_mu_a"], dtype=np.float64),
                mu_b=np.asarray(d["g_mu_b"], dtype=np.float64),
                rotation=np.asarray(d["g_R"], dtype=np.float64),
                scale=float(d["g_s"]),
            )
            local_maps = [
                ProcrustesMap(
                    mu_a=np.asarray(d[f"c_{i}_mu_a"], dtype=np.float64),
                    mu_b=np.asarray(d[f"c_{i}_mu_b"], dtype=np.float64),
                    rotation=np.asarray(d[f"c_{i}_R"], dtype=np.float64),
                    scale=float(d[f"c_{i}_s"]),
                )
                for i in range(k)
            ]
            return cls(
                pca_mean=np.asarray(d["pca_mean"], dtype=np.float64),
                pca_basis=np.asarray(d["pca_basis"], dtype=np.float64),
                centroids=np.asarray(d["centroids"], dtype=np.float64),
                local_maps=local_maps,
                global_map=global_map,
                temperature=temp,
                blend_global=float(d["blend_global"]),
                metadata=json.loads(str(d["metadata"])),
            )


class SufficientStats:
    """Streaming ``float64`` second-order sufficient statistics for large-N map fitting.

    Accumulates ``(count, sum_x, sum_y, X^T X, X^T Y, Y^T Y)`` in constant
    ``O(d_a^2 + d_a * d_b + d_b^2)`` memory regardless of sample count ``N``.
    Supports fitting exact closed-form ``ProcrustesMap`` or ``AffineMap`` (ridge,
    with optional exact Frobenius rescaling) in either direction without retaining
    the raw activation matrices in RAM.
    """

    def __init__(self, d_a: int, d_b: int, *, metadata: dict[str, Any] | None = None) -> None:
        if d_a < 1 or d_b < 1:
            raise ValueError(f"Dimensions must be positive, got d_a={d_a}, d_b={d_b}")
        self.d_a = int(d_a)
        self.d_b = int(d_b)
        self.count: int = 0
        self.sum_x: FloatArray = np.zeros(self.d_a, dtype=np.float64)
        self.sum_y: FloatArray = np.zeros(self.d_b, dtype=np.float64)
        self.xtx: FloatArray = np.zeros((self.d_a, self.d_a), dtype=np.float64)
        self.xty: FloatArray = np.zeros((self.d_a, self.d_b), dtype=np.float64)
        self.yty: FloatArray = np.zeros((self.d_b, self.d_b), dtype=np.float64)
        self.metadata: dict[str, Any] = dict(metadata or {})

    def update(self, z_a: ArrayLike, z_b: ArrayLike) -> SufficientStats:
        """Accumulate a paired batch ``(N, d_a)`` and ``(N, d_b)`` in float64 (supports any ``N >= 0``)."""
        X = np.asarray(z_a, dtype=np.float64)
        Y = np.asarray(z_b, dtype=np.float64)
        if X.ndim != 2 or Y.ndim != 2:
            raise ValueError(f"z_a and z_b must be 2D (N, d), got {X.shape} and {Y.shape}")
        if X.shape[0] != Y.shape[0]:
            raise ValueError(f"Batch size mismatch: z_a has {X.shape[0]}, z_b has {Y.shape[0]}")
        if X.shape[1] != self.d_a or Y.shape[1] != self.d_b:
            raise ValueError(
                f"Expected dims ({self.d_a}, {self.d_b}), got ({X.shape[1]}, {Y.shape[1]})"
            )
        if X.shape[0] == 0:
            return self
        self.count += int(X.shape[0])
        self.sum_x += X.sum(axis=0)
        self.sum_y += Y.sum(axis=0)
        self.xtx += X.T @ X
        self.xty += X.T @ Y
        self.yty += Y.T @ Y
        return self

    def merge(self, other: SufficientStats) -> SufficientStats:
        """Merge another compatible accumulator into this one in-place."""
        if other.d_a != self.d_a or other.d_b != self.d_b:
            raise ValueError(
                f"Cannot merge SufficientStats({other.d_a}, {other.d_b}) into ({self.d_a}, {self.d_b})"
            )
        self.count += other.count
        self.sum_x += other.sum_x
        self.sum_y += other.sum_y
        self.xtx += other.xtx
        self.xty += other.xty
        self.yty += other.yty
        return self

    def swapped(self) -> SufficientStats:
        """Return a view/copy with donor and recipient swapped (fit ``B -> A`` from the same stats)."""
        rev = SufficientStats(self.d_b, self.d_a, metadata=dict(self.metadata))
        rev.count = self.count
        rev.sum_x = self.sum_y.copy()
        rev.sum_y = self.sum_x.copy()
        rev.xtx = self.yty.copy()
        rev.xty = self.xty.T.copy()
        rev.yty = self.xtx.copy()
        return rev

    def _centered_moments(self) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        if self.count < 1:
            raise ValueError("SufficientStats is empty; call update() before fitting.")
        n = float(self.count)
        mu_a = self.sum_x / n
        mu_b = self.sum_y / n
        c_xx = self.xtx - n * np.outer(mu_a, mu_a)
        c_xy = self.xty - n * np.outer(mu_a, mu_b)
        c_yy = self.yty - n * np.outer(mu_b, mu_b)
        return mu_a, mu_b, c_xx, c_xy, c_yy

    def fit_procrustes(
        self,
        *,
        scale_mode: ScaleMode = "frobenius",
        metadata: dict[str, Any] | None = None,
    ) -> ProcrustesMap:
        """Fit an exact closed-form ``ProcrustesMap`` from accumulated sufficient statistics."""
        mu_a, mu_b, c_xx, c_xy, c_yy = self._centered_moments()
        # Cross-covariance Z_B_tilde @ Z_A_tilde.T == c_xy.T (shape d_b x d_a)
        U, singular_values, Vt = np.linalg.svd(c_xy.T, full_matrices=False)
        R = U @ Vt

        norm_a_sq = max(0.0, float(np.trace(c_xx)))
        norm_b_sq = max(0.0, float(np.trace(c_yy)))
        norm_a = float(np.sqrt(norm_a_sq))
        norm_b = float(np.sqrt(norm_b_sq))

        if norm_a == 0.0:
            raise ValueError("Centered Z_a has zero Frobenius norm; cannot fit scale.")
        if scale_mode == "frobenius":
            scale = norm_b / norm_a
        elif scale_mode == "least_squares":
            scale = float(np.sum(singular_values)) / norm_a_sq
        elif scale_mode == "unit":
            scale = 1.0
        else:
            raise ValueError(f"Unknown scale_mode: {scale_mode!r}")

        meta = {**self.metadata, **(metadata or {}), "n_samples": self.count}
        return ProcrustesMap(
            mu_a=mu_a,
            mu_b=mu_b,
            rotation=R,
            scale=scale,
            scale_mode=scale_mode,
            metadata=meta,
        )

    def fit_ridge(
        self,
        *,
        alpha: float = 1.0,
        rescale: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> AffineMap:
        """Fit an exact closed-form Ridge ``AffineMap`` from accumulated sufficient statistics.

        At large ``N`` (e.g., 50k–100k+ aligned text tokens), ridge regression matches
        anisotropic / sparse-channel recipients (such as Gemma-4-E2B or diffusion text
        encoders) while running in ``O(d_a^3)`` on CPU regardless of ``N``.
        """
        mu_a, mu_b, c_xx, c_xy, c_yy = self._centered_moments()
        reg = c_xx + float(alpha) * np.eye(self.d_a, dtype=np.float64)
        W_t = np.linalg.solve(reg, c_xy)  # (d_a, d_b)
        W = W_t.T  # (d_b, d_a)

        if rescale:
            pred_norm_sq = max(0.0, float(np.sum((W @ c_xx) * W)))
            tgt_norm_sq = max(0.0, float(np.trace(c_yy)))
            if pred_norm_sq > 0.0:
                W = W * float(np.sqrt(tgt_norm_sq / pred_norm_sq))

        bias = mu_b - W @ mu_a
        meta = {
            **self.metadata,
            **(metadata or {}),
            "map": "ridge_rescaled" if rescale else "ridge",
            "alpha": float(alpha),
            "rescale": bool(rescale),
            "n_samples": self.count,
        }
        return AffineMap(weight=W, bias=bias, metadata=meta)

    def save(self, path: str | Path) -> Path:
        p = _npz_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            stats_kind="sufficient_stats",
            d_a=np.array(self.d_a, dtype=np.int64),
            d_b=np.array(self.d_b, dtype=np.int64),
            count=np.array(self.count, dtype=np.int64),
            sum_x=self.sum_x,
            sum_y=self.sum_y,
            xtx=self.xtx,
            xty=self.xty,
            yty=self.yty,
            metadata=np.array(json.dumps(self.metadata)),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> SufficientStats:
        with np.load(path, allow_pickle=False) as d:
            obj = cls(
                int(d["d_a"]),
                int(d["d_b"]),
                metadata=json.loads(str(d["metadata"])),
            )
            obj.count = int(d["count"])
            obj.sum_x = np.asarray(d["sum_x"], dtype=np.float64)
            obj.sum_y = np.asarray(d["sum_y"], dtype=np.float64)
            obj.xtx = np.asarray(d["xtx"], dtype=np.float64)
            obj.xty = np.asarray(d["xty"], dtype=np.float64)
            obj.yty = np.asarray(d["yty"], dtype=np.float64)
            return obj


def pool_mapped_states(
    mapped_list: list[ArrayLike] | tuple[ArrayLike, ...],
    *,
    weights: ArrayLike | None = None,
    rescale_to_mean_norm: bool = True,
) -> FloatArray:
    """Average mapped donor states across ``K`` donors with optional post-average norm rescaling.

    Averaging multiple imperfectly correlated donor keys shrinks vector norms;
    when ``rescale_to_mean_norm=True`` (default), each pooled vector is rescaled
    back to the weighted mean L2 norm of the input donors' vectors.
    """
    if not mapped_list:
        raise ValueError("mapped_list must be non-empty.")
    arrays = [np.asarray(m, dtype=np.float64) for m in mapped_list]
    single = arrays[0].ndim == 1
    if single:
        arrays = [a[None, :] for a in arrays]
    ref_shape = arrays[0].shape
    for idx, a in enumerate(arrays):
        if a.ndim != 2 or a.shape != ref_shape:
            raise ValueError(f"mapped_list[{idx}] shape {a.shape} != expected {ref_shape}")

    k = len(arrays)
    if weights is None:
        w = np.full(k, 1.0 / k, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (k,) or np.any(w < 0.0) or float(w.sum()) <= 0.0:
            raise ValueError(f"weights must be non-negative with shape ({k},) and positive sum.")
        w = w / float(w.sum())

    stacked = np.stack(arrays, axis=0)  # (K, N, d)
    pooled = np.tensordot(w, stacked, axes=([0], [0]))  # (N, d)

    if rescale_to_mean_norm:
        donor_norms = np.linalg.norm(stacked, axis=2)  # (K, N)
        target_norms = w @ donor_norms  # (N,)
        pooled_norms = np.linalg.norm(pooled, axis=1)  # (N,)
        factors = np.where(pooled_norms > 1e-12, target_norms / np.maximum(pooled_norms, 1e-12), 1.0)
        pooled = pooled * factors[:, None]

    return pooled[0] if single else pooled


def _mean_centered_cosine(pred: FloatArray, target: FloatArray) -> float:
    pc = pred - pred.mean(axis=0, keepdims=True)
    tc = target - target.mean(axis=0, keepdims=True)
    pn = np.linalg.norm(pc, axis=1, keepdims=True)
    tn = np.linalg.norm(tc, axis=1, keepdims=True)
    cos = np.sum((pc / np.maximum(pn, 1e-12)) * (tc / np.maximum(tn, 1e-12)), axis=1)
    return float(np.mean(cos))


def validate_hub_disjoint(
    model_keys: dict[str, ArrayLike],
    *,
    group_ids: list[Any] | tuple[Any, ...] | None = None,
    dim: int = 256,
    eval_frac: float = 0.20,
    seed: int = 0,
) -> dict[str, Any]:
    """Validate GPA hubs and 2-hop chains on strictly disjoint entity halves vs. identity/Gaussian nulls.

    Shared-fact hub fits allow even a zero-content fact-ID identity matrix hub to
    score artificially high. Splitting anchors into disjoint entity halves
    (``half_a`` for donor attachment, ``half_b`` for recipient attachment) exposes
    whether models genuinely align through the shared hub space.
    """
    names = list(model_keys.keys())
    if len(names) < 3:
        raise ValueError("validate_hub_disjoint requires at least 3 models.")
    mats = {m: _as_2d_float64(model_keys[m], m) for m in names}
    n = mats[names[0]].shape[0]
    for m, mat in mats.items():
        if mat.shape[0] != n:
            raise ValueError(f"All models must share sample count {n}; {m} has {mat.shape[0]}")

    rng = np.random.default_rng(seed)
    if group_ids is None:
        groups = [i for i in range(n)]
    else:
        if len(group_ids) != n:
            raise ValueError(f"group_ids length {len(group_ids)} != sample count {n}")
        groups = list(group_ids)

    unique_groups = list(dict.fromkeys(groups))
    perm_g = rng.permutation(len(unique_groups))
    n_g = len(unique_groups)
    n_eval_g = max(1, int(round(eval_frac * n_g)))
    rem_g = n_g - n_eval_g
    if rem_g < 4:
        raise ValueError(f"Too few unique groups ({n_g}) for disjoint hub validation.")
    n_half_a_g = rem_g // 2

    eval_g = {unique_groups[i] for i in perm_g[:n_eval_g]}
    half_a_g = {unique_groups[i] for i in perm_g[n_eval_g : n_eval_g + n_half_a_g]}
    half_b_g = {unique_groups[i] for i in perm_g[n_eval_g + n_half_a_g :]}

    eval_idx = np.asarray([i for i, g in enumerate(groups) if g in eval_g], dtype=np.int64)
    half_a_idx = np.asarray([i for i, g in enumerate(groups) if g in half_a_g], dtype=np.int64)
    half_b_idx = np.asarray([i for i, g in enumerate(groups) if g in half_b_g], dtype=np.int64)
    n_min = min(len(half_a_idx), len(half_b_idx))
    ha = half_a_idx[:n_min]
    hb = half_b_idx[:n_min]
    train_all = np.concatenate([ha, hb])

    # 1. Shared-fact identity null (both donor & recipient fit to I_{n_min} on identical facts ha)
    H_id = np.eye(n_min, dtype=np.float64)
    m0, m1 = names[0], names[1]
    id_fwd_shared = ProcrustesMap.fit(mats[m0][ha], H_id, scale_mode="frobenius")
    id_rev_shared = ProcrustesMap.fit(H_id, mats[m1][ha], scale_mode="frobenius")
    shared_id_cos = _mean_centered_cosine(
        compose_maps(id_fwd_shared, id_rev_shared).transform(mats[m0][eval_idx]),
        mats[m1][eval_idx],
    )

    # 2. Disjoint identity null (donor fits to I on ha, recipient fits from I on hb)
    id_rev_disjoint = ProcrustesMap.fit(H_id, mats[m1][hb], scale_mode="frobenius")
    disjoint_id_cos = _mean_centered_cosine(
        compose_maps(id_fwd_shared, id_rev_disjoint).transform(mats[m0][eval_idx]),
        mats[m1][eval_idx],
    )

    # 3. Disjoint Gaussian null hub
    g_dim = min(dim, n_min, min(mat.shape[1] for mat in mats.values()))
    H_gauss_a = rng.standard_normal((n_min, g_dim))
    H_gauss_b = rng.standard_normal((n_min, g_dim))
    g_fwd = ProcrustesMap.fit(mats[m0][ha], H_gauss_a, scale_mode="frobenius")
    g_rev = ProcrustesMap.fit(H_gauss_b, mats[m1][hb], scale_mode="frobenius")
    disjoint_gauss_cos = _mean_centered_cosine(
        compose_maps(g_fwd, g_rev).transform(mats[m0][eval_idx]),
        mats[m1][eval_idx],
    )

    # 4. Real GPA hub on strictly disjoint halves:
    # Build consensus from all other models on train_all = ha || hb, then attach donor on ha only
    # and recipient on hb only so donor and recipient never share a single training fact.
    hub_cos_scores: list[float] = []
    chain_cos_scores: list[float] = []
    for i, donor in enumerate(names):
        for j, recip in enumerate(names):
            if i == j:
                continue
            others = [m for m in names if m not in (donor, recip)]
            if len(others) >= 2:
                hub = GeneralizedProcrustesHub.fit(
                    {m: mats[m][train_all] for m in others},
                    dim=dim,
                    max_iter=20,
                )
                c_a = hub.consensus[:n_min]
                c_b = hub.consensus[n_min:]
            else:
                # 3-model case: use the 3rd model's PCA coordinates as the hub space
                mid = others[0]
                mid_mat = mats[mid][train_all]
                mid_c = mid_mat - mid_mat.mean(axis=0)
                _, _, vt = np.linalg.svd(mid_c, full_matrices=False)
                r_eff = min(dim, mid_c.shape[0], mid_c.shape[1])
                c_all = mid_c @ vt[:r_eff].T
                c_a = c_all[:n_min]
                c_b = c_all[n_min:]

            fwd = ProcrustesMap.fit(mats[donor][ha], c_a, scale_mode="frobenius")
            rev = ProcrustesMap.fit(c_b, mats[recip][hb], scale_mode="frobenius")
            hub_cos_scores.append(
                _mean_centered_cosine(compose_maps(fwd, rev).transform(mats[donor][eval_idx]), mats[recip][eval_idx])
            )

            # 2-hop disjoint chain via first intermediate model
            mid = others[0]
            m_dm = ProcrustesMap.fit(mats[donor][ha], mats[mid][ha], scale_mode="frobenius")
            m_mr = ProcrustesMap.fit(mats[mid][hb], mats[recip][hb], scale_mode="frobenius")
            chain_cos_scores.append(
                _mean_centered_cosine(compose_maps(m_dm, m_mr).transform(mats[donor][eval_idx]), mats[recip][eval_idx])
            )

    return {
        "n_models": len(names),
        "n_half_a": int(len(ha)),
        "n_half_b": int(len(hb)),
        "n_eval": int(len(eval_idx)),
        "shared_fact_identity_null_cos": round(shared_id_cos, 6),
        "disjoint_identity_null_cos": round(disjoint_id_cos, 6),
        "disjoint_gaussian_null_cos": round(disjoint_gauss_cos, 6),
        "disjoint_hub_mean_cos": round(float(np.mean(hub_cos_scores)), 6),
        "disjoint_chain_mean_cos": round(float(np.mean(chain_cos_scores)), 6),
        "n_pairs": len(hub_cos_scores),
    }
