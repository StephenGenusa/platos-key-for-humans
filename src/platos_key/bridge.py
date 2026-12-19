"""High-level 'for humans' Bridge API: one-line alignment, soft-blended swaps, and steering vector porting."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray

from platos_key.datasets import Fact, load_counterfact, load_facts_jsonl
from platos_key.utils import filter_norm_outliers

from platos_key.maps import AffineMap, ProcrustesMap, _npz_path
from platos_key.model import (
    ExtractedKeys,
    HFModelAdapter,
    _resolve_blocks,
    extract_keys_for_facts,
)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SwapResult:
    """Human-readable result of swapping one donor concept into a recipient prompt."""

    donor_prompt: str
    donor_subject: str
    donor_output: str
    recipient_prompt: str
    recipient_subject: str
    before: str
    after: str
    layer_a: int
    layer_b: int
    alpha: float

    @property
    def changed(self) -> bool:
        return self.before.strip().lower() != self.after.strip().lower()


@dataclass
class Bridge:
    """A calibrated closed-form bridge between a frozen donor LLM and a frozen recipient LLM.

    Supports:
      - ``bridge.swap(...)``: hard or soft-blended (``alpha``) concept key transfer
      - ``bridge.port_vector(v)``: closed-form transfer of steering / difference vectors
      - ``bridge.steer(...)``: inject a donor-derived steering vector into the recipient
      - ``bridge.save(path)`` / ``Bridge.load(path)``: compact single-file persistence
    """

    donor_model_id: str
    recipient_model_id: str
    layer_a: int
    layer_b: int
    key_map: ProcrustesMap | AffineMap
    metadata: dict[str, Any] = field(default_factory=dict)

    def map_key(self, z_donor: ArrayLike) -> FloatArray:
        """Map a donor hidden state (or batch) into recipient representation space."""
        return self.key_map.transform(z_donor)

    def port_vector(self, v_donor: ArrayLike) -> FloatArray:
        """Port a difference vector, steering vector, or 2D batch (e.g., SAE decoder matrix)
        from donor space into recipient space.

        Because ``v = z_pos - z_neg`` is a difference vector, mean offsets cancel:
            ``v_recipient = s * R @ v_donor``  (for ProcrustesMap)
            ``v_recipient = W @ v_donor``      (for general AffineMap)
        """
        arr = np.asarray(v_donor, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if isinstance(self.key_map, ProcrustesMap):
            x = arr if self.key_map.donor_channel_scale is None else (arr / self.key_map.donor_channel_scale)
            out = self.key_map.scale * (x @ self.key_map.rotation.T)
            if self.key_map.channel_scale is not None:
                out = out * self.key_map.channel_scale
        else:
            out = arr @ self.key_map.weight.T
        return out[0] if single else out

    def swap(
        self,
        donor_prompt: str,
        subject: str,
        *,
        into: str,
        target_subject: str,
        alpha: float = 1.0,
        patch_span: Literal["last", "all"] = "last",
        max_new_tokens: int = 8,
        donor: HFModelAdapter | None = None,
        recipient: HFModelAdapter | None = None,
        local_files_only: bool = False,
        device: str | None = None,
    ) -> SwapResult:
        """Swap donor's key for ``subject`` into recipient's prompt at ``target_subject``.

        Args:
            alpha: Blend weight in ``(0, 1]``. ``1.0`` performs a full replacement
                (standard Plato's Key); values like ``0.7`` blend
                ``alpha * mapped_donor + (1 - alpha) * recipient_own``.
            patch_span: ``"last"`` (final subject token) or ``"all"`` (every token
                in the target subject span; recommended for multi-token subjects).
        """
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")

        eff_chat = bool(self.metadata.get("chat_mode", False))
        eff_sys = self.metadata.get("system_prompt")
        eff_prefix = str(self.metadata.get("prompt_prefix") or "")

        owns_donor = donor is None
        d_mod = donor or HFModelAdapter(
            self.donor_model_id,
            device=device,
            local_files_only=local_files_only,
            chat_mode=eff_chat,
            system_prompt=eff_sys,
            prompt_prefix=eff_prefix,
        )
        try:
            d_res = d_mod.run(
                donor_prompt,
                subject,
                max_new_tokens=max_new_tokens,
                extract_layers=[self.layer_a],
            )
            assert d_res.keys is not None
            z_donor = d_res.keys[self.layer_a]
        finally:
            if owns_donor:
                d_mod.unload()

        mapped = self.map_key(z_donor)

        owns_recip = recipient is None
        r_mod = recipient or HFModelAdapter(
            self.recipient_model_id,
            device=device,
            local_files_only=local_files_only,
            chat_mode=eff_chat,
            system_prompt=eff_sys,
            prompt_prefix=eff_prefix,
        )
        try:
            before_res = r_mod.run(
                into,
                target_subject,
                max_new_tokens=max_new_tokens,
                extract_layers=[self.layer_b] if alpha < 1.0 else None,
            )
            if alpha < 1.0:
                assert before_res.keys is not None
                patch_vec = alpha * mapped + (1.0 - alpha) * before_res.keys[self.layer_b].astype(np.float64)
            else:
                patch_vec = mapped
            span_kw: dict[str, Any] = {"patch_span": patch_span} if patch_span != "last" else {}
            after_res = r_mod.run(
                into,
                target_subject,
                max_new_tokens=max_new_tokens,
                patch=(self.layer_b, patch_vec),
                **span_kw,
            )
        finally:
            if owns_recip:
                r_mod.unload()

        return SwapResult(
            donor_prompt=donor_prompt,
            donor_subject=subject,
            donor_output=d_res.text.strip(),
            recipient_prompt=into,
            recipient_subject=target_subject,
            before=before_res.text.strip(),
            after=after_res.text.strip(),
            layer_a=self.layer_a,
            layer_b=self.layer_b,
            alpha=alpha,
        )

    @torch.inference_mode()
    def save(self, path: str | Path) -> Path:
        p = _npz_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "donor_model_id": self.donor_model_id,
            "recipient_model_id": self.recipient_model_id,
            "layer_a": self.layer_a,
            "layer_b": self.layer_b,
            "extra": self.metadata,
            "map_metadata": self.key_map.metadata,
        }
        if isinstance(self.key_map, ProcrustesMap):
            arrays: dict[str, Any] = {
                "bridge_kind": "procrustes",
                "mu_a": self.key_map.mu_a,
                "mu_b": self.key_map.mu_b,
                "rotation": self.key_map.rotation,
                "scale": np.array(self.key_map.scale, dtype=np.float64),
                "scale_mode": np.array(self.key_map.scale_mode),
                "bridge_meta": np.array(json.dumps(meta)),
            }
            if self.key_map.channel_scale is not None:
                arrays["channel_scale"] = self.key_map.channel_scale
            if self.key_map.donor_channel_scale is not None:
                arrays["donor_channel_scale"] = self.key_map.donor_channel_scale
            np.savez(p, **arrays)
        else:
            np.savez(
                p,
                bridge_kind="affine",
                weight=self.key_map.weight,
                bias=self.key_map.bias,
                bridge_meta=np.array(json.dumps(meta)),
            )
        return p

    @classmethod
    def load(cls, path: str | Path) -> Bridge:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["bridge_meta"]))
            map_meta = dict(meta.get("map_metadata", {}))
            kind = str(data["bridge_kind"])
            if kind == "procrustes":
                c_scale = (
                    np.asarray(data["channel_scale"], dtype=np.float64)
                    if "channel_scale" in data.files
                    else None
                )
                dc_scale = (
                    np.asarray(data["donor_channel_scale"], dtype=np.float64)
                    if "donor_channel_scale" in data.files
                    else None
                )
                km: ProcrustesMap | AffineMap = ProcrustesMap(
                    mu_a=np.asarray(data["mu_a"], dtype=np.float64),
                    mu_b=np.asarray(data["mu_b"], dtype=np.float64),
                    rotation=np.asarray(data["rotation"], dtype=np.float64),
                    scale=float(data["scale"]),
                    scale_mode=str(data["scale_mode"]),  # type: ignore[arg-type]
                    metadata=map_meta,
                    channel_scale=c_scale,
                    donor_channel_scale=dc_scale,
                )
            else:
                km = AffineMap(
                    weight=np.asarray(data["weight"], dtype=np.float64),
                    bias=np.asarray(data["bias"], dtype=np.float64),
                    metadata=map_meta,
                )
            return cls(
                donor_model_id=str(meta["donor_model_id"]),
                recipient_model_id=str(meta["recipient_model_id"]),
                layer_a=int(meta["layer_a"]),
                layer_b=int(meta["layer_b"]),
                key_map=km,
                metadata=dict(meta.get("extra", {})),
            )


class SteeringVector:
    """A portable activation steering vector with one-line porting, context-manager apply, and batched decode."""

    vector: FloatArray
    layer: int
    model_id: str | None = None
    position: Literal["last", "mean"] = "last"
    prompt_template: str | None = None
    chat_mode: bool = False
    system_prompt: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def norm(self) -> float:
        return float(np.linalg.norm(self.vector))

    def port(
        self,
        bridge: Bridge,
        *,
        target_norm: float | None = None,
        preserve_scale: bool = True,
    ) -> SteeringVector:
        """Port this steering vector closed-form through ``bridge`` into the recipient space.

        When ``preserve_scale=True`` (default) and ``target_norm`` is omitted on a
        ``ProcrustesMap``, compensates for norm attenuation from semi-orthogonal
        down-projection (``d_a > d_b``) so ``strength=1.0`` matches the recipient's
        natural activation scale (``scale * ||v_donor||``).
        """
        ported = bridge.port_vector(self.vector)
        cur = float(np.linalg.norm(ported))
        if target_norm is not None:
            if cur > 0.0:
                ported = ported * (float(target_norm) / cur)
        elif preserve_scale and isinstance(bridge.key_map, ProcrustesMap) and cur > 0.0:
            expected_norm = abs(float(bridge.key_map.scale)) * self.norm
            if expected_norm > 0.0:
                ported = ported * (expected_norm / cur)
        b_meta = bridge.metadata
        inherited_pos = b_meta["position"] if b_meta.get("position") is not None else self.position
        inherited_tpl = (
            b_meta["prompt_template"]
            if b_meta.get("prompt_template") is not None
            else self.prompt_template
        )
        inherited_chat = bool(b_meta["chat_mode"]) if "chat_mode" in b_meta else self.chat_mode
        inherited_sys = (
            b_meta["system_prompt"]
            if b_meta.get("system_prompt") is not None
            else self.system_prompt
        )
        return SteeringVector(
            vector=ported,
            layer=bridge.layer_b,
            model_id=bridge.recipient_model_id,
            position=inherited_pos,
            prompt_template=inherited_tpl,
            chat_mode=inherited_chat,
            system_prompt=inherited_sys,
            metadata={**self.metadata, "ported_from": self.model_id, "ported_from_layer": self.layer},
        )

    @contextmanager
    def save(self, path: str | Path) -> Path:
        p = _npz_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            steering_kind="steering_vector",
            vector=self.vector,
            layer=np.array(self.layer, dtype=np.int64),
            model_id=np.array("" if self.model_id is None else self.model_id),
            position=np.array(self.position),
            prompt_template=np.array("" if self.prompt_template is None else self.prompt_template),
            chat_mode=np.array(self.chat_mode, dtype=np.bool_),
            system_prompt=np.array("" if self.system_prompt is None else self.system_prompt),
            metadata=np.array(json.dumps(self.metadata)),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> SteeringVector:
        with np.load(path, allow_pickle=False) as d:
            mid = str(d["model_id"])
            tpl = str(d["prompt_template"])
            chat_mode = bool(d["chat_mode"]) if "chat_mode" in d.files else False
            sys_raw = str(d["system_prompt"]) if "system_prompt" in d.files else ""
            return cls(
                vector=np.asarray(d["vector"], dtype=np.float64),
                layer=int(d["layer"]),
                model_id=mid if mid else None,
                position=str(d["position"]),  # type: ignore[arg-type]
                prompt_template=tpl if tpl else None,
                chat_mode=chat_mode,
                system_prompt=sys_raw if sys_raw else None,
                metadata=json.loads(str(d["metadata"])),
            )
