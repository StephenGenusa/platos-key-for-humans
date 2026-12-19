"""Portable, model-agnostic ConceptBank in a compact canonical space (e.g., 256-D fp16).

Enables:
  1. Dark-memory rescue: assist a small local model with canonical entity keys
     built once offline from a stronger model (or multi-model GPA hub).
  2. Latent concept lookup / "Neuralese" inspection: project any model's hidden
     state into the bank and list the nearest known concepts.
  3. Confidence / hallucination flagging: measure disagreement between a model's
     own entity key and the canonical bank key in <1 ms.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from platos_key.utils import filter_norm_outliers
from platos_key.maps import GeneralizedProcrustesHub, ProcrustesMap, _npz_path
from platos_key.model import HFModelAdapter

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class BankAdapter:
    """Lightweight O(1) adapter connecting one model to a portable ConceptBank."""

    model_id: str
    layer: int
    to_bank: ProcrustesMap  # d_model -> dim_bank
    from_bank: ProcrustesMap  # dim_bank -> d_model

    def save(self, path: str | Path) -> Path:
        p = _npz_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            model_id=np.array(self.model_id),
            layer=np.array(self.layer, dtype=np.int64),
            to_mu_a=self.to_bank.mu_a,
            to_mu_b=self.to_bank.mu_b,
            to_R=self.to_bank.rotation,
            to_s=np.array(self.to_bank.scale, dtype=np.float64),
            from_mu_a=self.from_bank.mu_a,
            from_mu_b=self.from_bank.mu_b,
            from_R=self.from_bank.rotation,
            from_s=np.array(self.from_bank.scale, dtype=np.float64),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> BankAdapter:
        with np.load(path, allow_pickle=False) as d:
            return cls(
                model_id=str(d["model_id"]),
                layer=int(d["layer"]),
                to_bank=ProcrustesMap(
                    mu_a=np.asarray(d["to_mu_a"], dtype=np.float64),
                    mu_b=np.asarray(d["to_mu_b"], dtype=np.float64),
                    rotation=np.asarray(d["to_R"], dtype=np.float64),
                    scale=float(d["to_s"]),
                ),
                from_bank=ProcrustesMap(
                    mu_a=np.asarray(d["from_mu_a"], dtype=np.float64),
                    mu_b=np.asarray(d["from_mu_b"], dtype=np.float64),
                    rotation=np.asarray(d["from_R"], dtype=np.float64),
                    scale=float(d["from_s"]),
                ),
            )


@dataclass(frozen=True)
class AssistResult:
    """Output of assisting a model prompt using a ConceptBank."""

    prompt: str
    subject: str
    before: str
    after: str
    disagreement: float
    assisted: bool
    alpha: float
    nearest_own: list[tuple[str, float]]


@dataclass(frozen=True)
class InspectResult:
    """Prefill-only latent inspection result (zero generated tokens)."""

    prompt: str
    subject: str
    in_bank: bool
    disagreement: float | None
    should_escalate: bool
    nearest_own: list[tuple[str, float]]
    layer: int


@dataclass
class ConceptBank:
    """Compact, model-agnostic vault of canonical entity/concept keys (default 256-D)."""

    dim: int
    subjects: list[str]
    vectors: NDArray[np.float32]  # shape (K, dim)
    metadata: dict[str, Any] = field(default_factory=dict)
    _index: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _unit_vectors: NDArray[np.float32] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.vectors.ndim != 2 or self.vectors.shape != (len(self.subjects), self.dim):
            raise ValueError(
                f"Expected vectors shape ({len(self.subjects)}, {self.dim}), got {self.vectors.shape}"
            )
        self._index = {s: i for i, s in enumerate(self.subjects)}
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self._unit_vectors = (self.vectors / np.maximum(norms, 1e-12)).astype(np.float32)

    def __len__(self) -> int:
        return len(self.subjects)

    def __contains__(self, subject: str) -> bool:
        return subject in self._index

    @classmethod
    def from_model_keys(
        cls,
        keys: ArrayLike,
        subjects: Sequence[str],
        *,
        dim: int = 256,
        mask: NDArray[np.bool_] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ConceptBank:
        """Build a compact ConceptBank by projecting a strong model's keys to top-``dim`` PCs.

        Duplicate subjects are averaged into a single canonical prototype vector.
        """
        arr = np.asarray(keys, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != len(subjects):
            raise ValueError("keys and subjects length mismatch.")

        clean = filter_norm_outliers({0: arr})
        if mask is not None:
            clean &= np.asarray(mask, dtype=bool)

        # Average duplicate subjects into one vector per unique entity
        grouped: dict[str, list[int]] = {}
        for i, subj in enumerate(subjects):
            if clean[i]:
                grouped.setdefault(subj, []).append(i)

        uniq_subjects = sorted(grouped.keys())
        if len(uniq_subjects) < 2:
            raise ValueError("Need at least 2 valid unique subjects to build a ConceptBank.")

        raw_mat = np.stack([arr[grouped[s]].mean(axis=0) for s in uniq_subjects], axis=0)
        centered = raw_mat - raw_mat.mean(axis=0, keepdims=True)

        bank_dim = min(dim, centered.shape[0], centered.shape[1])
        _, _, Vt = np.linalg.svd(centered, full_matrices=False)
        proj = centered @ Vt[:bank_dim].T  # (K, bank_dim)
        # Normalize overall spread to sqrt(K) for clean scale conditioning
        p_norm = float(np.linalg.norm(proj, ord="fro"))
        if p_norm > 0.0:
            proj = proj * (np.sqrt(len(uniq_subjects)) / p_norm)

        return cls(
            dim=bank_dim,
            subjects=uniq_subjects,
            vectors=proj.astype(np.float32),
            metadata=dict(metadata or {}),
        )

    @classmethod
    def from_hub(
        cls,
        hub: GeneralizedProcrustesHub,
        subjects: Sequence[str],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> ConceptBank:
        """Create a ConceptBank directly from a multi-model GeneralizedProcrustesHub consensus."""
        if len(subjects) != hub.consensus.shape[0]:
            raise ValueError("subjects length must match hub.consensus rows.")
        grouped: dict[str, list[int]] = {}
        for i, s in enumerate(subjects):
            grouped.setdefault(s, []).append(i)
        uniq = sorted(grouped.keys())
        vecs = np.stack([hub.consensus[grouped[s]].mean(axis=0) for s in uniq], axis=0)
        return cls(
            dim=hub.dim,
            subjects=uniq,
            vectors=vecs.astype(np.float32),
            metadata={**(metadata or {}), "source": "gpa_hub"},
        )

    def lookup(self, subject: str) -> NDArray[np.float32] | None:
        idx = self._index.get(subject)
        return None if idx is None else self.vectors[idx]

    def add(
        self,
        subjects: Sequence[str],
        model_keys: ArrayLike,
        adapter: BankAdapter,
        *,
        overwrite: bool = False,
    ) -> int:
        """Incrementally add new entities to the bank via an existing ``BankAdapter``.

        Projects ``model_keys`` into canonical bank space without refitting the bank.
        Duplicate subjects within ``subjects`` are averaged. Existing subjects are
        skipped unless ``overwrite=True``.

        Returns the number of entities added or updated.
        """
        arr = np.asarray(model_keys, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[0] != len(subjects):
            raise ValueError(f"subjects ({len(subjects)}) and model_keys ({arr.shape[0]}) length mismatch.")

        projected = adapter.to_bank.transform(arr).astype(np.float32)  # (N, dim)
        grouped: dict[str, list[int]] = {}
        for i, subj in enumerate(subjects):
            grouped.setdefault(subj, []).append(i)

        new_subjects: list[str] = []
        new_vecs: list[NDArray[np.float32]] = []
        changed = 0
        for subj, idxs in grouped.items():
            vec = projected[idxs].mean(axis=0).astype(np.float32)
            existing_idx = self._index.get(subj)
            if existing_idx is not None:
                if overwrite:
                    self.vectors[existing_idx] = vec
                    changed += 1
            else:
                new_subjects.append(subj)
                new_vecs.append(vec)
                changed += 1

        if new_subjects:
            self.subjects.extend(new_subjects)
            self.vectors = np.concatenate([self.vectors, np.stack(new_vecs, axis=0)], axis=0)

        if changed > 0:
            self._index = {s: i for i, s in enumerate(self.subjects)}
            norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
            self._unit_vectors = (self.vectors / np.maximum(norms, 1e-12)).astype(np.float32)
        return changed

    def nearest(
        self,
        bank_vector: ArrayLike,
        *,
        top_k: int = 5,
        candidates: Sequence[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Find the ``top_k`` closest stored concepts by cosine similarity in canonical space.

        ``candidates`` restricts the search to those subjects (names not in the
        bank are ignored), e.g. the entities that are plausible in the current context.

        Note: middle-layer bare-name keys reflect surface wording/spelling as well
        as semantics (non-overlapping aliases such as ``"NYC"`` vs. ``"New York City"``
        rarely match). Compare against ``char_ngram_nearest()`` as a lexical baseline.
        """
        v = np.asarray(bank_vector, dtype=np.float32).reshape(-1)
        v_norm = float(np.linalg.norm(v))
        if v_norm == 0.0:
            return []
        if candidates is None:
            pool = np.arange(len(self.subjects))
        else:
            pool = np.array(sorted({self._index[c] for c in candidates if c in self._index}), dtype=np.intp)
        k = min(top_k, len(pool))
        if k <= 0:
            return []
        sims = self._unit_vectors[pool] @ (v / v_norm)
        top_idx = np.argpartition(sims, -k)[-k:]
        top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
        return [(self.subjects[int(pool[i])], round(float(sims[int(i)]), 4)) for i in top_idx]

    def calibrate(
        self,
        model_keys: ArrayLike,
        subjects: Sequence[str],
        *,
        model_id: str,
        layer: int,
        mask: NDArray[np.bool_] | None = None,
    ) -> BankAdapter:
        """Fit a lightweight ``BankAdapter`` attaching any model to this bank in O(1)."""
        arr = np.asarray(model_keys, dtype=np.float64)
        clean = filter_norm_outliers({0: arr})
        if mask is not None:
            clean &= np.asarray(mask, dtype=bool)

        m_rows: list[NDArray[np.float64]] = []
        b_rows: list[NDArray[np.float64]] = []
        seen: set[str] = set()
        for i, subj in enumerate(subjects):
            if not clean[i] or subj in seen:
                continue
            b_vec = self.lookup(subj)
            if b_vec is not None:
                seen.add(subj)
                m_rows.append(arr[i])
                b_rows.append(b_vec.astype(np.float64))

        if len(m_rows) < 2:
            raise ValueError(f"Need at least 2 overlapping subjects to calibrate, found {len(m_rows)}")

        Z_m = np.stack(m_rows, axis=0)
        Z_b = np.stack(b_rows, axis=0)
        return BankAdapter(
            model_id=model_id,
            layer=layer,
            to_bank=ProcrustesMap.fit(Z_m, Z_b, metadata={"model": model_id, "layer": layer}),
            from_bank=ProcrustesMap.fit(Z_b, Z_m, metadata={"model": model_id, "layer": layer}),
        )

    def disagreement(
        self,
        own_key: ArrayLike,
        subject: str,
        adapter: BankAdapter,
    ) -> float:
        """Cosine distance ``1 - cos(to_bank(own_key), bank[subject])`` in canonical space.

        Higher values indicate the model's internal representation of ``subject``
        diverges from the canonical concept key (hallucination / dark-memory signal).
        """
        canon = self.lookup(subject)
        if canon is None:
            return float("nan")
        proj = adapter.to_bank.transform(own_key)
        denom = float(np.linalg.norm(proj) * np.linalg.norm(canon))
        if denom == 0.0:
            return 1.0
        cos = float(np.dot(proj, canon) / denom)
        return float(1.0 - np.clip(cos, -1.0, 1.0))

    def inspect(
        self,
        recipient: HFModelAdapter,
        prompt: str,
        subject: str,
        adapter: BankAdapter,
        *,
        disagreement_threshold: float | None = None,
        escalate_unknown: bool = True,
        top_k_nearest: int = 5,
    ) -> InspectResult:
        """Prefill-only latent inspection: measure disagreement & nearest concepts with zero decoding.

        Useful for low-latency (~18 ms on RTX 4090) pre-generation hallucination
        detection and edge-to-cloud escalation routing.
        """
        res = recipient.run(prompt, subject, max_new_tokens=0, extract_layers=[adapter.layer])
        assert res.keys is not None
        own_key = res.keys[adapter.layer].astype(np.float64)
        own_in_bank = adapter.to_bank.transform(own_key)
        nearest_own = self.nearest(own_in_bank, top_k=top_k_nearest)

        in_bank = subject in self
        if not in_bank:
            return InspectResult(
                prompt=prompt,
                subject=subject,
                in_bank=False,
                disagreement=None,
                should_escalate=escalate_unknown,
                nearest_own=nearest_own,
                layer=adapter.layer,
            )

        dis = round(self.disagreement(own_key, subject, adapter), 4)
        should_esc = disagreement_threshold is not None and dis >= disagreement_threshold
        return InspectResult(
            prompt=prompt,
            subject=subject,
            in_bank=True,
            disagreement=dis,
            should_escalate=should_esc,
            nearest_own=nearest_own,
            layer=adapter.layer,
        )

    def assist(
        self,
        recipient: HFModelAdapter,
        prompt: str,
        subject: str,
        adapter: BankAdapter,
        *,
        alpha: float = 0.85,
        disagreement_threshold: float | None = None,
        max_new_tokens: int = 8,
        top_k_nearest: int = 5,
    ) -> AssistResult:
        """Assist ``recipient`` by blending the canonical bank key for ``subject``.

        If ``disagreement_threshold`` is provided, only intervenes when the
        model's own key disagrees with the bank by more than that threshold.
        """
        before_res = recipient.run(
            prompt, subject, max_new_tokens=max_new_tokens, extract_layers=[adapter.layer]
        )
        assert before_res.keys is not None
        own_key = before_res.keys[adapter.layer].astype(np.float64)
        own_in_bank = adapter.to_bank.transform(own_key)
        nearest_own = self.nearest(own_in_bank, top_k=top_k_nearest)

        canon = self.lookup(subject)
        if canon is None:
            return AssistResult(
                prompt=prompt,
                subject=subject,
                before=before_res.text.strip(),
                after=before_res.text.strip(),
                disagreement=float("nan"),
                assisted=False,
                alpha=alpha,
                nearest_own=nearest_own,
            )

        dis = self.disagreement(own_key, subject, adapter)
        should_assist = disagreement_threshold is None or dis >= disagreement_threshold
        if not should_assist:
            return AssistResult(
                prompt=prompt,
                subject=subject,
                before=before_res.text.strip(),
                after=before_res.text.strip(),
                disagreement=round(dis, 4),
                assisted=False,
                alpha=alpha,
                nearest_own=nearest_own,
            )

        bank_in_recip = adapter.from_bank.transform(canon)
        blended = alpha * bank_in_recip + (1.0 - alpha) * own_key
        after_res = recipient.run(
            prompt, subject, max_new_tokens=max_new_tokens, patch=(adapter.layer, blended)
        )
        return AssistResult(
            prompt=prompt,
            subject=subject,
            before=before_res.text.strip(),
            after=after_res.text.strip(),
            disagreement=round(dis, 4),
            assisted=True,
            alpha=alpha,
            nearest_own=nearest_own,
        )

    def save(self, path: str | Path) -> Path:
        """Save compact fp16 ConceptBank to a single ``.npz`` archive."""
        p = _npz_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            dim=np.array(self.dim, dtype=np.int64),
            subjects=np.array(json.dumps(self.subjects)),
            vectors=self.vectors.astype(np.float16),
            metadata=np.array(json.dumps(self.metadata)),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> ConceptBank:
        with np.load(path, allow_pickle=False) as d:
            return cls(
                dim=int(d["dim"]),
                subjects=json.loads(str(d["subjects"])),
                vectors=np.asarray(d["vectors"], dtype=np.float32),
                metadata=json.loads(str(d["metadata"])),
            )


def _char_ngrams(text: str, n: int) -> dict[str, float]:
    s = f" {text.strip().lower()} "
    if len(s) < n:
        return {s: 1.0} if s.strip() else {}
    counts: dict[str, float] = {}
    for i in range(len(s) - n + 1):
        gram = s[i : i + n]
        counts[gram] = counts.get(gram, 0.0) + 1.0
    norm = float(np.sqrt(sum(v * v for v in counts.values())))
    if norm > 0.0:
        for k in counts:
            counts[k] /= norm
    return counts


