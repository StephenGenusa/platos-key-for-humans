"""Reproducible multi-seed benchmark: run, save as JSON with provenance, render as Markdown.

``run_pair_bench`` repeats the transfer and rescue evaluation over several
subject-split seeds. ``build_report`` adds the environment and dataset
fingerprint, and ``render_markdown`` / ``update_marked_block`` turn the saved
JSON into the table that documentation embeds, so published numbers are
generated rather than copied by hand.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from .datasets import Fact
    from .model import ExtractedKeys, HFModelAdapter

SCHEMA_VERSION = 2


def wilson_interval(hits: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (well behaved near 0 and for small ``total``)."""
    if total <= 0:
        return (0.0, 0.0)
    from statistics import NormalDist

    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    p = hits / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def aggregate_rates(per_seed: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """Summarize ``(hits, total)`` counts over seeds: pooled rate, 95% CI, and per-seed mean/SD."""
    hits = int(sum(h for h, _ in per_seed))
    total = int(sum(t for _, t in per_seed))
    rates = [round(h / t, 4) if t else 0.0 for h, t in per_seed]
    lo, hi = wilson_interval(hits, total)
    return {
        "hits": hits,
        "total": total,
        "rate": hits / total if total else 0.0,
        "ci95": [round(lo, 4), round(hi, 4)],
        "seed_rates": rates,
        "seed_mean": float(np.mean(rates)) if rates else 0.0,
        "seed_std": float(np.std(rates, ddof=1)) if len(rates) > 1 else None,
    }


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment_info() -> dict[str, str]:
    """Versions that decide whether two benchmark runs are comparable."""
    info = {"python": platform.python_version()}
    for dist in ("platos-key-for-humans", "platos-key"):
        try:
            info["platos_key"] = metadata.version(dist)
            break
        except metadata.PackageNotFoundError:
            continue
    else:
        info["platos_key"] = "unknown"
    for name, dist in (("torch", "torch"), ("transformers", "transformers"), ("numpy", "numpy")):
        try:
            info[name] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            info[name] = "unknown"
    try:
        import torch

        info["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover - torch is a hard dependency
        info["device"] = "unknown"
    return info


RESCUE_KEYS = ("rescue", "rescue_control", "rescue_noise", "phrasing_miss", "true_rescue", "true_rescue_control", "true_rescue_noise")


def _add_rescue(counts: dict[str, list[tuple[int, int]]], prefix: str, res: dict[str, Any]) -> None:
    n, n_true, tm = res["tested"], res["true_misses"], res["true_miss"]
    for key, pair in (
        ("rescue", (res["rescued"], n)),
        ("rescue_control", (res["rescued_control"], n)),
        ("rescue_noise", (res["rescued_noise"], n)),
        ("phrasing_miss", (res["phrasing_misses"], n)),
        ("true_rescue", (tm["rescued"], n_true)),
        ("true_rescue_control", (tm["control"], n_true)),
        ("true_rescue_noise", (tm["noise"], n_true)),
    ):
        counts.setdefault(prefix + key, []).append(pair)


def run_pair_bench(
    recipient: HFModelAdapter,
    facts: Sequence[Fact],
    donor_keys: ExtractedKeys,
    recip_keys: ExtractedKeys,
    *,
    layer_a: int,
    layer_b: int,
    seeds: Sequence[int] = (0, 1, 2),
    test_swaps: int = 600,
    max_rescue: int = 500,
    show_progress: bool = False,
    donor_answer_states: ExtractedKeys | None = None,
    recip_answer_states: ExtractedKeys | None = None,
    answer_layers: tuple[int, int] | None = None,
    patch_span: str = "last",
    exclude_answer_in_subject: bool = True,
) -> dict[str, Any]:
    """Transfer and rescue metrics for one directed pair at a fixed layer pair, over several split seeds.

    Each seed draws a new subject-level train/val/test split, refits the map on
    that split's training facts and scores on its test facts, so the spread
    over seeds includes both the fit and the sample.

    When answer states (``extract_keys_for_facts(..., position="last")``) are
    given, the rescue test is repeated with the donor's answer state patched at
    the last prompt token. ``answer_layers=(donor_layer, recipient_layer)``
    fixes the layers; left as ``None`` they are chosen per seed on that seed's
    validation split with ``select_rescue_layers``.
    """
    from .datasets import answer_in_subject, split_by_subject
    from .eval import evaluate_pair, evaluate_rescue, filter_norm_outliers, select_rescue_layers
    from .maps import ProcrustesMap

    with_answer = donor_answer_states is not None and recip_answer_states is not None
    counts: dict[str, list[tuple[int, int]]] = {k: [] for k in ("transfer", "self_swap", "transfer_control")}
    cosines: list[float] = []
    chosen: list[list[int]] = []
    clean = filter_norm_outliers({layer_a: donor_keys.keys[layer_a]}) & filter_norm_outliers(
        {layer_b: recip_keys.keys[layer_b]}
    )
    for seed in seeds:
        report, key_map = evaluate_pair(
            recipient,
            facts,
            donor_keys,
            recip_keys,
            test_swaps=test_swaps,
            split_seed=seed,
            sample_seed=seed + 1,
            layer_pair=(layer_a, layer_b),
            patch_span=patch_span,  # type: ignore[arg-type]
            exclude_answer_in_subject=exclude_answer_in_subject,
            show_progress=show_progress,
        )
        scores = report["scores"]
        for name, key in (("transfer", "rotation"), ("self_swap", "self_swap"), ("transfer_control", "random_rotation")):
            counts[name].append((scores[key]["hits"], scores[key]["total"]))

        common = {
            "split_seed": seed,
            "sample_seed": seed + 1,
            "control_seed": seed + 1,
            "max_facts": max_rescue,
        }
        _add_rescue(
            counts,
            "",
            evaluate_rescue(
                recipient,
                facts,
                donor_keys,
                recip_keys,
                key_map,
                layer_a=layer_a,
                layer_b=layer_b,
                patch_span=patch_span,  # type: ignore[arg-type]
                exclude_answer_in_subject=exclude_answer_in_subject,
                **common,
            ),
        )

        splits = np.array(split_by_subject(facts, seed=seed))
        eval_mask = np.array([f.is_eval for f in facts], dtype=bool)
        if exclude_answer_in_subject:
            not_ans_in_subj = np.array([not answer_in_subject(f) for f in facts], dtype=bool)
        else:
            not_ans_in_subj = np.ones(len(facts), dtype=bool)
        if with_answer:
            ans_donor = _with_recall(donor_answer_states, donor_keys.recalled)  # type: ignore[arg-type]
            ans_recip = _with_recall(recip_answer_states, recip_keys.recalled)  # type: ignore[arg-type]
            if answer_layers is not None:
                ans_a, ans_b = answer_layers
            else:
                ans_a, ans_b, _grid = select_rescue_layers(
                    recipient, facts, ans_donor, ans_recip, split_seed=seed, sample_seed=seed + 1
                )
            chosen.append([ans_a, ans_b])
            fit_mask = (
                filter_norm_outliers({ans_a: ans_donor.keys[ans_a]})
                & filter_norm_outliers({ans_b: ans_recip.keys[ans_b]})
                & donor_keys.recalled
                & recip_keys.recalled
                & not_ans_in_subj
                & (splits == "train")
            )
            answer_map = ProcrustesMap.fit(
                ans_donor.keys[ans_a][fit_mask].astype(np.float64), ans_recip.keys[ans_b][fit_mask].astype(np.float64)
            )
            _add_rescue(
                counts,
                "answer_",
                evaluate_rescue(
                    recipient,
                    facts,
                    ans_donor,
                    ans_recip,
                    answer_map,
                    layer_a=ans_a,
                    layer_b=ans_b,
                    position="last",
                    exclude_answer_in_subject=exclude_answer_in_subject,
                    **common,
                ),
            )

        held = clean & eval_mask & not_ans_in_subj & donor_keys.recalled & recip_keys.recalled & (splits == "test")
        pred = key_map.transform(donor_keys.keys[layer_a][held].astype(np.float64))
        true = recip_keys.keys[layer_b][held].astype(np.float64)
        cos = np.sum(pred * true, axis=1) / (np.linalg.norm(pred, axis=1) * np.linalg.norm(true, axis=1))
        cosines.append(round(float(cos.mean()), 4))

    return {
        "pair": f"{donor_keys.name}->{recip_keys.name}",
        "donor_model": donor_keys.model_id,
        "recipient_model": recip_keys.model_id,
        "layers": [[layer_a, layer_b]],
        "answer_layers": chosen if with_answer else None,
        "answer_layers_selected": ("fixed" if answer_layers is not None else "per-seed validation") if with_answer else None,
        "metrics": {name: aggregate_rates(v) for name, v in counts.items()},
        "held_out_cosine": {"mean": round(float(np.mean(cosines)), 4), "seed_values": cosines},
    }


def _with_recall(states: ExtractedKeys, recalled: Any) -> ExtractedKeys:
    """Same states, but with the recall flags of the entity-key extraction, so both tests use the same facts."""
    from dataclasses import replace

    return replace(states, recalled=recalled)


def build_report(
    pairs: Sequence[dict[str, Any]],
    *,
    facts_path: str | Path,
    num_facts: int,
    seeds: Sequence[int],
) -> dict[str, Any]:
    return {
        "schema": SCHEMA_VERSION,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": environment_info(),
        "dataset": {"name": Path(facts_path).name, "sha256": file_sha256(facts_path), "facts": int(num_facts)},
        "seeds": [int(s) for s in seeds],
        "pairs": list(pairs),
    }


def save_report(report: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return out


def load_report(path: str | Path) -> dict[str, Any]:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if report.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported benchmark schema {report.get('schema')!r}; this version reads {SCHEMA_VERSION}.")
    return report


def _cell(agg: dict[str, Any], *, bold: bool = False) -> str:
    seed_rates = agg.get("seed_rates") or []
    seed_std = agg.get("seed_std")
    if seed_std is not None and len(seed_rates) > 1:
        mean_val = float(agg.get("seed_mean", float(np.mean(seed_rates))))
        rate = f"{mean_val:.1%}"
        sd_pct = float(seed_std) * 100.0
        return f"{'**' + rate + '**' if bold else rate} ± {sd_pct:.1f}"
    rate = f"{agg['rate']:.1%}"
    lo, hi = agg["ci95"]
    return f"{'**' + rate + '**' if bold else rate} [{lo * 100:.1f}–{hi * 100:.1f}]"


def _layer_label(pairs: Sequence[Sequence[int]]) -> str:
    seen = list(dict.fromkeys(f"L{a}→L{b}" for a, b in pairs))
    return ", ".join(seen)


def _eval_answer_rescue_subset(
    recipient: HFModelAdapter,
    facts: Sequence[Fact],
    indices: Sequence[int],
    donor_vecs: np.ndarray,
    own_vecs: np.ndarray,
    key_map: Any,
    layer_b: int,
    *,
    seed: int = 0,
    batch_size: int = 32,
) -> dict[str, int]:
    """Score strict prefix rescue + random-rotation + matched-norm noise controls on ``indices``."""
    from .datasets import fact_matches
    from .maps import random_rotation_control

    n = len(indices)
    if n == 0:
        return {"tested": 0, "rescued": 0, "rescued_control": 0, "rescued_noise": 0}

    rng = np.random.default_rng(10_000 + seed)
    mapped = key_map.transform(donor_vecs.astype(np.float64))
    ctrl_map = random_rotation_control(key_map, seed=20_000 + seed)
    ctrl_mapped = ctrl_map.transform(donor_vecs.astype(np.float64))

    own_norms = np.linalg.norm(own_vecs.astype(np.float64), axis=1, keepdims=True)
    noise = rng.normal(size=own_vecs.shape)
    noise *= own_norms / np.maximum(np.linalg.norm(noise, axis=1, keepdims=True), 1e-12)

    hits_map = hits_ctrl = hits_noise = 0
    for start in range(0, n, batch_size):
        chunk_idx = indices[start : start + batch_size]
        chunk_facts = [facts[i] for i in chunk_idx]
        steps = max(recipient.steps_for(a) for f in chunk_facts for a in (f.answer, *f.aliases))
        prompts = [f.prompt for f in chunk_facts]
        subjects = [f.subject for f in chunk_facts]
        end = start + len(chunk_idx)

        res_m = recipient.run_batch(prompts, subjects, max_new_tokens=steps, patch=(layer_b, mapped[start:end]), position="last")
        res_c = recipient.run_batch(prompts, subjects, max_new_tokens=steps, patch=(layer_b, ctrl_mapped[start:end]), position="last")
        res_n = recipient.run_batch(prompts, subjects, max_new_tokens=steps, patch=(layer_b, noise[start:end]), position="last")
        for f, rm, rc, rn in zip(chunk_facts, res_m, res_c, res_n):
            hits_map += int(fact_matches(rm.text, f, match_mode="prefix"))
            hits_ctrl += int(fact_matches(rc.text, f, match_mode="prefix"))
            hits_noise += int(fact_matches(rn.text, f, match_mode="prefix"))

    return {"tested": n, "rescued": hits_map, "rescued_control": hits_ctrl, "rescued_noise": hits_noise}


def _fit_procrustes_fast(Z_a: np.ndarray, Z_b: np.ndarray, device: Any = None) -> Any:
    """Exact float64 ProcrustesMap fit using GPU/QR-reduced SVD when available."""
    from .maps import ProcrustesMap

    return ProcrustesMap.fit(Z_a, Z_b, device=device)


def run_answer_held_out_bench(
    recipient: HFModelAdapter,
    facts: Sequence[Fact],
    donor_states: ExtractedKeys,
    recip_states: ExtractedKeys,
    *,
    seeds: Sequence[int] = (0, 1, 2),
    train_frac: float = 0.6,
    val_frac: float = 0.15,
    max_val: int = 150,
    max_test: int | None = 500,
    answer_layers: tuple[int, int] | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Multi-seed strict answer-held-out benchmark (0% answer & 0% subject overlap).

    For each seed, splits unique normalized answers via ``split_by_answer()``,
    fits Procrustes on shared-recalled training facts, selects ``(layer_a, layer_b)``
    on the answer-held-out validation split (unless fixed), and evaluates on unseen
    test answers with both random-rotation and matched-norm noise controls.
    """
    from .datasets import fact_matches, split_by_answer
    from .eval import filter_norm_outliers

    def _norm(s: str) -> str:
        return " ".join(s.lower().strip().split())

    counts: dict[str, list[tuple[int, int]]] = {"rescue": [], "control": [], "noise": []}
    chosen_layers: list[list[int]] = []
    distinct_ans_per_seed: list[int] = []
    train_n_per_seed: list[int] = []

    # Precompute norm-outlier masks once per layer (not inside seed x layer_a x layer_b!)
    clean_a_by_layer = {la: filter_norm_outliers({la: donor_states.keys[la]}) for la in donor_states.layers}
    clean_b_by_layer = {lb: filter_norm_outliers({lb: recip_states.keys[lb]}) for lb in recip_states.layers}
    shared = donor_states.recalled & recip_states.recalled
    rescue_mask = donor_states.recalled & (~recip_states.recalled)

    for seed in seeds:
        sp = np.array(
            split_by_answer(facts, train_frac=train_frac, val_frac=val_frac, seed=seed, drop_shared_subjects=True)
        )

        if answer_layers is not None:
            la, lb = int(answer_layers[0]), int(answer_layers[1])
        else:
            best_rate, la, lb = -1.0, sorted(donor_states.layers)[0], sorted(recip_states.layers)[0]
            # Draw one fixed validation permutation per seed so every (layer_a, layer_b) candidate
            # is scored on the same validation facts (not a different RNG subsample per grid cell).
            val_order = np.random.default_rng(seed + 100).permutation(
                np.where(rescue_mask & (sp == "val"))[0]
            )
            for cand_b in sorted(recip_states.layers):
                Zb_c = recip_states.keys[cand_b]
                for cand_a in sorted(donor_states.layers):
                    Za_c = donor_states.keys[cand_a]
                    clean_c = clean_a_by_layer[cand_a] & clean_b_by_layer[cand_b]
                    tr_c = np.where(clean_c & shared & (sp == "train"))[0]
                    va_c = val_order[clean_c[val_order]]
                    if len(tr_c) < 20 or len(va_c) == 0:
                        continue
                    if len(va_c) > max_val:
                        va_c = np.sort(va_c[:max_val])
                    else:
                        va_c = np.sort(va_c)
                    mp_c = _fit_procrustes_fast(Za_c[tr_c], Zb_c[tr_c], device=getattr(recipient, "device", None))
                    mapped_v = mp_c.transform(Za_c[va_c].astype(np.float64))
                    hits_v = 0
                    for s0 in range(0, len(va_c), batch_size):
                        ci = va_c[s0 : s0 + batch_size]
                        cf = [facts[int(i)] for i in ci]
                        st = max(recipient.steps_for(a) for f in cf for a in (f.answer, *f.aliases))
                        rv = recipient.run_batch(
                            [f.prompt for f in cf],
                            [f.subject for f in cf],
                            max_new_tokens=st,
                            patch=(cand_b, mapped_v[s0 : s0 + len(ci)]),
                            position="last",
                        )
                        hits_v += sum(int(fact_matches(r.text, f, match_mode="prefix")) for r, f in zip(rv, cf))
                    rate_v = hits_v / len(va_c)
                    if rate_v > best_rate:
                        best_rate, la, lb = rate_v, cand_a, cand_b

        chosen_layers.append([la, lb])
        Za, Zb = donor_states.keys[la], recip_states.keys[lb]
        clean = clean_a_by_layer[la] & clean_b_by_layer[lb]
        tr_idx = np.where(clean & shared & (sp == "train"))[0]
        te_idx = np.where(clean & rescue_mask & (sp == "test"))[0]
        if max_test is not None and len(te_idx) > max_test:
            te_idx = np.sort(np.random.default_rng(seed + 500).choice(te_idx, size=max_test, replace=False))

        # Sanity invariants: 0% answer overlap and 0% subject overlap
        tr_ans = {_norm(facts[int(i)].answer) for i in tr_idx}
        te_ans = {_norm(facts[int(i)].answer) for i in te_idx}
        tr_subj = {_norm(facts[int(i)].subject) for i in tr_idx}
        te_subj = {_norm(facts[int(i)].subject) for i in te_idx}
        assert tr_ans.isdisjoint(te_ans), "Answer overlap detected in strict answer-held-out split"
        assert tr_subj.isdisjoint(te_subj), "Subject overlap detected in strict answer-held-out split"

        mp = _fit_procrustes_fast(Za[tr_idx], Zb[tr_idx], device=getattr(recipient, "device", None))
        res = _eval_answer_rescue_subset(
            recipient,
            facts,
            [int(i) for i in te_idx],
            Za[te_idx],
            Zb[te_idx],
            mp,
            lb,
            seed=seed,
            batch_size=batch_size,
        )
        counts["rescue"].append((res["rescued"], res["tested"]))
        counts["control"].append((res["rescued_control"], res["tested"]))
        counts["noise"].append((res["rescued_noise"], res["tested"]))
        distinct_ans_per_seed.append(len(te_ans))
        train_n_per_seed.append(int(len(tr_idx)))
        print(
            f"[bench-aho] {donor_states.name}->{recip_states.name} seed={seed} L{la}->L{lb}: "
            f"rescue={res['rescued']}/{res['tested']} ({res['rescued']/max(1,res['tested']):.1%}) "
            f"ctrl={res['rescued_control']}/{res['tested']} noise={res['rescued_noise']}/{res['tested']}",
            flush=True,
        )

    return {
        "pair": f"{donor_states.name}->{recip_states.name}",
        "donor_model": donor_states.model_id,
        "recipient_model": recip_states.model_id,
        "layer_selection": "fixed" if answer_layers is not None else "val_answer_held_out",
        "answer_layers": chosen_layers,
        "train_n_per_seed": train_n_per_seed,
        "test_distinct_answers": distinct_ans_per_seed,
        "metrics": {k: aggregate_rates(v) for k, v in counts.items()},
    }


def build_answer_held_out_report(
    base_pairs: Sequence[dict[str, Any]],
    instruct_pairs: Sequence[dict[str, Any]],
    *,
    facts_path: str | Path,
    num_facts: int,
    seeds: Sequence[int],
    train_frac: float = 0.6,
    val_frac: float = 0.15,
) -> dict[str, Any]:
    """Attach environment, dataset fingerprint, and protocol metadata to an answer-held-out benchmark."""
    p = Path(facts_path)
    return {
        "schema": SCHEMA_VERSION,
        "kind": "answer_held_out",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": environment_info(),
        "dataset": {
            "name": p.name,
            "sha256": file_sha256(p) if p.exists() else "unknown",
            "facts": int(num_facts),
        },
        "seeds": [int(s) for s in seeds],
        "protocol": {
            "split": f"split_by_answer(train_frac={train_frac}, val_frac={val_frac}, drop_shared_subjects=True)",
            "answer_overlap": 0,
            "subject_overlap": 0,
            "match_mode": "prefix",
            "generator": "platos-key bench-answer-held-out",
        },
        "base_pairs": list(base_pairs),
        "instruct_pairs": list(instruct_pairs),
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Two tables, one row per pair (and per patch): per-seed mean ± SD for multi-seed runs, or 95% Wilson CIs for single-seed runs."""
    env, data, seeds = report["environment"], report["dataset"], report["seeds"]
    lines = [
        "**Transfer** (swap between facts both models recall)",
        "",
        "| Donor → Recipient | Layers | Held-out cos | Transfer | Self-swap ceiling | Random rotation |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for p in report["pairs"]:
        m = p["metrics"]
        name = p["pair"].replace("->", " → ")
        lines.append(
            f"| `{name}` | `{_layer_label(p['layers'])}` | {p['held_out_cosine']['mean']:.3f} | {_cell(m['transfer'], bold=True)} | "
            f"{_cell(m['self_swap'])} | {_cell(m['transfer_control'])} |"
        )
    lines += [
        "",
        "**Rescue** (held-out facts the donor recalls and the recipient misses)",
        "",
        "| Donor → Recipient | Patch | Strict: rescued | Random rotation | Noise | Phrasing misses | True misses: rescued | Random rotation | Noise |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in report["pairs"]:
        m = p["metrics"]
        name = p["pair"].replace("->", " → ")
        rows = [("", f"entity key `{_layer_label(p['layers'])}`")]
        if "answer_rescue" in m:
            rows.append(("answer_", f"answer state `{_layer_label(p['answer_layers'])}`"))
        for prefix, label in rows:
            lines.append(
                f"| `{name}` | {label} | {_cell(m[prefix + 'rescue'], bold=True)} | {_cell(m[prefix + 'rescue_control'])} | "
                f"{_cell(m[prefix + 'rescue_noise'])} | {m[prefix + 'phrasing_miss']['rate']:.1%} | "
                f"{_cell(m[prefix + 'true_rescue'], bold=True)} | {_cell(m[prefix + 'true_rescue_control'])} | {_cell(m[prefix + 'true_rescue_noise'])} |"
            )
    n_seed = len(seeds)
    if n_seed > 1:
        spread_note = (
            f"Mean ± sample SD (percentage points) across {n_seed} subject-split seeds "
            f"({', '.join(str(s) for s in seeds)}); resplits overlap ~19% pairwise, so counts are not pooled as independent Wilson trials. "
        )
    else:
        spread_note = f"Single seed ({', '.join(str(s) for s in seeds)}); brackets are 95% Wilson intervals in percent. "
    lines += [
        "",
        spread_note
        + "*Strict* scores a prefix match over every miss. *Phrasing misses* are misses whose unpatched output already contains the answer in its first clause; "
        "*True misses* drops those and scores the answer anywhere in the first clause. *Noise* patches Gaussian noise with the norm of the recipient's own state. "
        f"Dataset `{data['name']}` ({data['facts']:,} facts, SHA-256 `{data['sha256'][:12]}`). "
        f"platos-key {env.get('platos_key', '?')}, torch {env.get('torch', '?')}, transformers {env.get('transformers', '?')}, "
        f"{env.get('device', '?')}; generated {report['created'][:10]}.",
    ]
    return "\n".join(lines)


def render_answer_held_out_markdown(report: dict[str, Any]) -> str:
    """Render ``benchmarks/answer_held_out.json`` as a Markdown table."""
    env, data = report["environment"], report["dataset"]
    seeds = report.get("seeds") or [0]
    n_seed = len(seeds)
    lines = [
        "| Pair | Val-Selected Layers | **Strict Answer-Held-Out (0% overlap)** | Random Rotation | Matched-Norm Noise | Unseen Ans / Seed |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for key in ("base_pairs", "instruct_pairs"):
        for r in report.get(key) or []:
            name = r["pair"].replace("->", " → ")
            if "metrics" in r:
                layers = _layer_label(r["answer_layers"])
                m = r["metrics"]
                ans_list = r.get("test_distinct_answers") or []
                ans_str = f"{float(np.mean(ans_list)):.0f}" if ans_list else "–"
                lines.append(
                    f"| `{name}` | `{layers}` | {_cell(m['rescue'], bold=True)} | "
                    f"{_cell(m['control'])} | {_cell(m['noise'])} | {ans_str} |"
                )
            else:
                # Legacy schema-1 fallback
                layers = r["layers"].replace("->", "→")
                aho = r["aho"]
                lo, hi = aho["ci95"]
                lines.append(
                    f"| `{name}` | `{layers}` | **{aho['strict_rate']:.1%}** [{lo * 100:.1f}–{hi * 100:.1f}] | "
                    f"{aho['ctrl_rate']:.1%} | – | {r.get('aho_test_distinct_ans', '–')} |"
                )
    if n_seed > 1:
        spread = (
            f"Mean ± sample SD (percentage points) across {n_seed} answer-held-out seeds "
            f"({', '.join(str(s) for s in seeds)}); layers selected per seed on each seed's answer-held-out validation split. "
        )
    else:
        spread = f"Single seed ({', '.join(str(s) for s in seeds)}); brackets are exact 95% Wilson intervals in percent. "
    lines += [
        "",
        spread
        + "Protocol: `split_by_answer(..., drop_shared_subjects=True)` — 0% answer overlap and 0% subject overlap between train, val, and test (strict prefix match; generated by `platos-key bench-answer-held-out`). "
        f"Dataset `{data['name']}` ({data['facts']:,} facts, SHA-256 `{data['sha256'][:12]}`). "
        f"platos-key {env.get('platos_key', '?')}, torch {env.get('torch', '?')}, transformers {env.get('transformers', '?')}, "
        f"{env.get('device', '?')}; generated {report['created'][:10]}.",
    ]
    return "\n".join(lines)


def _hazy_grid_note(report: dict[str, Any]) -> str:
    """Describe the layer grid a hazy-replication report searched, from its ``models`` block."""
    models = list(report.get("models", {}).values())
    if "adaptive" in str(report.get("protocol", {}).get("layer_selection", "")):
        return (
            "(adaptive: every layer from 10% to 90% of depth is a candidate for both roles; the search widens "
            "until the best cell has two worse layers on every side; screened cells listed in the JSON)"
        )
    if models and all("recipient_layers" in m for m in models):
        return "(donor layers to ~75% of depth, recipient layers to ~54%; listed per model in the JSON)"
    return "(8×8, ~18%–54% of depth)"


def render_hazy_replication_markdown(report: dict[str, Any]) -> str:
    """Render a 3-seed Hazy replication report with separate single-token (blog) and whole-subject (variant) columns."""
    env, data = report["environment"], report["dataset"]
    seeds = report.get("seeds") or [0]
    n_seed = len(seeds)
    pairs = report["hazy_replication_pairs"]

    def _fmt_layers(layer_list: list[list[int]]) -> str:
        return _layer_label(layer_list)

    lines = [
        "**Entity-Key Transfer — Subject-Held-Out** (0% subject overlap; layers selected per seed on single-token validation swaps)",
        "",
        "| Donor → Recipient | Val Layers (1-tok) | **Single-Token Transfer** *(blog)* | Single-Token Self-Swap | Single-Token Controls (`Rand`/`Shuf`) | **Whole-Subject Transfer** *(our variant)* | Whole-Subject Self-Swap | Whole-Subject Controls (`Rand`/`Shuf`) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in pairs:
        name = r["pair"].replace("->", " → ")
        layers = _fmt_layers(r["val_selected_layers"])
        s1 = r["subject_held_out"]["single_token"]
        sa = r["subject_held_out"]["whole_subject_variant"]
        c1 = f"{s1['random_rotation']['seed_mean']:.1%} / {s1['shuffled_fit']['seed_mean']:.1%}"
        ca = f"{sa['random_rotation']['seed_mean']:.1%} / {sa['shuffled_fit']['seed_mean']:.1%}"
        lines.append(
            f"| `{name}` | `{layers}` | {_cell(s1['transfer'], bold=True)} | {_cell(s1['self_swap'])} | {c1} | "
            f"{_cell(sa['transfer'], bold=True)} | {_cell(sa['self_swap'])} | {ca} |"
        )

    lines += [
        "",
        "**Entity-Key Transfer — Strict Answer-Held-Out** (0% answer & 0% subject overlap; unseen answers only)",
        "",
        "| Donor → Recipient | Unseen Ans / Seed | **Single-Token Transfer** *(blog)* | Single-Token Self-Swap | Single-Token Controls (`Rand`/`Shuf`/`Noise`) | **Whole-Subject Transfer** *(our variant)* | Whole-Subject Self-Swap | Whole-Subject Controls (`Rand`/`Shuf`/`Noise`) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in pairs:
        name = r["pair"].replace("->", " → ")
        a1 = r["answer_held_out"]["single_token"]
        aa = r["answer_held_out"]["whole_subject_variant"]
        ans_mean = float(np.mean(r["answer_held_out"]["distinct_test_answers_per_seed"]))
        c1 = f"{a1['random_rotation']['seed_mean']:.1%} / {a1['shuffled_fit']['seed_mean']:.1%} / {a1['matched_norm_noise']['seed_mean']:.1%}"
        ca = f"{aa['random_rotation']['seed_mean']:.1%} / {aa['shuffled_fit']['seed_mean']:.1%} / {aa['matched_norm_noise']['seed_mean']:.1%}"
        lines.append(
            f"| `{name}` | {ans_mean:.0f} | {_cell(a1['transfer'], bold=True)} | {_cell(a1['self_swap'])} | {c1} | "
            f"{_cell(aa['transfer'], bold=True)} | {_cell(aa['self_swap'])} | {ca} |"
        )

    lines += [
        "",
        "**Strict Qualified Dark Memories** (non-contains, non-MCQ misses; controls = `Rand` / `Shuf` / `Noise`)",
        "",
        "| Donor → Recipient | Qual `n` / Seed | **Single-Token Recovery** *(blog)* | Single-Token Controls | **Whole-Subject Recovery** *(our variant)* | Whole-Subject Controls |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in pairs:
        name = r["pair"].replace("->", " → ")
        dm = r["dark_memories"]
        d1 = dm["single_token"]
        da = dm["whole_subject_variant"]
        q_mean = float(np.mean(dm["qualified_n_per_seed"]))
        c1 = f"{d1['random_rotation']['seed_mean']:.1%} / {d1['shuffled_fit']['seed_mean']:.1%} / {d1['matched_norm_noise']['seed_mean']:.1%}"
        ca = f"{da['random_rotation']['seed_mean']:.1%} / {da['shuffled_fit']['seed_mean']:.1%} / {da['matched_norm_noise']['seed_mean']:.1%}"
        lines.append(
            f"| `{name}` | {q_mean:.0f} | {_cell(d1['rotated'], bold=True)} | {c1} | "
            f"{_cell(da['rotated'], bold=True)} | {ca} |"
        )

    lines += [
        "",
        f"Mean ± sample SD (percentage points) across {n_seed} seeds ({', '.join(str(s) for s in seeds)}). "
        "Protocol: clean CounterFact (`exclude_answer_in_subject=True`) + universal 3-shot completion prefix (3 prefix subjects/answers excluded from eval); "
        "layers selected per seed strictly on single-token (`patch_span=\"last\"`) validation swaps over a donor × recipient layer grid "
        + _hazy_grid_note(report)
        + ". "
        + (
            "Maps fitted on every norm-clean training-split fact, recalled or not (`--train-pool all_clean`); "
            if report.get("protocol", {}).get("train_pool", "both_recalled") == "all_clean"
            else "Maps fitted only on norm-clean training-split facts both models recall (`--train-pool both_recalled`); "
        )
        + "validation and test swaps use only facts both models recall. "
        "**Single-Token** matches Hazy Research's single hidden-state swap; **Whole-Subject** (`patch_span=\"all\"`) is our own variant overwriting every token of the subject span at the same layers. "
        f"Dataset `{data['name']}` ({data['clean_facts']:,} clean / {data['total_facts']:,} total facts, SHA-256 `{data['sha256'][:12]}`). "
        f"platos-key {env.get('platos_key', '?')}, torch {env.get('torch', '?')}, transformers {env.get('transformers', '?')}, "
        f"{env.get('device', '?')}; generated {report['created'][:10]}.",
    ]
    return "\n".join(lines)


def update_marked_block(text: str, name: str, body: str) -> str:
    """Replace what lies between ``<!-- bench:NAME:start -->`` and ``<!-- bench:NAME:end -->``."""
    start, end = f"<!-- bench:{name}:start -->", f"<!-- bench:{name}:end -->"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), flags=re.DOTALL)
    if not pattern.search(text):
        raise ValueError(f"Markers {start} ... {end} not found.")
    return pattern.sub(lambda _m: f"{start}\n{body}\n{end}", text, count=1)
