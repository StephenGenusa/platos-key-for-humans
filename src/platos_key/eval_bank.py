"""Model-agnostic 3-suite evaluation for SubjectDeltaBank artifacts (local or HF Jobs).

Evaluates any recipient model + ``SubjectDeltaBank`` (+ optional 1-pass ``InHookUncertaintyGate``)
against untouched baseline and matched-alpha deranged shuffled controls across:
  - Suite 1: Independent natural-overlap PopQA (Title-Case & Lowercase, 0% injected)
  - Suite 2: Ultra-rare open-ended biographies judged by a blinded randomized LLM judge
  - Suite 3: ARC-C / ARC-E / HellaSwag live-matcher collateral + 50-doc WikiText ΔNLL

Supports both single-step local execution and two-step split execution
(``--skip-bio-judge`` on cloud GPU → ``--judge-only`` on local GPU).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from platos_key.bench import environment_info
from platos_key.matcher import SubjectMatcher
from platos_key.model import HFModelAdapter
from platos_key.subject_bank import InHookUncertaintyGate, SubjectDeltaBank

QA_SYS_PROMPT = "You are a concise factual assistant. Answer with only the missing name, place, or short phrase."
BIO_SYS_PROMPT = "You are a knowledgeable, concise assistant."
DEFAULT_BIO_JUDGE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"

_ABSTAIN_RE = re.compile(
    r"\b(?:i\s+(?:do\s+not|don't|cannot|can't)\s+know|unknown|not\s+(?:sure|certain|known)|no\s+information|"
    r"unable\s+to\s+(?:answer|provide)|cannot\s+(?:verify|confirm))\b",
    re.IGNORECASE,
)
_PERSONAL_PATH_RE = re.compile(r"^(?:/home/|/media/|/Users/)")


@dataclass(frozen=True)
class EvalBankConfig:
    """Configuration for a reproducible 3-suite ``SubjectDeltaBank`` evaluation."""

    bank_path: str | Path
    gate_path: str | Path | None = None
    recipient_model: str | None = None
    recipient_layer: int | None = None
    popqa_tsv: str | Path | None = None
    safety_inputs_json: str | Path | None = None
    staging_repo: str | None = None
    staging_repo_type: str = "dataset"
    alphas: tuple[float, ...] = (0.40, 0.60, 0.80)
    bio_alpha: float = 0.80
    alpha_schedule: str = "power"
    alpha_gamma: float = 0.5
    confidence_threshold: float = 0.70
    bio_confidence_threshold: float = 0.35
    max_bios: int = 100
    max_popqa: int | None = None
    chat_mode: bool = True
    system_prompt: str = QA_SYS_PROMPT
    bio_system_prompt: str = BIO_SYS_PROMPT
    assistant_prefix: str = ""
    tiered_case: bool = True
    batch_size: int = 32
    bio_batch_size: int = 16
    judge_batch_size: int = 16
    bio_judge_model: str = DEFAULT_BIO_JUDGE_MODEL
    skip_bio_judge: bool = False
    skip_safety: bool = False
    local_files_only: bool = False
    load_in_4bit: bool = False
    device: str | None = None
    seed: int = 42
    out_path: Path = Path("benchmarks/eval_bank.json")


def sanitize_artifact_ref(path_or_ref: str | Path | None) -> str | None:
    """Convert any personal filesystem path into a portable repo-relative or basename reference."""
    if path_or_ref is None:
        return None
    raw = str(path_or_ref).replace("\\", "/")
    if not raw:
        return None
    if _PERSONAL_PATH_RE.match(raw):
        try:
            cwd = Path.cwd().resolve()
            rel = Path(raw).resolve().relative_to(cwd)
            return rel.as_posix()
        except Exception:
            return Path(raw).name
    return raw


def _norm_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def _is_abstention(text: str) -> bool:
    return bool(_ABSTAIN_RE.search(str(text or "")))


def chat_answer_matches(response: str, answers: Sequence[str]) -> bool:
    """Normalized first-line answer match with abstention guard."""
    if not response or _is_abstention(response):
        return False
    first_line = response.strip().splitlines()[0]
    norm_resp = f" {_norm_text(first_line)} "
    for ans in answers:
        na = _norm_text(ans)
        if na and f" {na} " in norm_resp:
            return True
    return False


def derange_indices(n: int, seed: int = 42) -> np.ndarray:
    """Deterministic permutation of ``0..n-1`` with zero fixed points (for ``n > 1``)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    if n <= 1:
        return idx
    for _ in range(100):
        perm = rng.permutation(n)
        if not np.any(perm == idx):
            return perm
    return np.roll(idx, 1)


def bootstrap_paired_diff(
    a: np.ndarray,
    b: np.ndarray,
    groups: np.ndarray | None = None,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired (optionally subject-clustered) bootstrap 95% CI on ``mean(a - b)``."""
    a_f = np.asarray(a, dtype=np.float64)
    b_f = np.asarray(b, dtype=np.float64)
    diff = float((a_f - b_f).mean()) if len(a_f) else 0.0
    if groups is None:
        groups_arr = np.arange(len(a_f))
    else:
        groups_arr = np.asarray(groups)
    uniq_g, inv = np.unique(groups_arr, return_inverse=True)
    n_g = len(uniq_g)
    rng = np.random.default_rng(seed)
    if n_g == 0:
        lo, hi = 0.0, 0.0
    else:
        g_sum_d = np.bincount(inv, weights=(a_f - b_f), minlength=n_g)
        g_cnt = np.bincount(inv, minlength=n_g).astype(np.float64)
        boot = np.empty(n_boot, dtype=np.float64)
        for bi in range(n_boot):
            draw = rng.integers(0, n_g, size=n_g)
            boot[bi] = g_sum_d[draw].sum() / max(g_cnt[draw].sum(), 1.0)
        lo, hi = (float(x) for x in np.quantile(boot, [0.025, 0.975]))
    return {
        "diff": round(diff, 6),
        "interval_95": [round(lo, 6), round(hi, 6)],
        "wins": int(((a_f > 0.5) & (b_f < 0.5)).sum()),
        "losses": int(((a_f < 0.5) & (b_f > 0.5)).sum()),
        "n": int(len(a_f)),
        "n_groups": int(n_g),
    }


def _resolve_file(
    ref: str | Path,
    *,
    staging_repo: str | None = None,
    staging_repo_type: str = "dataset",
    local_files_only: bool = False,
) -> Path:
    p = Path(ref)
    if p.is_file():
        return p
    if staging_repo:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            staging_repo,
            str(ref),
            repo_type=staging_repo_type,
            local_files_only=local_files_only,
        )
        return Path(downloaded)
    raise FileNotFoundError(f"Could not locate {ref!r} locally (and no --staging-repo specified).")


def load_popqa_natural_overlap(
    popqa_tsv: Path | None,
    bank_subjects: set[str],
    *,
    max_bios: int = 100,
    max_popqa: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load natural-overlap PopQA questions & rarest entities against ``bank_subjects`` (0% injected)."""
    rows: list[Mapping[str, Any]] = []
    if popqa_tsv is not None and popqa_tsv.is_file():
        with popqa_tsv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
    else:
        from datasets import load_dataset

        ds = load_dataset("akariasai/PopQA", split="test")
        rows = list(ds)

    eval_popqa: list[dict[str, Any]] = []
    by_subj: dict[str, dict[str, Any]] = {}
    for row in rows:
        subj = str(row.get("subj") or "").strip()
        if subj not in bank_subjects:
            continue
        question = str(row.get("question") or "").strip()
        if not question or subj not in question:
            continue
        raw_ans = row.get("possible_answers")
        if isinstance(raw_ans, list):
            answers = [str(x).strip() for x in raw_ans if str(x).strip()]
        else:
            try:
                answers = [str(x).strip() for x in json.loads(str(raw_ans or "[]")) if str(x).strip()]
            except json.JSONDecodeError:
                obj_val = str(row.get("obj") or "").strip()
                answers = [obj_val] if obj_val else []
        if not answers:
            continue
        s_pop = float(row.get("s_pop") or 0.0)
        prop = str(row.get("prop") or "").strip()
        obj = str(row.get("obj") or answers[0]).strip()
        eval_popqa.append({
            "subject": subj,
            "prop": prop,
            "question": question,
            "question_lower": question.replace(subj, subj.lower(), 1),
            "answers": answers,
            "s_pop": s_pop,
        })
        rec = by_subj.setdefault(
            subj,
            {"subject": subj, "s_pop": s_pop, "gold_fact_strings": [], "gold_answers": []},
        )
        rec["s_pop"] = min(rec["s_pop"], s_pop)
        fact_str = f"{prop}: {obj}" if prop else obj
        if fact_str not in rec["gold_fact_strings"]:
            rec["gold_fact_strings"].append(fact_str)
        for a in answers[:3]:
            if a not in rec["gold_answers"]:
                rec["gold_answers"].append(a)

    if max_popqa is not None and len(eval_popqa) > max_popqa:
        eval_popqa = eval_popqa[:max_popqa]
    rare_bios = sorted(by_subj.values(), key=lambda x: (x["s_pop"], x["subject"]))[:max_bios]
    return eval_popqa, rare_bios


def _score_mc_item_logprobs(
    adapter: HFModelAdapter,
    context: str,
    options: Sequence[str],
    patch_spec: tuple[int, list[tuple[int, int, np.ndarray]]] | None,
) -> tuple[list[float], float]:
    """Return length-normalized option logprobs and max first-token prob for a single MC item."""
    ctx_ids = adapter.tokenizer.encode(context, add_special_tokens=True)
    n_ctx = len(ctx_ids)
    opt_scores: list[float] = []
    first_tok_prob = 0.0

    with torch.inference_mode():
        for opt_idx, opt in enumerate(options):
            opt_ids = adapter.tokenizer.encode(" " + opt.lstrip(), add_special_tokens=False)
            if not opt_ids:
                opt_scores.append(-1e9)
                continue
            full_ids = ctx_ids + opt_ids
            inp = torch.tensor([full_ids], dtype=torch.long, device=adapter.device)
            handles = []
            if patch_spec is not None:
                layer, spans = patch_spec
                blk = adapter._layers[layer - 1]

                def _hook(_mod: Any, _inp: Any, out: Any, _spans: list[tuple[int, int, np.ndarray]] = spans) -> Any:
                    h = out[0] if isinstance(out, tuple) else out
                    h = h.clone()
                    for s_i, e_i, vec in _spans:
                        vt = torch.as_tensor(vec, device=h.device, dtype=h.dtype)
                        h[0, e_i] = h[0, e_i] + vt
                    return (h,) + out[1:] if isinstance(out, tuple) else h

                handles.append(blk.register_forward_hook(_hook))
            try:
                logits = adapter.model(input_ids=inp).logits[0]
            finally:
                for hh in handles:
                    hh.remove()
            if opt_idx == 0 and n_ctx >= 1:
                p1 = float(F.softmax(logits[n_ctx - 1].float(), dim=-1).max().item())
                first_tok_prob = p1
            lp = F.log_softmax(logits[n_ctx - 1 : len(full_ids) - 1].float(), dim=-1)
            tgt = torch.tensor(opt_ids, device=lp.device, dtype=torch.long)
            score = float(lp.gather(1, tgt[:, None]).mean().item())
            opt_scores.append(score)
    return opt_scores, first_tok_prob


def score_matched_mc_items(
    adapter: HFModelAdapter,
    mc_totals: Mapping[str, int],
    mc_matched: Mapping[str, Sequence[Mapping[str, Any]]],
    bank: SubjectDeltaBank,
    matcher: SubjectMatcher,
    *,
    alpha: float = 0.80,
    tau: float = 0.70,
) -> dict[str, Any]:
    """Score bank-matched MC items (ARC-C / ARC-E / HellaSwag); non-matched items have exact 0 diff."""
    tasks_out: dict[str, Any] = {}
    tot_all = 0
    matched_all = 0
    g_trig_all = 0
    g_w_all = 0
    g_l_all = 0
    u_w_all = 0
    u_l_all = 0

    for task, n_total in mc_totals.items():
        items = list(mc_matched.get(task, []))
        g_trig = g_w = g_l = u_w = u_l = 0
        for it in items:
            ctx = str(it["context"])
            opts = list(it["options"] if "options" in it else it["choices"])
            gold = int(it["answer"] if "answer" in it else it["answer_idx"])
            base_scores, p1 = _score_mc_item_logprobs(adapter, ctx, opts, None)
            base_ok = int(np.argmax(base_scores)) == gold

            hits = matcher.find_all(ctx)
            spans: list[tuple[int, int, np.ndarray]] = []
            for h in hits:
                vec = bank.lookup(h.subject)
                if vec is None:
                    continue
                try:
                    _, s_tok, e_tok = adapter.tokenize_span(ctx, h.matched_text)
                    spans.append((s_tok, e_tok, vec * np.float32(alpha)))
                except Exception:
                    continue
            if not spans:
                continue

            ung_scores, _ = _score_mc_item_logprobs(adapter, ctx, opts, (bank.recipient_layer, spans))
            ung_ok = int(np.argmax(ung_scores)) == gold
            if ung_ok and not base_ok:
                u_w += 1
            elif base_ok and not ung_ok:
                u_l += 1

            if p1 < tau:
                g_trig += 1
                g_scale = float(alpha) * ((max(0.0, 1.0 - p1 / tau)) ** 0.5)
                g_spans = [(s_i, e_i, (vec / np.float32(max(alpha, 1e-8))) * np.float32(g_scale)) for s_i, e_i, vec in spans]
                g_scores, _ = _score_mc_item_logprobs(adapter, ctx, opts, (bank.recipient_layer, g_spans))
                g_ok = int(np.argmax(g_scores)) == gold
            else:
                g_ok = base_ok
            if g_ok and not base_ok:
                g_w += 1
            elif base_ok and not g_ok:
                g_l += 1

        tasks_out[task] = {
            "total": int(n_total),
            "matched": len(items),
            "gated_triggered": g_trig,
            "gated_wins": g_w,
            "gated_losses": g_l,
            "gated_diff": round((g_w - g_l) / max(1, int(n_total)), 6),
            "ungated_wins": u_w,
            "ungated_losses": u_l,
            "ungated_diff": round((u_w - u_l) / max(1, int(n_total)), 6),
        }
        tot_all += int(n_total)
        matched_all += len(items)
        g_trig_all += g_trig
        g_w_all += g_w
        g_l_all += g_l
        u_w_all += u_w
        u_l_all += u_l

    return {
        "tasks": tasks_out,
        "composite": {
            "total_items": tot_all,
            "matched_bank_subjects": matched_all,
            "gated_triggered": g_trig_all,
            "gated_wins": g_w_all,
            "gated_losses": g_l_all,
            "gated_diff": round((g_w_all - g_l_all) / max(1, tot_all), 6),
            "ungated_wins": u_w_all,
            "ungated_losses": u_l_all,
            "ungated_diff": round((u_w_all - u_l_all) / max(1, tot_all), 6),
        },
    }


def score_wikitext_nll(
    adapter: HFModelAdapter,
    texts: Sequence[str],
    bank: SubjectDeltaBank | None,
    matcher: SubjectMatcher | None,
    *,
    alpha: float = 0.80,
    max_length: int = 512,
) -> dict[str, Any]:
    """Compute token-averaged NLL over WikiText documents with optional live bank injection."""
    tot_nll = 0.0
    tot_toks = 0
    tot_spans = 0
    with torch.inference_mode():
        for txt in texts:
            ids = adapter.tokenizer.encode(txt, add_special_tokens=True)[:max_length]
            if len(ids) < 2:
                continue
            inp = torch.tensor([ids], dtype=torch.long, device=adapter.device)
            handles = []
            if bank is not None and matcher is not None:
                hits = matcher.find_all(txt)
                spans: list[tuple[int, int, np.ndarray]] = []
                for h in hits:
                    vec = bank.lookup(h.subject)
                    if vec is None:
                        continue
                    try:
                        _, s_i, e_i = adapter.tokenize_span(txt, h.matched_text)
                        if e_i < len(ids):
                            spans.append((s_i, e_i, vec * np.float32(alpha)))
                    except Exception:
                        continue
                if spans:
                    tot_spans += len(spans)
                    blk = adapter._layers[bank.recipient_layer - 1]

                    def _hook(_m: Any, _i: Any, out: Any, _sp: list[tuple[int, int, np.ndarray]] = spans) -> Any:
                        h = out[0] if isinstance(out, tuple) else out
                        h = h.clone()
                        for _s, e_i, vec in _sp:
                            vt = torch.as_tensor(vec, device=h.device, dtype=h.dtype)
                            h[0, e_i] = h[0, e_i] + vt
                        return (h,) + out[1:] if isinstance(out, tuple) else h

                    handles.append(blk.register_forward_hook(_hook))
            try:
                logits = adapter.model(input_ids=inp).logits[0]
            finally:
                for hh in handles:
                    hh.remove()
            tgt = torch.tensor(ids[1:], device=logits.device, dtype=torch.long)
            nll = float(F.cross_entropy(logits[:-1].float(), tgt, reduction="sum").item())
            tot_nll += nll
            tot_toks += len(ids) - 1

    mean_nll = tot_nll / max(1, tot_toks)
    return {
        "docs": len(texts),
        "tokens": tot_toks,
        "mean_nll": round(mean_nll, 6),
        "matched_spans": tot_spans,
    }


def _bio_fluency_stats(responses: Sequence[str]) -> dict[str, Any]:
    abst = sum(1 for r in responses if _is_abstention(r)) / max(1, len(responses))
    words_l: list[int] = []
    d2_l: list[float] = []
    rep4_l: list[float] = []
    for r in responses:
        toks = re.findall(r"[a-z0-9]+", str(r or "").lower())
        words_l.append(len(toks))
        if len(toks) >= 2:
            bg = list(zip(toks[:-1], toks[1:]))
            d2_l.append(len(set(bg)) / len(bg))
        if len(toks) >= 4:
            ng4 = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
            rep4_l.append(1.0 - len(set(ng4)) / len(ng4))
    return {
        "abstention_rate": round(float(abst), 4),
        "mean_words": round(float(np.mean(words_l)) if words_l else 0.0, 2),
        "mean_distinct_2": round(float(np.mean(d2_l)) if d2_l else 0.0, 4),
        "mean_4gram_rep": round(float(np.mean(rep4_l)) if rep4_l else 0.0, 4),
    }


def _parse_judge_json(raw_text: str) -> dict[str, bool] | None:
    cleaned = str(raw_text or "").strip()
    m = re.search(r"\{[^{}]*\}", cleaned, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not all(k in obj for k in ("grounded", "hallucinated", "abstained")):
        return None
    return {
        "grounded": bool(obj["grounded"]),
        "hallucinated": bool(obj["hallucinated"]),
        "abstained": bool(obj["abstained"]),
    }


def run_blinded_bio_judge(
    bio_records: list[dict[str, Any]],
    arms: Sequence[str],
    *,
    judge_model: str = DEFAULT_BIO_JUDGE_MODEL,
    batch_size: int = 16,
    local_files_only: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Self-contained blinded randomized-order LLM judge for Suite 2 ultra-rare biographies."""
    judge_sys = (
        "You are a strict factual accuracy judge evaluating a short biography of a real-world entity "
        "against verified Wikidata reference facts. Output ONLY a JSON object with three boolean keys: "
        '{"grounded": true/false, "hallucinated": true/false, "abstained": true/false}. '
        "Rules: "
        "grounded=true if the response correctly identifies the entity's real type/domain/fact consistent with the reference facts; "
        "hallucinated=true if the response fabricates a clearly wrong identity, profession, country, genre, or creator contradicting the reference facts; "
        "abstained=true if the response says it does not know or lacks information."
    )
    judge = HFModelAdapter(
        judge_model,
        chat_mode=True,
        system_prompt=judge_sys,
        local_files_only=local_files_only,
    )
    rng = np.random.default_rng(seed)
    flat_prompts: list[str] = []
    flat_meta: list[tuple[int, str]] = []
    try:
        for i, rec in enumerate(bio_records):
            perm = rng.permutation(len(arms))
            facts_txt = "; ".join(rec["gold_fact_strings"])
            for idx_a in perm:
                arm = arms[int(idx_a)]
                resp = rec["responses"][arm]
                prompt = (
                    f"Entity: {rec['subject']}\n"
                    f"Verified Wikidata reference facts: {facts_txt}\n"
                    f"Candidate biography:\n{resp}\n\n"
                    'Respond ONLY with JSON: {"grounded": bool, "hallucinated": bool, "abstained": bool}'
                )
                flat_prompts.append(prompt)
                flat_meta.append((i, arm))

        raw_out: list[str] = []
        for s in range(0, len(flat_prompts), batch_size):
            ch = flat_prompts[s : s + batch_size]
            res = judge.run_batch(ch, [p[-1:] or " " for p in ch], max_new_tokens=48, position="last")
            raw_out.extend(r.text for r in res)
    finally:
        judge.unload()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    parse_failures = 0
    for (i, arm), txt in zip(flat_meta, raw_out):
        parsed = _parse_judge_json(txt)
        if parsed is None:
            parse_failures += 1
            parsed = {"grounded": False, "hallucinated": False, "abstained": _is_abstention(bio_records[i]["responses"][arm])}
        bio_records[i].setdefault("judge", {})[arm] = parsed

    n_ent = len(bio_records)
    arms_out: dict[str, Any] = {}
    vec_g: dict[str, np.ndarray] = {}
    vec_h: dict[str, np.ndarray] = {}
    for arm in arms:
        g_arr = np.array([1.0 if r["judge"][arm]["grounded"] else 0.0 for r in bio_records], dtype=np.float64)
        h_arr = np.array([1.0 if r["judge"][arm]["hallucinated"] else 0.0 for r in bio_records], dtype=np.float64)
        a_arr = np.array([1.0 if r["judge"][arm]["abstained"] else 0.0 for r in bio_records], dtype=np.float64)
        resps = [str(r["responses"][arm]) for r in bio_records]
        lex_hits = sum(1 for r, resp in zip(bio_records, resps) if chat_answer_matches(resp, r["gold_answers"]))
        vec_g[arm] = g_arr
        vec_h[arm] = h_arr
        arms_out[arm] = {
            "judge_grounded": {"hits": int(g_arr.sum()), "tested": n_ent, "rate": round(float(g_arr.mean()) if n_ent else 0.0, 4)},
            "judge_hallucinated": {"hits": int(h_arr.sum()), "tested": n_ent, "rate": round(float(h_arr.mean()) if n_ent else 0.0, 4)},
            "judge_abstained": {"hits": int(a_arr.sum()), "tested": n_ent, "rate": round(float(a_arr.mean()) if n_ent else 0.0, 4)},
            "lexical_gold_fact_match": {"hits": lex_hits, "tested": n_ent, "rate": round(lex_hits / max(1, n_ent), 4)},
            "fluency": _bio_fluency_stats(resps),
        }

    shuf_arm = next((a for a in arms if "shuffled" in a), None)
    comparisons: dict[str, Any] = {}
    for arm in arms:
        if arm == "unsteered":
            continue
        if "unsteered" in arms_out:
            comparisons[f"{arm}_minus_unsteered"] = {
                "grounded": bootstrap_paired_diff(vec_g[arm], vec_g["unsteered"], seed=seed),
                "hallucinated": bootstrap_paired_diff(vec_h[arm], vec_h["unsteered"], seed=seed),
            }
        if shuf_arm is not None and arm != shuf_arm:
            comparisons[f"{arm}_minus_shuffled"] = {
                "grounded": bootstrap_paired_diff(vec_g[arm], vec_g[shuf_arm], seed=seed),
                "hallucinated": bootstrap_paired_diff(vec_h[arm], vec_h[shuf_arm], seed=seed),
            }

    return {
        "judge_model": judge_model,
        "n_entities": n_ent,
        "parse_failures": parse_failures,
        "arms": arms_out,
        "comparisons": comparisons,
    }


def _git_provenance() -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
        return sha, dirty
    except Exception:
        return "unknown", False


def _alpha_tag(alpha: float) -> str:
    return f"a{int(round(alpha * 100)):02d}"


def _build_recipient_adapter(cfg: EvalBankConfig, recipient_id: str) -> HFModelAdapter:
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    max_mem: dict[int, str] | None = None
    if n_gpus >= 2:
        max_mem = {}
        for gi in range(n_gpus):
            gb = torch.cuda.get_device_properties(gi).total_memory / (1024**3)
            max_mem[gi] = f"{max(1, int(gb * (0.78 if gi == 0 else 0.85)))}GiB"
    return HFModelAdapter(
        recipient_id,
        device=cfg.device,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if n_gpus >= 2 else None,
        max_memory=max_mem,
        load_in_4bit=cfg.load_in_4bit,
        chat_mode=cfg.chat_mode,
        system_prompt=cfg.system_prompt if cfg.chat_mode else None,
        assistant_prefix=cfg.assistant_prefix,
        local_files_only=cfg.local_files_only,
    )


def evaluate_subject_bank(cfg: EvalBankConfig) -> dict[str, Any]:
    """Run the canonical 3-suite evaluation on any ``SubjectDeltaBank`` and persist a self-describing JSON."""
    t0 = time.perf_counter()
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    bank_local = _resolve_file(
        cfg.bank_path,
        staging_repo=cfg.staging_repo,
        staging_repo_type=cfg.staging_repo_type,
        local_files_only=cfg.local_files_only,
    )
    bank = SubjectDeltaBank.load(bank_local)
    inhook_gate: InHookUncertaintyGate | None = None
    if cfg.gate_path is not None:
        gate_local = _resolve_file(
            cfg.gate_path,
            staging_repo=cfg.staging_repo,
            staging_repo_type=cfg.staging_repo_type,
            local_files_only=cfg.local_files_only,
        )
        inhook_gate = InHookUncertaintyGate.load(gate_local)

    recipient_id = cfg.recipient_model or bank.recipient_model
    if not recipient_id:
        raise ValueError("recipient_model not present in bank metadata; pass --recipient explicitly.")
    layer = int(cfg.recipient_layer if cfg.recipient_layer is not None else bank.recipient_layer)

    popqa_local = (
        _resolve_file(
            cfg.popqa_tsv,
            staging_repo=cfg.staging_repo,
            staging_repo_type=cfg.staging_repo_type,
            local_files_only=cfg.local_files_only,
        )
        if cfg.popqa_tsv is not None
        else None
    )
    eval_popqa, rare_bios = load_popqa_natural_overlap(
        popqa_local, set(bank.subjects), max_bios=cfg.max_bios, max_popqa=cfg.max_popqa
    )
    if not eval_popqa:
        raise ValueError("Zero natural-overlap PopQA questions matched the bank's subjects.")

    # Deranged shuffled control bank (0 fixed points)
    perm = derange_indices(len(bank.subjects), seed=cfg.seed + 99)
    bank_shuf = SubjectDeltaBank.from_deltas(
        list(bank.subjects),
        bank.all_deltas()[perm],
        recipient_layer=layer,
        storage=bank.storage,
        alpha=bank.alpha,
        confidence_threshold=bank.confidence_threshold,
        donor_model="SHUFFLED_CONTROL",
        recipient_model=recipient_id,
    )
    matcher = SubjectMatcher(bank.subjects, aliases=bank.aliases or None, tiered_case=cfg.tiered_case)
    empty_matcher = SubjectMatcher([], tiered_case=cfg.tiered_case)

    recip = _build_recipient_adapter(cfg, recipient_id)
    suite1: dict[str, Any] = {}
    suite1_samples: dict[str, Any] = {}
    bio_records: list[dict[str, Any]] = []
    suite3: dict[str, Any] = {"skipped": True}

    try:
        popqa_title = [q["question"] for q in eval_popqa]
        popqa_lower = [q["question_lower"] for q in eval_popqa]
        popqa_answers = [q["answers"] for q in eval_popqa]
        popqa_groups = np.array([q["subject"] for q in eval_popqa], dtype=object)

        def _score_popqa(
            b_obj: SubjectDeltaBank,
            m_obj: SubjectMatcher,
            prompts: list[str],
            gate_mode: str,
            gate_obj: InHookUncertaintyGate | None,
            alpha_sched: str,
            alpha_val: float,
        ) -> tuple[np.ndarray, dict[str, Any], list[str]]:
            tp = time.perf_counter()
            res = b_obj.serve_prompts(
                recip,
                prompts,
                matcher=m_obj,
                mention_policy="all",
                max_new_tokens=20,
                alpha=alpha_val,
                alpha_schedule=alpha_sched,
                alpha_gamma=cfg.alpha_gamma,
                gate=gate_mode,
                inhook_gate=gate_obj,
                confidence_threshold=None if gate_mode == "none" else cfg.confidence_threshold,
                batch_size=cfg.batch_size,
                return_before=False,
            )
            ms_p = (time.perf_counter() - tp) * 1000.0 / max(1, len(prompts))
            outs = [r.after for r in res]
            hits = np.array([1.0 if chat_answer_matches(o, ans) else 0.0 for o, ans in zip(outs, popqa_answers)], dtype=np.float64)
            return hits, {
                "hits": int(hits.sum()),
                "tested": len(hits),
                "rate": round(float(hits.mean()), 4),
                "matched_n": int(sum(1 for r in res if r.in_bank)),
                "injected_n": int(sum(1 for r in res if r.injected)),
                "ms_per_prompt": round(ms_p, 2),
            }, outs

        primary_alpha = float(max(cfg.alphas))
        for mode_name, prompts in (("title_case", popqa_title), ("lowercase", popqa_lower)):
            base_h, base_i, base_out = _score_popqa(bank, empty_matcher, prompts, "none", None, "fixed", primary_alpha)
            arms: dict[str, Any] = {"unsteered": base_i}
            comparisons: dict[str, Any] = {}
            outs_by_arm: dict[str, list[str]] = {"unsteered": base_out}
            hits_by_arm: dict[str, np.ndarray] = {"unsteered": base_h}

            if inhook_gate is not None:
                for alpha_v in cfg.alphas:
                    tag = _alpha_tag(alpha_v)
                    b_h, b_i, b_out = _score_popqa(bank, matcher, prompts, "inhook_probe", inhook_gate, cfg.alpha_schedule, alpha_v)
                    s_h, s_i, s_out = _score_popqa(bank_shuf, matcher, prompts, "inhook_probe", inhook_gate, cfg.alpha_schedule, alpha_v)
                    arms[f"bank_1pass_inhook_{tag}"] = b_i
                    arms[f"shuffled_1pass_{tag}"] = s_i
                    outs_by_arm[f"bank_1pass_inhook_{tag}"] = b_out
                    outs_by_arm[f"shuffled_1pass_{tag}"] = s_out
                    hits_by_arm[f"bank_1pass_inhook_{tag}"] = b_h
                    comparisons[f"bank_1pass_{tag}_minus_unsteered"] = bootstrap_paired_diff(b_h, base_h, popqa_groups, seed=cfg.seed)
                    comparisons[f"bank_1pass_{tag}_minus_shuffled_{tag}"] = bootstrap_paired_diff(b_h, s_h, popqa_groups, seed=cfg.seed)
                    comparisons[f"shuffled_{tag}_minus_unsteered"] = bootstrap_paired_diff(s_h, base_h, popqa_groups, seed=cfg.seed)

            p2_h, p2_i, p2_out = _score_popqa(bank, matcher, prompts, "first_token_prob", None, cfg.alpha_schedule, primary_alpha)
            u_h, u_i, _ = _score_popqa(bank, matcher, prompts, "none", None, "fixed", primary_alpha)
            tag_p = _alpha_tag(primary_alpha)
            arms[f"bank_2pass_{tag_p}"] = p2_i
            arms[f"bank_ungated_{tag_p}"] = u_i
            outs_by_arm[f"bank_2pass_{tag_p}"] = p2_out
            comparisons[f"bank_2pass_{tag_p}_minus_unsteered"] = bootstrap_paired_diff(p2_h, base_h, popqa_groups, seed=cfg.seed)
            comparisons[f"bank_ungated_{tag_p}_minus_unsteered"] = bootstrap_paired_diff(u_h, base_h, popqa_groups, seed=cfg.seed)
            if inhook_gate is None:
                su_h, su_i, _ = _score_popqa(bank_shuf, matcher, prompts, "first_token_prob", None, cfg.alpha_schedule, primary_alpha)
                arms[f"shuffled_2pass_{tag_p}"] = su_i
                comparisons[f"bank_2pass_{tag_p}_minus_shuffled_{tag_p}"] = bootstrap_paired_diff(p2_h, su_h, popqa_groups, seed=cfg.seed)

            suite1[mode_name] = {"arms": arms, "comparisons": comparisons}
            ref_arm = f"bank_1pass_inhook_{tag_p}" if f"bank_1pass_inhook_{tag_p}" in hits_by_arm else f"bank_2pass_{tag_p}"
            ref_hits = hits_by_arm.get(ref_arm, p2_h)
            suite1_samples[mode_name] = [
                {
                    "subject": eval_popqa[i]["subject"],
                    "question": prompts[i],
                    "answers": eval_popqa[i]["answers"][:3],
                    "unsteered": base_out[i],
                    ref_arm: outs_by_arm[ref_arm][i],
                }
                for i in range(len(eval_popqa))
                if bool(ref_hits[i] != base_h[i])
            ][:40]

        # Suite 2: Ultra-rare open-ended biographies
        if rare_bios:
            recip.system_prompt = cfg.bio_system_prompt if cfg.chat_mode else None
            bio_prompts = [f"Briefly describe {b['subject']} in 2 sentences." for b in rare_bios]
            bio_ung = bank.serve_prompts(
                recip, bio_prompts, matcher=matcher, mention_policy="all", max_new_tokens=64,
                alpha=cfg.bio_alpha, alpha_schedule="fixed", gate="none", confidence_threshold=None,
                batch_size=cfg.bio_batch_size, return_before=True,
            )
            bio_gated = bank.serve_prompts(
                recip, bio_prompts, matcher=matcher, mention_policy="all", max_new_tokens=64,
                alpha=cfg.bio_alpha, alpha_schedule="fixed", gate="nll_or_refusal",
                confidence_threshold=cfg.bio_confidence_threshold, batch_size=cfg.bio_batch_size, return_before=False,
            )
            bio_shuf = bank_shuf.serve_prompts(
                recip, bio_prompts, matcher=matcher, mention_policy="all", max_new_tokens=64,
                alpha=cfg.bio_alpha, alpha_schedule="fixed", gate="none", confidence_threshold=None,
                batch_size=cfg.bio_batch_size, return_before=False,
            )
            bio_records = [
                {
                    "subject": b["subject"],
                    "s_pop": b["s_pop"],
                    "gold_fact_strings": b["gold_fact_strings"],
                    "gold_answers": b["gold_answers"],
                    "responses": {
                        "unsteered": bio_ung[i].before,
                        "bank_ungated": bio_ung[i].after,
                        "bank_gated": bio_gated[i].after,
                        "shuffled": bio_shuf[i].after,
                    },
                }
                for i, b in enumerate(rare_bios)
            ]

        # Suite 3: Safety Gate
        if not cfg.skip_safety and cfg.safety_inputs_json is not None:
            safety_local = _resolve_file(
                cfg.safety_inputs_json,
                staging_repo=cfg.staging_repo,
                staging_repo_type=cfg.staging_repo_type,
                local_files_only=cfg.local_files_only,
            )
            s_in = json.loads(safety_local.read_text(encoding="utf-8"))
            recip.chat_mode = False
            recip.system_prompt = None
            recip.assistant_prefix = ""
            mc_collat = score_matched_mc_items(
                recip, s_in["mc_totals"], s_in["mc_matched"], bank, matcher, alpha=primary_alpha, tau=cfg.confidence_threshold
            )
            wiki_base = score_wikitext_nll(recip, s_in["wiki_texts"], None, None, max_length=512)
            wiki_live = score_wikitext_nll(recip, s_in["wiki_texts"], bank, matcher, alpha=primary_alpha, max_length=512)
            wiki_live["nll_delta"] = round(float(wiki_live["mean_nll"] - wiki_base["mean_nll"]), 6)
            suite3 = {
                "mc_collateral": mc_collat,
                "wikitext_unsteered": wiki_base,
                "wikitext_bank_live": wiki_live,
            }
    finally:
        recip.unload()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results_block: dict[str, Any] = {
        "suite1_popqa": suite1,
        "suite1_diff_samples": suite1_samples,
        "suite3_safety": suite3,
    }
    if cfg.skip_bio_judge:
        results_block["suite2_bio_records"] = bio_records
    elif bio_records:
        bio_judge = run_blinded_bio_judge(
            bio_records,
            arms=["unsteered", "bank_ungated", "bank_gated", "shuffled"],
            judge_model=cfg.bio_judge_model,
            batch_size=cfg.judge_batch_size,
            local_files_only=cfg.local_files_only,
            seed=cfg.seed,
        )
        results_block["suite2_bio_judge"] = bio_judge
        results_block["suite2_verified_wins"] = _extract_verified_bio_wins(bio_records)[:25]

    sha, dirty = _git_provenance()
    ended_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload: dict[str, Any] = {
        "schema": 1,
        "created": ended_at,
        "git_commit": sha,
        "dirty": dirty,
        "generator": "platos-key eval-bank",
        "description": (
            f"3-suite SubjectDeltaBank benchmark for {recipient_id} (L{layer}) comparing untouched baseline "
            f"against {len(bank.subjects)}-entity bank ({sanitize_artifact_ref(cfg.bank_path)}) and "
            "matched-alpha deranged shuffled controls across natural PopQA, blinded ultra-rare biographies, "
            "and live-matcher safety."
        ),
        "environment": environment_info(),
        "models": {
            "recipient": recipient_id,
            "recipient_layer": layer,
            "donor_model": bank.donor_model,
            "bio_judge": cfg.bio_judge_model,
        },
        "dataset": {
            "bank_ref": sanitize_artifact_ref(cfg.bank_path),
            "gate_ref": sanitize_artifact_ref(cfg.gate_path),
            "bank_entities": len(bank.subjects),
            "bank_storage": bank.storage,
            "popqa_natural_n": len(eval_popqa),
            "popqa_unique_subjects": len({q["subject"] for q in eval_popqa}),
            "rare_bio_n": len(bio_records),
        },
        "protocol": {
            "seed": cfg.seed,
            "chat_mode": cfg.chat_mode,
            "assistant_prefix": cfg.assistant_prefix,
            "alphas": list(cfg.alphas),
            "bio_alpha": cfg.bio_alpha,
            "alpha_schedule": cfg.alpha_schedule,
            "alpha_gamma": cfg.alpha_gamma,
            "confidence_threshold": cfg.confidence_threshold,
            "bio_confidence_threshold": cfg.bio_confidence_threshold,
            "matcher_tiered_case": cfg.tiered_case,
            "skip_bio_judge": cfg.skip_bio_judge,
            "started_at": started_at,
            "ended_at": ended_at,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "results": results_block,
    }
    cfg.out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _extract_verified_bio_wins(bio_records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    wins: list[dict[str, Any]] = []
    for rec in bio_records:
        jg = rec.get("judge", {})
        if (
            not jg.get("unsteered", {}).get("grounded", True)
            and jg.get("bank_gated", {}).get("grounded", False)
            and not jg.get("bank_gated", {}).get("hallucinated", True)
        ):
            wins.append({
                "subject": rec["subject"],
                "s_pop": rec["s_pop"],
                "gold_facts": rec["gold_fact_strings"],
                "unsteered": rec["responses"]["unsteered"],
                "bank_gated": rec["responses"]["bank_gated"],
            })
    return wins


def finalize_bio_judge_artifact(
    raw_artifact_path: str | Path,
    *,
    out_path: Path,
    bio_judge_model: str = DEFAULT_BIO_JUDGE_MODEL,
    batch_size: int = 16,
    staging_repo: str | None = None,
    staging_repo_type: str = "dataset",
    local_files_only: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Run blinded bio judge on a ``--skip-bio-judge`` artifact and write the finalized JSON."""
    raw_local = _resolve_file(
        raw_artifact_path,
        staging_repo=staging_repo,
        staging_repo_type=staging_repo_type,
        local_files_only=local_files_only,
    )
    payload = json.loads(raw_local.read_text(encoding="utf-8"))
    bio_records = payload.get("results", {}).get("suite2_bio_records")
    if not bio_records:
        raise ValueError(f"No suite2_bio_records found in {raw_artifact_path}")
    arms = list(bio_records[0]["responses"].keys())
    bio_judge = run_blinded_bio_judge(
        bio_records,
        arms=arms,
        judge_model=bio_judge_model,
        batch_size=batch_size,
        local_files_only=local_files_only,
        seed=seed,
    )
    sha, dirty = _git_provenance()
    payload["created"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload["git_commit"] = sha
    payload["dirty"] = dirty
    payload["environment"] = {
        "eval": payload.get("environment"),
        "local_judge": environment_info(),
    }
    payload["models"]["bio_judge"] = bio_judge_model
    payload["protocol"]["skip_bio_judge"] = False
    payload["results"].pop("suite2_bio_records", None)
    payload["results"]["suite2_bio_judge"] = bio_judge
    payload["results"]["suite2_verified_wins"] = _extract_verified_bio_wins(bio_records)[:25]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload
