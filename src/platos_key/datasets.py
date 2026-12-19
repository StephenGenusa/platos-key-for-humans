"""Factual datasets, subject-level splitting, swap-partner sampling, and recall scoring."""

from __future__ import annotations

import collections
import hashlib
import csv
import json
import re
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

SplitName = Literal["train", "val", "test"]

COUNTERFACT_URL = "https://rome.baulab.info/data/dsets/counterfact.json"
COUNTERFACT_SHA256 = "d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f"

DEFAULT_COMPLETION_PREFIX = (
    "The capital city of Spain is Madrid.\n"
    "The official language of Brazil is Portuguese.\n"
    "Mount Fuji is located in Japan.\n"
)
DEFAULT_COMPLETION_EXCLUDED_SUBJECTS = frozenset({"spain", "brazil", "mount fuji"})
DEFAULT_COMPLETION_EXCLUDED_ANSWERS = frozenset({"madrid", "portuguese", "japan"})


@dataclass(frozen=True)
class Fact:
    """Single factual (subject, relation, prompt, answer) record."""

    fact_id: int
    relation: str
    subject: str
    prompt: str
    answer: str
    is_eval: bool = True
    paraphrases: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()  # other accepted answers besides ``answer``
    popularity: float | None = None  # optional subject popularity (e.g. page views) for slicing results


MatchMode = Literal["prefix", "contains", "first_clause"]


def matches_answer(
    generated_text: str,
    answer: str,
    *,
    match_mode: MatchMode = "prefix",
) -> bool:
    """Word-boundary, case-insensitive match for factual recall.

    - ``match_mode="first_clause"`` (lenient scoring for base models):
      ``answer`` may appear anywhere in the first clause of ``generated_text``
      (up to the first ``. , ; : ( )`` or newline), so ``"the French language"``
      and ``"polymer chemistry. He"`` match ``"French"`` and ``"chemistry"``,
      while ``"Catalan, and Spanish"`` does not match ``"Spanish"``.

    - ``match_mode="prefix"`` (default, base models): after stripping leading
      whitespace, ``generated_text`` must start with ``answer`` followed by a
      non-alphanumeric boundary.
    - ``match_mode="contains"`` (instruction-tuned / chat models): ``answer``
      may appear anywhere in ``generated_text`` bounded by non-word characters
      (e.g., ``"The capital of France is Paris."`` matches ``"Paris"``).
    """
    t = generated_text.lstrip()
    a = answer.strip()
    if not a or len(t) < len(a):
        return False
    if match_mode == "first_clause":
        m = re.search(rf"(?<!\w){re.escape(a)}(?!\w)", t, flags=re.IGNORECASE)
        if m is None:
            return False
        # Require the match to begin before any clause boundary (preserves punctuated answers like "U.S." / "Washington, D.C.")
        return re.search(r"[.,;:()\n]", t[: m.start()]) is None
    if match_mode == "contains":
        return re.search(rf"(?<!\w){re.escape(a)}(?!\w)", t, flags=re.IGNORECASE) is not None
    if not t[: len(a)].lower() == a.lower():
        return False
    return len(t) == len(a) or not t[len(a)].isalnum()


def fact_matches(
    generated_text: str,
    fact: Fact,
    *,
    match_mode: MatchMode = "prefix",
) -> bool:
    """True if ``generated_text`` matches ``fact.answer`` or any of ``fact.aliases``."""
    return any(matches_answer(generated_text, a, match_mode=match_mode) for a in (fact.answer, *fact.aliases))


def answer_in_subject(fact: Fact) -> bool:
    """True if ``fact.answer`` (or any alias) appears inside ``fact.subject`` at word boundaries.

    Catches prompt-copyable facts such as ``subject="Toyota RAV4", answer="Toyota"``
    where recall can reflect surface copying from the prompt rather than weight lookup.
    """
    return any(
        matches_answer(fact.subject, a, match_mode="contains")
        for a in (fact.answer, *fact.aliases)
        if a.strip()
    )


def filter_answer_in_subject(facts: Sequence[Fact]) -> list[Fact]:
    """Return facts whose answer (and aliases) do not appear inside ``fact.subject``."""
    return [f for f in facts if not answer_in_subject(f)]


def is_mcq_collapse(generated_text: str) -> bool:
    """True if a base model collapsed into a fill-in-the-blank / multiple-choice template.

    Some base models (notably Qwen2.5-1.5B on bare zero-shot CounterFact cloze prompts)
    emit exam templates like ``"____\\nA. French\\nB."`` instead of completing the clause.
    """
    low = generated_text.lower()
    return ("____" in generated_text) or ("\na." in low) or ("\na)" in low) or ("which company?" in low)


def is_answer_settled(generated_text: str, answer: str) -> bool | None:
    """Return True/False if ``matches_answer`` is already decided, else None.

    Allows early stopping during greedy decoding without changing the final
    judgment. Returns ``None`` if trailing U+FFFD indicates an incomplete UTF-8
    codepoint or if more characters are needed to confirm the word boundary.
    """
    if "\ufffd" in generated_text:
        return None
    t = generated_text.lstrip()
    a = answer.strip()
    if not t:
        return None
    if len(t) <= len(a):
        if not a.lower().startswith(t.lower()):
            return False
        return None
    # len(t) > len(a): prefix and boundary character are both available
    return t[: len(a)].lower() == a.lower() and not t[len(a)].isalnum()


def load_counterfact(
    path: str | Path,
    *,
    max_mode_share: float = 0.15,
    exclude_answer_in_subject: bool = False,
) -> list[Fact]:
    """Load ROME's CounterFact dataset deduplicated by ``(relation_id, subject)``.

    Marks ``is_eval=True`` for relations whose most frequent answer covers at
    most ``max_mode_share`` of the relation (default 0.15, yielding 9,645 eval
    facts across 15 balanced relations out of 21,232 total facts across 34
    relations). All 34 relations remain available for training the rotation.
    Set ``exclude_answer_in_subject=True`` to drop prompt-copyable facts where
    the answer already appears in the subject string (e.g. ``Toyota RAV4 -> Toyota``).
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    by_rel: dict[str, dict[str, tuple[str, str, tuple[str, ...]]]] = collections.defaultdict(dict)

    for rec in raw:
        rr = rec["requested_rewrite"]
        rid = str(rr["relation_id"])
        subj = str(rr["subject"])
        if subj in by_rel[rid]:
            continue
        prompt = str(rr["prompt"]).format(subj)
        answer = str(rr["target_true"]["str"])
        paras = tuple(str(p) for p in rec.get("paraphrase_prompts", ()) if subj in str(p))
        by_rel[rid][subj] = (prompt, answer, paras)

    facts: list[Fact] = []
    fid = 0
    for rid in sorted(by_rel):
        entries = by_rel[rid]
        counts = collections.Counter(ans for _, ans, _ in entries.values())
        top_count = counts.most_common(1)[0][1]
        is_eval = (top_count / len(entries)) <= max_mode_share
        for subj in sorted(entries):
            prompt, answer, paras = entries[subj]
            fact = Fact(
                fact_id=fid,
                relation=rid,
                subject=subj,
                prompt=prompt,
                answer=answer,
                is_eval=is_eval,
                paraphrases=paras,
            )
            if exclude_answer_in_subject and answer_in_subject(fact):
                continue
            facts.append(fact)
            fid += 1
    return facts


def save_facts_jsonl(facts: Sequence[Fact], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for fact in facts:
            row = asdict(fact)
            row["paraphrases"] = list(fact.paraphrases)
            row["aliases"] = list(fact.aliases)
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return p


def download_counterfact(
    dest: str | Path = "research/counterfact.json",
    *,
    url: str = COUNTERFACT_URL,
    expected_sha256: str | None = COUNTERFACT_SHA256,
    overwrite: bool = False,
) -> Path:
    """Download the ROME CounterFact JSON dataset (with SHA-256 verification).

    Skips downloading if ``dest`` already exists unless ``overwrite=True``.
    """
    out = Path(dest)
    if out.exists() and not overwrite:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    hasher = hashlib.sha256()
    try:
        with urllib.request.urlopen(url) as resp, tmp.open("wb") as f:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)
                hasher.update(chunk)
        digest = hasher.hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {digest}"
            )
        tmp.replace(out)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return out


def ensure_facts(
    path: str | Path,
    *,
    download: bool = False,
    max_mode_share: float = 0.15,
    limit: int | None = None,
    url: str = COUNTERFACT_URL,
    expected_sha256: str | None = COUNTERFACT_SHA256,
) -> list[Fact]:
    """Load facts from ``.jsonl`` or CounterFact ``.json``, optionally auto-downloading if missing."""
    p = Path(path)
    if not p.exists():
        if download:
            if p.suffix == ".jsonl":
                cf_json = p.with_suffix(".json")
                download_counterfact(cf_json, url=url, expected_sha256=expected_sha256)
                facts = load_counterfact(cf_json, max_mode_share=max_mode_share)
                save_facts_jsonl(facts, p)
                return facts[:limit] if limit is not None else facts
            download_counterfact(p, url=url, expected_sha256=expected_sha256)
        else:
            raise FileNotFoundError(
                f"Facts file not found: {p}. Re-run with --download-facts "
                f"(or call platos_key.download_counterfact({str(p)!r})) to fetch CounterFact automatically."
            )
    facts = load_facts_jsonl(p) if p.suffix == ".jsonl" else load_counterfact(p, max_mode_share=max_mode_share)
    return facts[:limit] if limit is not None else facts


def load_facts_jsonl(path: str | Path) -> list[Fact]:
    facts: list[Fact] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            subj = str(row["subject"])
            raw_paras = row.get("paraphrases", ())
            raw_aliases = row.get("aliases", ())
            if isinstance(raw_aliases, str):
                raw_aliases = (raw_aliases,) if raw_aliases.strip() else ()
            facts.append(
                Fact(
                    fact_id=int(row.get("fact_id", idx)),
                    relation=str(row["relation"]),
                    subject=subj,
                    prompt=str(row["prompt"]),
                    answer=str(row["answer"]),
                    is_eval=bool(row.get("is_eval", row.get("eval", True))),
                    paraphrases=tuple(str(p) for p in raw_paras if subj in str(p)),
                    aliases=tuple(str(a) for a in raw_aliases),
                    popularity=None if row.get("popularity") is None else float(row["popularity"]),
                )
            )
    return facts


def load_popqa(
    path: str | Path,
    *,
    prompt_template: str = "Q: {question}\nA:",
    exclude_answer_in_subject: bool = False,
) -> list[Fact]:
    """Load PopQA's ``test.tsv`` (``akariasai/PopQA``) as facts with answer aliases and subject popularity.

    ``answer`` is the canonical object, ``aliases`` the other ``possible_answers``
    and ``popularity`` the subject's monthly Wikipedia page views (``s_pop``).
    Rows whose subject string does not occur in the question are dropped,
    because the subject token could not be located.
    """
    facts: list[Fact] = []
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            subj, question = row["subj"], row["question"]
            if subj not in question:
                continue
            possible = [str(a) for a in json.loads(row["possible_answers"]) if str(a).strip()]
            answer = (row.get("obj") or "").strip() or (possible[0] if possible else "")
            if not answer:
                continue
            fact = Fact(
                fact_id=len(facts),
                relation=row["prop"],
                subject=subj,
                prompt=prompt_template.format(question=question),
                answer=answer,
                aliases=tuple(a for a in possible if a != answer),
                popularity=float(row["s_pop"]),
            )
            if exclude_answer_in_subject and answer_in_subject(fact):
                continue
            facts.append(fact)
    return facts


def split_by_subject(
    facts: Sequence[Fact],
    *,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    seed: int = 0,
) -> list[SplitName]:
    """Deterministic subject-level train/val/test split (zero subject leakage)."""
    if not (0.0 < train_frac < 1.0 and 0.0 <= val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError(f"Invalid split fractions: train={train_frac}, val={val_frac}")

    subjects = sorted({f.subject for f in facts})
    order = np.random.default_rng(seed).permutation(len(subjects))
    n_train = int(train_frac * len(subjects))
    n_val = int((train_frac + val_frac) * len(subjects))

    subject_split: dict[str, SplitName] = {}
    for rank, s_idx in enumerate(order):
        if rank < n_train:
            subject_split[subjects[s_idx]] = "train"
        elif rank < n_val:
            subject_split[subjects[s_idx]] = "val"
        else:
            subject_split[subjects[s_idx]] = "test"

    return [subject_split[f.subject] for f in facts]


def split_by_answer(
    facts: Sequence[Fact],
    *,
    train_frac: float = 0.7,
    val_frac: float = 0.0,
    seed: int = 0,
    drop_shared_subjects: bool = True,
) -> list[str]:
    """Deterministic answer-level split (zero answer overlap between train and val/test).

    Unique normalized answers (lowercased, whitespace-collapsed) are partitioned
    into ``"train"``, ``"val"`` (optional), and ``"test"``. When
    ``drop_shared_subjects=True`` (default), any ``"val"`` or ``"test"`` fact whose
    normalized subject also appears in a ``"train"`` fact is labeled ``"dropped"``
    so there is neither answer leakage nor subject leakage.
    """
    if not (0.0 < train_frac < 1.0 and 0.0 <= val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError(f"Invalid split fractions: train={train_frac}, val={val_frac}")

    def _norm(s: str) -> str:
        return " ".join(s.lower().strip().split())

    answers = sorted({_norm(f.answer) for f in facts})
    order = np.random.default_rng(seed).permutation(len(answers))
    n_train = int(round(train_frac * len(answers)))
    n_val = int(round((train_frac + val_frac) * len(answers)))

    ans_split: dict[str, str] = {}
    for rank, a_idx in enumerate(order):
        if rank < n_train:
            ans_split[answers[int(a_idx)]] = "train"
        elif rank < n_val:
            ans_split[answers[int(a_idx)]] = "val"
        else:
            ans_split[answers[int(a_idx)]] = "test"

    raw = [ans_split[_norm(f.answer)] for f in facts]
    if not drop_shared_subjects:
        return raw

    train_subjects = {_norm(f.subject) for f, sp in zip(facts, raw) if sp == "train"}
    after_train = [
        "dropped" if (sp != "train" and _norm(f.subject) in train_subjects) else sp
        for f, sp in zip(facts, raw)
    ]
    val_subjects = {_norm(f.subject) for f, sp in zip(facts, after_train) if sp == "val"}
    return [
        "dropped" if (sp == "test" and _norm(f.subject) in val_subjects) else sp
        for f, sp in zip(facts, after_train)
    ]


def sample_swap_partners(
    facts: Sequence[Fact],
    indices: Sequence[int],
    first_token_ids: Sequence[int],
    *,
    cap: int,
    seed: int = 1,
) -> list[tuple[int, int]]:
    """Sample ``(donor_fact_idx, recipient_fact_idx)`` swap pairs.

    For each donor fact ``i``, selects a same-relation partner ``j`` from
    ``indices`` with:
      1. Different subject (``subject_j != subject_i``)
      2. Different answer (case-insensitive)
      3. Different first answer token in the recipient's tokenizer
         (prevents shared-prefix control inflation, e.g., "United States" vs
         "United Kingdom").
    """
    rng = np.random.default_rng(seed)
    by_rel: dict[str, list[int]] = collections.defaultdict(list)
    for j in indices:
        by_rel[facts[j].relation].append(j)

    pairs: list[tuple[int, int]] = []
    idx_list = list(indices)
    for pos in rng.permutation(len(idx_list)):
        i = idx_list[int(pos)]
        fi = facts[i]
        candidates = [
            j
            for j in by_rel[fi.relation]
            if facts[j].subject != fi.subject
            and facts[j].answer.lower() != fi.answer.lower()
            and first_token_ids[j] != first_token_ids[i]
        ]
        if candidates:
            chosen = candidates[int(rng.integers(len(candidates)))]
            pairs.append((i, chosen))
            if len(pairs) >= cap:
                break
    return pairs


def build_few_shot_prompt(
    target: Fact,
    pool: Sequence[Fact],
    *,
    num_shots: int = 3,
    seed: int = 0,
) -> str:
    """Build an in-context ``num_shots`` prompt from same-relation facts (Dark Memory Check 1)."""
    same_rel = [
        f
        for f in pool
        if f.relation == target.relation
        and f.subject != target.subject
        and f.answer.lower() != target.answer.lower()
    ]
    if not same_rel:
        return target.prompt
    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(len(same_rel), size=min(num_shots, len(same_rel)), replace=False)
    lines = [f"{same_rel[int(k)].prompt} {same_rel[int(k)].answer}." for k in chosen_idx]
    lines.append(target.prompt)
    return "\n".join(lines)


def same_relation_candidates(
    facts: Sequence[Fact],
    target: Fact,
    *,
    max_candidates: int = 50,
    seed: int = 0,
) -> list[str]:
    """Return up to ``max_candidates`` distinct same-relation answers including ``target.answer``."""
    unique = sorted({f.answer for f in facts if f.relation == target.relation and f.answer != target.answer})
    rng = np.random.default_rng(seed)
    if len(unique) > max_candidates - 1:
        pick = rng.choice(len(unique), size=max_candidates - 1, replace=False)
        distractors = [unique[int(i)] for i in pick]
    else:
        distractors = unique
    return [target.answer] + distractors
