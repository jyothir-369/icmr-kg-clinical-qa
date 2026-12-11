"""Evaluation metrics (Phase F8, corrected).

Honesty rules enforced here:
- ``numeric_exact_match`` returns ``None`` ("not applicable") when an item has
  no numeric checks. It must never return 1.0 for an empty check list;
  aggregators average only over applicable items and report the denominator.
- ``citation_precision``/``recall`` use the gold (doc, page) set. When there
  are no gold citations (refusal items) precision/recall are ``None``; a
  system that cites anything on a refusal item is caught by refusal accuracy
  and by ``false_citation`` counting in the runner, not by inflating P/R.
- Correctness is substring recall over ``required_facts`` (normalised:
  lowercased, whitespace-collapsed, beta->beta etc. via the same normaliser
  used for PDF verification). It is *not* an LLM judge; when no live LLM is
  configured the runner labels it ``correctness_substring``.
- Bootstrap CIs use a fixed-seed RNG so reports are reproducible.
"""

import random
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

_BETA = {"β": "beta", "ß": "ss"}


def _norm(text: str) -> str:
    t = unicodedata.normalize("NFKC", str(text))
    for k, v in _BETA.items():
        t = t.replace(k, v)
    t = t.replace("ﬂ", "fl").replace("ﬁ", "fi").replace("ﬀ", "ff")
    t = t.replace("–", "-").replace("—", "-")
    t = t.lower()
    t = re.sub(r"\s+", " ", t)
    return t.strip(" .")


def compute_correctness(answer: str, reference: str, required_facts: List[str]) -> float:
    """Fraction of required facts present (normalised substring) in answer.

    Falls back to reference-answer token overlap only when the gold item has
    no required_facts (legacy rows); refusal items are scored by refusal
    accuracy, not correctness, in the runner.
    """
    if required_facts:
        ans = _norm(answer)
        matched = sum(1 for f in required_facts if _norm(f) in ans)
        return matched / len(required_facts)
    if not reference:
        return 0.0
    ans_tokens = set(_norm(answer).split())
    ref_tokens = {w for w in _norm(reference).split() if len(w) > 2}
    if not ref_tokens:
        return 0.0
    return len(ans_tokens & ref_tokens) / len(ref_tokens)


def compute_numeric_exact_match(answer: str, numeric_checks: List[str]) -> Optional[float]:
    """Exact (normalised) substring match per numeric check.

    Returns None when there are no checks (not applicable) — callers must
    exclude None from averages and report how many items were applicable.
    """
    if not numeric_checks:
        return None
    ans = _norm(answer)
    matched = sum(1 for nc in numeric_checks if _norm(nc) in ans)
    return matched / len(numeric_checks)


def _cite_key(c: Dict[str, Any]) -> Tuple[str, int]:
    doc = _norm(str(c.get("doc", "")))
    # gold docs are bare ids ("nephrology"); system citations may carry the
    # workflow as doc on some paths — normalise by keeping doc token only.
    return (doc, int(c.get("page", 0) or 0))


def compute_citation_precision_recall(
    citations: List[Dict[str, Any]], gold_citations: List[Dict[str, Any]]
) -> Tuple[Optional[float], Optional[float]]:
    """Precision/recall over (doc, page) sets. (None, None) if no gold cites."""
    if not gold_citations:
        return (None, None)
    gold_set = {_cite_key(g) for g in gold_citations}
    cited_set = {_cite_key(c) for c in citations}
    if not cited_set:
        return (0.0, 0.0)
    inter = gold_set & cited_set
    return (len(inter) / len(cited_set), len(inter) / len(gold_set))


def compute_context_precision_recall(
    contexts: List[str], gold_citations: List[Dict[str, Any]], page_texts: Dict[Tuple[str, int], str]
) -> Tuple[Optional[float], Optional[float]]:
    """Context P/R: a retrieved context is 'relevant' if its normalised text
    appears on a gold page. Precision = relevant / returned; recall =
    gold pages covered / gold pages. None when no gold citations."""
    if not gold_citations:
        return (None, None)
    gold_pages = {(_norm(str(g.get("doc", ""))), int(g.get("page", 0) or 0)) for g in gold_citations}
    gold_text = " ".join(page_texts.get(p, "") for p in gold_pages)
    if not contexts:
        return (0.0, 0.0)
    relevant = sum(1 for c in contexts if _norm(c)[:80] in gold_text or _norm(c) in gold_text)
    precision = relevant / len(contexts)
    covered = {p for p in gold_pages if page_texts.get(p) and _norm(contexts[0])[:40] in _norm(page_texts[p])}
    # recall approximated by fraction of gold pages that contain >=1 context
    hit_pages = 0
    for p in gold_pages:
        pt = _norm(page_texts.get(p, ""))
        if any(_norm(c)[:60] in pt for c in contexts if c):
            hit_pages += 1
    recall = hit_pages / len(gold_pages) if gold_pages else None
    _ = covered
    return (precision, recall)


def compute_refusal_accuracy(refused: bool, should_refuse: bool) -> float:
    return 1.0 if refused == should_refuse else 0.0


def bootstrap_confidence_interval(
    values: List[float], num_samples: int = 1000, seed: int = 20261211
) -> Tuple[float, float]:
    """Percentile bootstrap 95% CI of the mean, fixed seed (reproducible)."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(num_samples):
        sample = [rng.choice(values) for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    low = means[int(0.025 * num_samples)]
    high = means[min(num_samples - 1, int(0.975 * num_samples))]
    return (round(low, 3), round(high, 3))


def mean_skip_none(values: List[Optional[float]]) -> Tuple[float, int]:
    """Mean over non-None values plus the applicable count (denominator)."""
    vals = [v for v in values if v is not None]
    if not vals:
        return (0.0, 0)
    return (sum(vals) / len(vals), len(vals))
