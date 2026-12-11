"""Verifier: every number+unit, every drug name, and every citation in the
answer must be supported by the retrieved evidence pack (facts+chunks).
Citations must match a retrieved (workflow|doc, page) exactly.
Optional LLM entailment check behind VERIFY_LLM_ENTAILMENT=1.
"""

import os
import re
from typing import Any, Dict, List

_UNIT = r"(?:mg/kg|mg|mcg|µg|g|ml|l|mmol/l|mmhg|%|units?|hours?|hrs?|days?|weeks?|minutes?|qid|bid|tid|od|×)"
_NUM_UNIT_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:/\s*\d+(?:\.\d+)?)?\s*" + _UNIT, re.I)
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_LEXICON_CACHE = {"drugs": None}


def drug_lexicon():
    """G4/V13: drug names from Drug nodes (cached; empty results NOT cached
    across processes, but a failed lookup is remembered in-process so the
    verifier never stalls on an unreachable DB)."""
    if _LEXICON_CACHE["drugs"] is not None:
        return _LEXICON_CACHE["drugs"]
    try:
        from src.graph.neo4j_client import Neo4jClient

        client = Neo4jClient(timeout=1.0)
        client.connect()
        client.driver.verify_connectivity()
        rows = client.execute_read("MATCH (d:Drug) RETURN d.name AS name")
        names = {str(r["name"]).lower() for r in rows if r.get("name")}
        if names:
            _LEXICON_CACHE["drugs"] = names
            return names
        _LEXICON_CACHE["drugs"] = set()  # DB reachable but no Drug nodes yet
    except Exception:
        _LEXICON_CACHE["drugs"] = set()  # in-process negative cache only
    return _LEXICON_CACHE["drugs"]


def _drug_pattern():
    """G4/V13: build drug pattern ONLY from Drug nodes; no hard-coded fallback.
    If the graph is unreachable or empty, return a pattern that matches nothing."""
    names = sorted(drug_lexicon(), key=len, reverse=True)
    if names:
        return re.compile(r"\b(" + "|".join(re.escape(n) for n in names) + r")\b", re.I)
    # G4/V13 fix: no hard-coded drug list; pattern matches nothing if graph unavailable
    return re.compile(r"(?!.*)", re.I)


def _norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[‐-―\-]", "-", s)
    s = re.sub(r"\s+", " ", s)
    s = s.replace(" ,", ",").replace(" .", ".")
    return s.strip()


def extract_numbers_units(text: str) -> List[str]:
    # strip citations first: page numbers in [WF, p. X] are not clinical numbers
    text = re.sub(r"\[[^\]]*\d[^\]]*\]", " ", text)
    out = [m.group(0).strip().lower() for m in _NUM_UNIT_RE.finditer(text)]
    seen_digits = {re.sub(r"[^\d.]", "", o) for o in out}
    for m in _NUM_RE.finditer(text):
        v = m.group(0)
        if v not in seen_digits:
            out.append(v)
    return out


def extract_citations(text: str) -> List[str]:
    return [m for m in re.findall(r"\[([^\]]+)\]", text) if any(c.isdigit() for c in m)]


def _num_supported(num_unit: str, quotes_norm: List[str]) -> bool:
    """G4/V13: (value, unit) must co-occur within ONE evidence quote.
    Quote-level matching stops a dose in quote A and a unit in quote B
    from jointly 'supporting' an invented combination."""
    nu = _norm(num_unit)
    if " " not in nu and not any(c.isalpha() for c in nu):
        return any(nu in q for q in quotes_norm)
    squashed = re.sub(r"[^a-z0-9.]", "", nu)
    return any(nu in q or squashed in re.sub(r"[^a-z0-9.]", "", q) for q in quotes_norm)


def verify_answer(answer: str, evidence_pack: Any) -> Dict[str, Any]:
    violations: List[str] = []
    facts = getattr(evidence_pack, "facts", []) or []
    chunks = getattr(evidence_pack, "chunks", []) or []
    citations = getattr(evidence_pack, "citations", []) or []

    quotes_norm = [_norm(f.get("quote", "")) for f in facts] + [_norm(c.get("text", "")) for c in chunks]
    ev_norm = " ".join(quotes_norm)

    # citations: exact (workflow-or-doc token, page) match
    for ac in extract_citations(answer):
        ac_norm = _norm(ac)
        m = re.search(r"p\.?\s*(\d+)", ac_norm)
        page = m.group(1) if m else None
        matched = False
        for rc in citations:
            wf = _norm(str(rc.get("workflow", "")))
            doc = _norm(str(rc.get("doc", "")))
            rpage = str(rc.get("page", ""))
            if (
                page is not None
                and rpage == page
                and (wf and wf in ac_norm or doc and doc in ac_norm or (not wf and not doc))
            ):
                matched = True
                break
            # citation form "[WORKFLOW, p. X]" -> workflow uppercased
            if page is not None and rpage == page and wf.upper() in ac.upper():
                matched = True
                break
        if not matched:
            violations.append(f"Citation [{ac}] does not match any retrieved evidence (doc/workflow, page).")

    for nu in extract_numbers_units(answer):
        # page numbers inside citations are not clinical numbers
        if re.fullmatch(r"p\.?\s*\d+", nu.lower()):
            continue
        if not _num_supported(nu, quotes_norm):
            violations.append(f"Numeric/dose term '{nu}' not supported by evidence.")

    answer_nocite = re.sub(r"\[[^\]]*\d[^\]]*\]", " ", answer)
    found_drugs = _drug_pattern().findall(answer_nocite)
    for drug in found_drugs:
        if _norm(drug) not in ev_norm:
            violations.append(f"Drug name '{drug}' not present in evidence.")
    # G4/V13: a dose claimed FOR a named drug must be supported by a quote
    # that names that same drug (stops cross-drug dose borrowing).
    if found_drugs:
        low = _norm(answer_nocite)
        for nu in extract_numbers_units(answer):
            if re.fullmatch(r"p\.?\s*\d+", nu.lower()):
                continue
            for drug in found_drugs:
                if _norm(drug) not in low:
                    continue
                dn = _norm(drug)
                if not any(dn in q and _num_supported(nu, [q]) for q in quotes_norm):
                    violations.append(f"Dose '{nu}' not supported for drug '{drug}' in a single quote.")


    # G5/W7: route words and strong clinical claims must be evidence-supported.
    _ROUTES = ("intravenous","orally","oral","intramuscular","subcutaneous",
               "nebulisation","nebulization","topical","rectal")
    low_ans = _norm(answer_nocite)
    for route in _ROUTES:
        if route in low_ans and route not in ev_norm:
            violations.append(f"Route '{route}' not supported by evidence.")
    for claim in ("cures","cure ","permanently","prevents all","guaranteed"):
        if claim in low_ans and claim not in ev_norm:
            violations.append(f"Unsupported clinical claim '{claim.strip()}' not in evidence.")
    # invented drug: alphabetic token immediately before a dose that is
    # absent from evidence (catches drugs outside the graph lexicon)
    for m in re.finditer(r"\b([A-Za-z][a-z]{4,})\s+\d+(?:\.\d+)?\s*(?:mg|g|ml|mcg|units?)\b", answer_nocite):
        w = _norm(m.group(1))
        if w not in ev_norm and w not in ("twice","daily","every","above","below"):
            violations.append(f"Drug-like name '{m.group(1)}' before dose not in evidence.")
    passed = not violations
    if passed and os.getenv("VERIFY_LLM_ENTAILMENT", "").lower() in ("1", "true", "yes"):
        try:
            from src.llm import complete_text
            from src.qa.prompts import ENTAILMENT_PROMPT

            ev = "\n".join(f.get("quote", "") for f in facts)
            verdict = (
                complete_text(
                    ENTAILMENT_PROMPT.format(evidence=ev, answer=answer),
                    "Answer SUPPORTED or NOT_SUPPORTED:",
                    temperature=0.0,
                )
                .strip()
                .upper()
            )
            if "NOT_SUPPORTED" in verdict:
                violations.append("LLM entailment check: answer not supported by evidence.")
                passed = False
        except Exception as e:
            # G4 fix: entailment is optional but errors are logged, never swallowed silently
            from src.config import logger
            logger.warning(f"LLM entailment check failed (optional): {e}")

    offline_debug = any(getattr(f, "get", lambda k, d=None: None)("offline_debug") for f in facts) or any(
        (c.get("offline_debug") if isinstance(c, dict) else False) for c in chunks
    )
    return {
        "passed": passed,
        "violations": violations,
        "regenerated": False,
        "fallback": False,
        "offline_debug": bool(offline_debug),
    }
