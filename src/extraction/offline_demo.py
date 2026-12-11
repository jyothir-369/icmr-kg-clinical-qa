"""QUARANTINED offline demo extractor (G2/V1).

This module is a demo/historical baseline ONLY. It must never feed the
graph loader or any gate: main extraction has no --offline path, the
loader refuses non-llm:* modes, and gates ignore data/extracted_offline/.
Output (if run manually) goes to data/extracted_offline/.
"""

import re
from pathlib import Path
from typing import Any, Dict, List

from src.extraction.extractor import verify_grounding
from src.schema.models import FACT_CATEGORIES, Provenance

OFFLINE_OUTPUT_DIR = Path("data/extracted_offline")


_DOSE_RE = re.compile(
    r"(?P<drug>[A-Za-z][A-Za-z\-]{2,}(?:\s+[A-Za-z][A-Za-z\-]{2,}){0,2})\s+"
    r"(?P<val>\d+(?:\.\d+)?(?:\s*[-/]\s*\d+(?:\.\d+)?)?)\s*"
    r"(?P<unit>mg|mcg|µg|μg|g|ml|iu|l|mmol/l|%)\b",
    re.I,
)
_ROUTE_WORDS = ["orally", "oral", "intravenously", "iv", "inhaled", "subcutaneous", "intramuscular"]
_FREQ_RE = re.compile(
    r"\b(?:once daily|twice daily|thrice daily|three times daily|four times daily|BID|TID|OD|BD|QDS|every\s+\d+\s*hours?|daily|weekly)\b",
    re.I,
)
_DUR_RE = re.compile(r"\bfor\s+\d+\s*(?:days?|weeks?|months?)\b", re.I)
_INV_WORDS = (
    "creatinine",
    "x-ray",
    "xray",
    "radiogram",
    "ultrasound",
    "ecg",
    "culture",
    "sputum",
    "oximetry",
    "blood",
    "urine",
    "hba1c",
    "glucose",
    "electrolyte",
    "scan",
    "ct ",
    "mri",
)


def offline_verbatim(chunk: Dict[str, Any], doc_id: str) -> Dict[str, List[Dict[str, Any]]]:
    """Conservative offline fallback (explicit opt-in): every emitted value is a
    verbatim substring of the chunk; dose digits must appear in the quote."""
    text = chunk.get("text", "") or ""
    prov = Provenance(
        doc_id=doc_id,
        workflow_id=str(chunk.get("workflow_id", "default")),
        page=int(chunk.get("page", 1)),
        chunk_id=str(chunk.get("chunk_id", "")),
    ).model_dump()
    out: Dict[str, List[Dict[str, Any]]] = {c: [] for c in FACT_CATEGORIES}
    sec = chunk.get("section_type", "")
    _title = (chunk.get("section_title") or "").strip().upper()
    if sec == "general" and _title in (
        "SYMPTOMS",
        "SIGNS",
        "MANAGEMENT",
        "TREATMENT",
        "PRIMARY CARE",
        "TERTIARY CARE",
        "ASSESS",
    ):
        sec = {
            "SYMPTOMS": "when_to_suspect",
            "SIGNS": "clinical_examination",
            "MANAGEMENT": "treatment",
            "TREATMENT": "treatment",
        }.get(_title, "treatment")
    sentences = [s.strip(" •\t") for s in re.split(r"(?<=[.;])\s+|\n", text) if s.strip()]
    for s in sentences:
        if len(s) > 400:
            continue
        low = s.lower()
        if any(w in low for w in ("refer", "transfer", "higher centre", "higher center")):
            m = re.search(r"\bto\s+(?P<dest>[a-z][a-z \-]{3,50}?)(?:\s+if\b|\s+when\b|\s+for\b|,|\.|$)", low)
            dest = m.group("dest").strip() if m else ("higher centre" if "higher" in low else "specialist")
            out["referrals"].append(
                {
                    "trigger": s[:200],
                    "destination": dest,
                    "urgency": "urgent" if ("urgent" in low or "emergency" in low) else "routine",
                    "source_quote": s,
                    "provenance": prov,
                }
            )
        dm = _DOSE_RE.search(s)
        if dm:
            drug = dm.group("drug").strip(" •-,")
            # Trim leading verbs/articles so drug_name stays a plausible noun phrase in-quote.
            words = drug.split()
            while words and words[0].lower() in ("give", "administer", "start", "continue", "the", "a", "an"):
                words = words[1:]
            drug = " ".join(words) or drug
            tail = s[dm.end() :]
            route = next((w for w in _ROUTE_WORDS if w in low), None)
            fm = _FREQ_RE.search(tail) or _FREQ_RE.search(s)
            durm = _DUR_RE.search(s)
            out["dosings"].append(
                {
                    "drug_name": drug,
                    "dose_value": dm.group("val").replace(" ", ""),
                    "dose_unit": dm.group("unit"),
                    "route": route,
                    "frequency": fm.group(0) if fm else None,
                    "duration": durm.group(0) if durm else None,
                    "population": None,
                    "condition_ctx": None,
                    "raw_text": s,
                    "source_quote": s,
                    "provenance": prov,
                }
            )
            out["treatments"].append({"name": drug, "type": "drug", "source_quote": s, "provenance": prov})
        if sec in ("treatment", "general") and not dm:
            # Verbatim treatment mention: short bullet lines naming a therapy.
            tm = re.search(
                r"\b(give|administer|start|continue|with|need|requires?)\s+(?P<what>[A-Z][A-Za-z0-9 \-]{2,40})", s
            )
            if tm:
                what = tm.group("what").strip(" .")
                out["treatments"].append(
                    {
                        "name": what,
                        "type": "drug"
                        if any(w in low for w in ("injection", "tablet", "dose", "inhaled"))
                        else "supportive",
                        "source_quote": s,
                        "provenance": prov,
                    }
                )
        if sec in ("diagnosis_criteria", "definition"):
            cm = re.search(
                r"(?P<name>[A-Za-z][A-Za-z0-9 \-]{2,40}?)\s*(≥|<=|>=|>|<)\s*(?P<thr>\d+(?:\.\d+)?\s*[a-zA-Z%]{0,6})", s
            )
            if cm:
                out["criteria"].append(
                    {
                        "name": cm.group("name").strip(" •-,"),
                        "threshold": f"{cm.group(2)} {cm.group(3).strip()}",
                        "components": [],
                        "source_quote": s,
                        "provenance": prov,
                    }
                )
        if any(w in low for w in _INV_WORDS) and sec in ("investigations", "general", "diagnosis_criteria"):
            out["investigations"].append(
                {
                    "name": s[:80],
                    "type": "imaging" if ("x-ray" in low or "ultrasound" in low or "scan" in low) else "lab",
                    "when": None,
                    "source_quote": s,
                    "provenance": prov,
                }
            )
        if sec == "complications":
            for part in re.split(r",| and ", s):
                p = part.strip(" •")
                if 2 < len(p) <= 60:
                    out["complications"].append({"name": p, "source_quote": p, "provenance": prov})
    if sec in ("when_to_suspect", "clinical_examination"):
        for frag in re.split(r"•|\n|;|,", text):
            f = frag.strip(" •\t-")
            if 3 <= len(f) <= 45 and len(f.split()) <= 5 and f[:1].isalpha() and not _DOSE_RE.search(f):
                if any(w in f.lower() for w in _INV_WORDS):
                    continue
                cat = "signs" if sec == "clinical_examination" else "symptoms"
                out[cat].append(
                    {
                        "name": f,
                        **({"severity": None} if cat == "symptoms" else {}),
                        "source_quote": f,
                        "provenance": prov,
                    }
                )
    # Grounding filter (same check as LLM path) + light dedupe by name
    for cat in FACT_CATEGORIES:
        seen, kept = set(), []
        for item in out[cat]:
            key = (item.get("name") or item.get("drug_name") or item.get("destination") or "").lower()
            if key in seen:
                continue
            seen.add(key)
            if verify_grounding(item, text, doc_id, str(chunk.get("workflow_id", "default")), _log=False):
                kept.append(item)
        out[cat] = kept
    return out
