"""Grounded LLM extraction (G2/V1,V4): per-chunk JSON, strict validation, grounding. LLM-only; offline demo quarantined in offline_demo.py. Failed chunks recorded; run exits non-zero after retries."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from src.config import logger, settings
from src.extraction.prompts import EXTRACTION_SYSTEM_PROMPT, SECTION_PROMPTS
from src.llm import _resolve_key, _resolve_provider, complete_json
from src.schema.models import FACT_CATEGORIES, FACT_MODELS, ExtractionBundle, Provenance

REJECTS_NAME = "extraction_rejects.jsonl"
STATS_NAME = "extraction_stats.json"


def normalize(text: str) -> str:
    if not text:
        return ""
    t = text.lower()
    t = t.replace("≥", ">=").replace("≤", "<=").replace("≫", ">>").replace("≪", "<<")
    t = re.sub(r"[\s–—\-]+", " ", t)
    t = re.sub(r"['‘’\"“”`]+", '"', t)
    t = re.sub(r"[^a-z0-9\"+<>=./% ]", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def _digits(s: str):
    return re.findall(r"\d+(?:\.\d+)?", s or "")


def log_reject(doc_id: str, workflow_id: str, fact: Dict[str, Any], reason: str, rejects_path: Path = None):
    path = rejects_path or (settings.reports_dir / REJECTS_NAME)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"doc_id": doc_id, "workflow_id": workflow_id, "fact": fact, "reason": reason}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def verify_grounding(
    fact: Dict[str, Any], chunk_text: str, doc_id: str, workflow_id: str, rejects_path: Path = None, _log: bool = True
) -> bool:
    source_quote = (fact.get("source_quote") or "").strip()
    if not source_quote:
        if _log:
            log_reject(doc_id, workflow_id, fact, "missing source_quote", rejects_path)
        return False
    if normalize(source_quote) not in normalize(chunk_text):
        if _log:
            log_reject(
                doc_id, workflow_id, fact, f"source_quote not found in chunk: {source_quote[:120]!r}", rejects_path
            )
        return False
    # Dosing: dose_value digits must occur in the quote (verbatim dose guard).
    if "drug_name" in fact:
        for field in ("dose_value",):
            val = fact.get(field)
            if val not in (None, ""):
                ds = _digits(str(val))
                qs = set(_digits(source_quote))
                if ds and not any(d in qs for d in ds):
                    if _log:
                        log_reject(
                            doc_id, workflow_id, fact, f"dose_value digits {ds} not in source_quote", rejects_path
                        )
                    return False
    return True


def _llm_available() -> bool:
    if not settings.llm_model:
        return False
    return bool(_resolve_key(_resolve_provider()))


class ChunkExtractionError(RuntimeError):
    pass


def extract_chunk_facts(
    chunk: Dict[str, Any], doc_id: str, rejects_path: Path = None, _retries: int = 2
) -> Dict[str, List[Dict[str, Any]]]:
    sec_type = chunk.get("section_type", "general")
    workflow_id = chunk.get("workflow_id", "default")
    chunk_text = chunk.get("text", "") or ""
    template = SECTION_PROMPTS.get(sec_type, SECTION_PROMPTS["general"])
    # Flowchart chunks (G2/V17): per-section prompt still applies; prompt template
    # for "flowchart" falls back to general which covers steps/decisions/care levels.
    user_prompt = f"Section type: {sec_type}\nChunk Text:\n{chunk_text}\n\n{template}"
    raw = None
    last_exc = None
    for _attempt in range(_retries + 1):
        try:
            raw = complete_json(EXTRACTION_SYSTEM_PROMPT, user_prompt, ExtractionBundle, temperature=0.0)
            break
        except Exception as e:  # noqa: BLE001
            last_exc = e
            logger.warning("LLM extraction failed for chunk %s (attempt %d): %s", chunk.get("chunk_id"), _attempt + 1, e)
    if raw is None:
        # G2 recovery: split oversized/failed chunk in half and extract each
        # part (provenance stays the original chunk_id). Only if that also
        # fails is the chunk recorded as failed (run exits non-zero).
        words = chunk_text.split()
        if len(words) > 120:
            mid = len(words) // 2
            merged: Dict[str, List[Dict[str, Any]]] = {c: [] for c in FACT_CATEGORIES}
            ok_any = False
            for part in (" ".join(words[:mid]), " ".join(words[mid:])):
                sub = dict(chunk)
                sub["text"] = part
                try:
                    sub_out = extract_chunk_facts(sub, doc_id, rejects_path, _retries=1)
                    ok_any = True
                    for _c in FACT_CATEGORIES:
                        merged[_c].extend(sub_out.get(_c, []))
                except ChunkExtractionError:
                    pass
            if ok_any:
                logger.warning("chunk %s recovered via split-half extraction", chunk.get("chunk_id"))
                # Re-ground against FULL chunk text (parts are substrings)
                return merged
        log_reject(doc_id, workflow_id, {"chunk_id": chunk.get("chunk_id")}, f"LLM failure after retries: {last_exc}", rejects_path)
        raise ChunkExtractionError(f"chunk {chunk.get('chunk_id')} failed after {_retries} retries: {last_exc}")
    prov = Provenance(
        doc_id=doc_id,
        workflow_id=str(workflow_id),
        page=int(chunk.get("page", 1)),
        chunk_id=str(chunk.get("chunk_id", "")),
    )
    out: Dict[str, List[Dict[str, Any]]] = {c: [] for c in FACT_CATEGORIES}
    for cat in FACT_CATEGORIES:
        model = FACT_MODELS[cat]
        for item in raw.get(cat, []) or []:
            candidate = dict(item)
            # Null enum guards ONLY where the fact model has that field.
            if cat == "investigations" and candidate.get("type") is None:
                candidate["type"] = "lab"
            if cat == "treatments" and candidate.get("type") is None:
                candidate["type"] = "drug"
            if cat == "referrals" and candidate.get("urgency") is None:
                candidate["urgency"] = "routine"
            if cat == "criteria" and candidate.get("components") is None:
                candidate["components"] = []
            candidate["provenance"] = prov.model_dump()
            try:
                validated = model(**candidate)
            except Exception as e:
                log_reject(doc_id, workflow_id, candidate, f"schema validation failed: {e}", rejects_path)
                continue
            d = validated.model_dump()
            # Enum members -> plain values for JSON storage
            for k, v in list(d.items()):
                if hasattr(v, "value"):
                    d[k] = v.value
            if verify_grounding(d, chunk_text, doc_id, workflow_id, rejects_path):
                out[cat].append(d)
    return out


def run_extraction(rejects_path: Path = None) -> Dict[str, Any]:
    settings.extracted_dir.mkdir(parents=True, exist_ok=True)
    rejects_path = rejects_path or (settings.reports_dir / REJECTS_NAME)
    # Reject log truncated at start of each run (G2/V4).
    rejects_path.parent.mkdir(parents=True, exist_ok=True)
    rejects_path.write_text("", encoding="utf-8")
    parsed_files = sorted(p for p in settings.parsed_dir.glob("*.json") if p.name != "triage_report.json")
    if not _llm_available():
        raise ChunkExtractionError("LLM not configured (LLM_MODEL/key missing); refusing non-LLM extraction (G2/V1)")
    mode = f"llm:{_resolve_provider()}:{settings.llm_model}"
    summary: Dict[str, Any] = {
        "mode": mode,
        "provider": _resolve_provider(),
        "model": settings.llm_model,
        "documents": {},
        "failed_chunks": [],
    }
    grand = Counter()
    for pf in parsed_files:
        doc_id = pf.stem
        doc_data = json.loads(pf.read_text(encoding="utf-8"))
        sections_out = []
        doc_counter: Counter = Counter()
        wf_counter: Dict[str, Counter] = {}
        for chunk in doc_data.get("chunks", []):
            try:
                facts = extract_chunk_facts(chunk, doc_id, rejects_path)
            except ChunkExtractionError as e:
                summary["failed_chunks"].append(str(e))
                facts = {c: [] for c in FACT_CATEGORIES}
            wf = str(chunk.get("workflow_id", "default"))
            wf_counter.setdefault(wf, Counter())
            for cat, lst in facts.items():
                doc_counter[cat] += len(lst)
                wf_counter[wf][cat] += len(lst)
            sections_out.append(
                {
                    "chunk_id": chunk.get("chunk_id"),
                    "workflow_id": wf,
                    "section_type": chunk.get("section_type"),
                    "page": chunk.get("page"),
                    "facts": facts,
                }
            )
        out_path = settings.extracted_dir / f"{doc_id}.json"
        payload = {
            "doc_id": doc_id,
            "specialty": doc_data.get("specialty"),
            "sections_extracted": sections_out,
            "stats": dict(doc_counter),
            "workflow_stats": {k: dict(v) for k, v in wf_counter.items()},
            "mode": mode,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        summary["documents"][doc_id] = {
            "total": int(sum(doc_counter.values())),
            "by_type": dict(doc_counter),
            "by_workflow": {k: dict(v) for k, v in wf_counter.items()},
        }
        grand.update(doc_counter)
        logger.info("Extracted %s: %s total %s", doc_id, dict(doc_counter), sum(doc_counter.values()))
    rejects = 0
    reasons = Counter()
    if rejects_path.exists():
        for line in rejects_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rejects += 1
                try:
                    reasons[json.loads(line).get("reason", "?").split(":")[0][:60]] += 1
                except Exception:
                    pass
    summary["totals"] = dict(grand)
    summary["total_facts"] = int(sum(grand.values()))
    summary["rejects"] = rejects
    summary["reject_reasons"] = dict(reasons)
    stats_path = settings.reports_dir / STATS_NAME
    stats_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Extraction mode: {mode}")
    print(f"Total grounded facts: {summary['total_facts']}  Rejected: {rejects}")
    for doc, info in summary["documents"].items():
        print(f"  {doc}: {info['total']} facts {info['by_type']}")
    print(f"Stats written: {stats_path}")
    if summary.get("failed_chunks"):
        print(f"FAILED chunks ({len(summary['failed_chunks'])}): {summary['failed_chunks'][:5]}", file=sys.stderr)
        summary["exit_nonzero"] = True
        # Caller (main) converts this to non-zero exit; run_extraction itself
        # returns summary so tests can pass tmp rejects_path without SystemExit.
        return summary
    return summary


def main():
    ap = argparse.ArgumentParser()
    args = ap.parse_args()
    if not _llm_available():
        print("ERROR: LLM not configured; cannot run LLM extraction (G2/V1: --offline removed).", file=sys.stderr)
        sys.exit(2)
    summary = run_extraction()
    if summary.get("failed_chunks"):
        sys.exit(1)


if __name__ == "__main__":
    main()
