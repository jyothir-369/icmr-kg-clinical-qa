"""Merge: canonicalise names via aliases, dedupe by (workflow,type,normalised name),
keep ALL provenances, derive SEE_ALSO edges. Writes merged extracted JSON in place."""

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import yaml

from src.config import logger, settings

_SEE_ALSO_RE = re.compile(r"\b(?:refer(?:red)?\s+to|see|consult)\b[^.\n]{0,60}?\bSTW\b", re.I)


def load_aliases() -> dict:
    candidates = [
        settings.data_dir / "schema" / "aliases.yaml",
        Path(__file__).resolve().parent.parent / "schema" / "aliases.yaml",
    ]
    for p in candidates:
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
    return {}


def norm_name(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower().strip("•.,;:()")).strip()


def canonical(name: str, cat: str, aliases: dict) -> str:
    n = norm_name(name)
    if cat in ("treatments", "dosings"):
        return (aliases.get("drugs") or {}).get(n, n)
    return (aliases.get("synonyms") or {}).get(n, n)


def fact_key(cat: str, item: Dict[str, Any], aliases: dict) -> str:
    if cat == "dosings":
        base = f"{canonical(item.get('drug_name', ''), cat, aliases)}|{item.get('dose_value') or ''}|{item.get('dose_unit') or ''}|{item.get('route') or ''}|{item.get('frequency') or ''}|{item.get('duration') or ''}"
    elif cat == "referrals":
        base = f"{norm_name(item.get('destination', ''))}|{norm_name(item.get('trigger', ''))[:80]}"
    elif cat in ("steps",):
        base = f"{item.get('order')}|{norm_name(item.get('title', ''))}"
    elif cat in ("decisions",):
        base = norm_name(item.get("question", ""))
    elif cat == "criteria":
        base = f"{norm_name(item.get('name', ''))}|{item.get('threshold') or ''}"
    else:
        base = canonical(item.get("name", ""), cat, aliases)
    return base



def canonical_condition_id(workflow_id: str, icd_codes=None, aliases: dict = None) -> str:
    """G2/V18: canonical Condition id from manifest ICD codes when present.
    First ICD code wins (e.g. aki->GB60); workflows without ICD keep slug of
    alias/synonym (e.g. uti->urinary_tract_infection)."""
    codes = [c for c in (icd_codes or []) if c]
    if codes:
        return str(codes[0]).strip()
    syn = (aliases or {}).get("synonyms") or {}
    v = syn.get(norm_name(workflow_id.replace("_", " ")), syn.get(norm_name(workflow_id)))
    return v or re.sub(r"[^a-z0-9]+", "_", workflow_id.lower()).strip("_") or "unknown"


def load_workflow_icd_map() -> dict:
    """workflow_id -> icd_codes, from parsed manifest echo (data/parsed/*.json)."""
    out = {}
    for pf in sorted(settings.parsed_dir.glob("*.json")):
        if pf.name == "triage_report.json":
            continue
        try:
            d = json.loads(pf.read_text(encoding="utf-8"))
        except Exception:
            continue
        for w in d.get("workflows", []) or []:
            if w.get("id"):
                out[str(w["id"])] = list(w.get("icd_codes") or [])
    return out

def merge_document_file(ef: Path, aliases: dict, all_workflow_ids, icd_map: dict = None) -> Dict[str, Any]:
    data = json.loads(ef.read_text(encoding="utf-8"))
    merged: Dict[tuple, Dict[str, Any]] = {}
    see_also = []
    for sec in data.get("sections_extracted", []):
        wf = str(sec.get("workflow_id", "default"))
        for cat, items in (sec.get("facts") or {}).items():
            for item in items or []:
                prov = item.get("provenance")
                if not prov:
                    continue
                key = (wf, cat, fact_key(cat, item, aliases))
                if key not in merged:
                    rec = dict(item)
                    rec["provenances"] = [prov]
                    rec["condition_id"] = canonical_condition_id(wf, (icd_map or {}).get(wf), aliases)
                    rec["canonical_name"] = canonical(
                        item.get("name") or item.get("drug_name") or item.get("destination") or "", cat, aliases
                    )
                    merged[key] = rec
                else:
                    if prov not in merged[key]["provenances"]:
                        merged[key]["provenances"].append(prov)
                    # keep longest quote as representative
                    if len(item.get("source_quote", "")) > len(merged[key].get("source_quote", "")):
                        merged[key]["source_quote"] = item.get("source_quote", "")
    # SEE_ALSO: scan quotes for "refer to ... STW" naming another workflow
    wf_names = {norm_name(w.replace("_", " ")): w for w in all_workflow_ids}
    wf_names.update({norm_name(w): w for w in all_workflow_ids})
    for (wf, cat, _), rec in merged.items():
        q = rec.get("source_quote", "")
        if _SEE_ALSO_RE.search(q):
            for key_name, target in wf_names.items():
                if target != wf and key_name and key_name in norm_name(q):
                    edge = {
                        "type": "SEE_ALSO",
                        "source_id": wf,
                        "target_id": target,
                        "provenance": (rec.get("provenances") or [None])[0],
                    }
                    if edge not in see_also:
                        see_also.append(edge)
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for (_, cat, _), rec in sorted(merged.items(), key=lambda kv: (kv[0][1], kv[0][2])):
        by_cat.setdefault(cat, []).append(rec)
    out = {
        "doc_id": data.get("doc_id"),
        "specialty": data.get("specialty"),
        "merged_facts": by_cat,
        "see_also_edges": see_also,
        "stats": {**{k: len(v) for k, v in by_cat.items()}, "see_also": len(see_also)},
        "condition_ids": {wf: canonical_condition_id(wf, (icd_map or {}).get(wf), aliases) for wf in sorted({k[0] for k in merged})},
    }
    return out


STATS_NAME = "extraction_stats.json"


def _post_merge_counts(extracted_dir=None):
    """Counts from merged extracted JSON (post-merge snapshot), per doc/workflow/category."""
    base = extracted_dir or settings.extracted_dir
    docs = {}
    for ef in sorted(base.glob("*.json")):
        if ef.name == "cache" or "extracted_offline" in str(ef):
            continue
        try:
            data = json.loads(ef.read_text(encoding="utf-8"))
        except Exception:
            continue
        facts = data.get("merged_facts") or {}
        by_wf = {}
        for cat, items in facts.items():
            for item in items or []:
                provs = item.get("provenances") or ([item.get("provenance")] if item.get("provenance") else [])
                wf = str((provs[0] if provs else {}).get("workflow_id", "default"))
                by_wf.setdefault(wf, {})[cat] = by_wf.setdefault(wf, {}).get(cat, 0) + 1
        docs[data.get("doc_id") or ef.stem] = {
            "by_type": {k: len(v) for k, v in facts.items()},
            "by_workflow": by_wf,
            "total": sum(len(v) for v in facts.values()),
        }
    return docs


def write_post_merge_stats(stats_path=None):
    """Append/replace ONLY the post_merge block in extraction_stats.json.

    Pre-merge fields (mode/documents/totals/...) are preserved untouched.
    Raises on failure without writing a partial/misleading block.
    Returns the written post_merge block.
    """
    path = stats_path or (settings.reports_dir / STATS_NAME)
    if not path.exists():
        raise RuntimeError(f"extraction stats missing at {path}; run extraction first")
    stats = json.loads(path.read_text(encoding="utf-8"))
    block = {
        "snapshot": "post-merge merged_facts in data/extracted/*.json",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "documents": _post_merge_counts(),
    }
    block["total_facts"] = sum(d["total"] for d in block["documents"].values())
    stats["post_merge"] = block
    stats["pre_merge_snapshot"] = {
        "snapshot": "pre-merge accepted facts at extraction time (documents/by_workflow above)",
        "total_facts": stats.get("total_facts"),
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return block


def run_merge() -> Dict[str, Any]:
    aliases = load_aliases()
    files = sorted(p for p in settings.extracted_dir.glob("*.json") if "extracted_offline" not in str(p))
    # workflow ids from parsed manifest data
    wf_ids = set()
    for pf in settings.parsed_dir.glob("*.json"):
        if pf.name == "triage_report.json":
            continue
        try:
            d = json.loads(pf.read_text(encoding="utf-8"))
            for w in d.get("workflows", []) or []:
                wf_ids.add(w.get("id"))
        except Exception:
            pass
    summary = {}
    for ef in files:
        if ef.name == "cache":
            continue
        data = json.loads(ef.read_text(encoding="utf-8"))
        if "merged_facts" in data and not data.get("sections_extracted"):
            continue  # already merged-only
        merged = merge_document_file(ef, aliases, wf_ids, load_workflow_icd_map())
        ef.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
        summary[merged["doc_id"]] = merged["stats"]
        logger.info("Merged %s: %s", merged["doc_id"], merged["stats"])
    return summary


def main():
    summary = run_merge()
    total = sum(sum(v.values()) for v in summary.values())
    print(f"Merged facts total: {total}")
    for doc, stats in summary.items():
        print(f"  {doc}: {stats}")
    try:
        block = write_post_merge_stats()
        print(f"Post-merge stats written ({block['total_facts']} facts, snapshot={block['snapshot']!r})")
    except Exception as e:
        print(f"WARNING: post-merge stats NOT written: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
