"""Human review loop.
export: writes data/gold/review_facts.csv with one row per dosing/referral/criterion
        fact (stable fact_key + columns to edit) and blank verified/correction cols.
apply:  reads edited CSV; rows with verified in {no,reject,false} remove the fact,
        rows with correction_* values patch the fact fields; writes back merged JSON
        and reports counts. Facts are matched by fact_key (workflow|type|key).
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict

from src.config import logger, settings
from src.extraction.merge import fact_key, load_aliases

FIELDS = [
    "fact_key",
    "doc_id",
    "workflow_id",
    "type",
    "page",
    "chunk_ids",
    "entity_name",
    "dose_value",
    "dose_unit",
    "route",
    "frequency",
    "duration",
    "threshold",
    "destination",
    "urgency",
    "trigger",
    "raw_text",
    "source_quote",
    "verified",
    "corrected_entity_name",
    "corrected_raw_text",
    "notes",
]
REVIEW_TYPES = ("dosings", "referrals", "criteria")


def _iter_facts():
    aliases = load_aliases()
    for ef in sorted(settings.extracted_dir.glob("*.json")):
        if ef.name == "cache":
            continue
        data = json.loads(ef.read_text(encoding="utf-8"))
        facts = data.get("merged_facts")
        if facts is None:  # pre-merge shape
            facts = {}
            for sec in data.get("sections_extracted", []):
                for cat, items in (sec.get("facts") or {}).items():
                    facts.setdefault(cat, []).extend(items)
        for cat in REVIEW_TYPES:
            for item in facts.get(cat, []) or []:
                provs = item.get("provenances") or ([item.get("provenance")] if item.get("provenance") else [])
                provs = [p for p in provs if p]
                if not provs:
                    continue
                wf = str(provs[0].get("workflow_id", "default"))
                key = f"{wf}|{cat}|{fact_key(cat, item, aliases)}"
                yield ef, data, cat, item, provs, wf, key


def export_review(path: Path = None) -> Path:
    settings.gold_dir.mkdir(parents=True, exist_ok=True)
    out = path or (settings.gold_dir / "review_facts.csv")
    rows = []
    for _ef, data, cat, item, provs, wf, key in _iter_facts():
        rows.append(
            {
                "fact_key": key,
                "doc_id": data.get("doc_id"),
                "workflow_id": wf,
                "type": cat,
                "page": provs[0].get("page"),
                "chunk_ids": ";".join(sorted({p.get("chunk_id", "") for p in provs})),
                "entity_name": item.get("drug_name") or item.get("name") or item.get("destination") or "",
                "dose_value": item.get("dose_value") or "",
                "dose_unit": item.get("dose_unit") or "",
                "route": item.get("route") or "",
                "frequency": item.get("frequency") or "",
                "duration": item.get("duration") or "",
                "threshold": item.get("threshold") or "",
                "destination": item.get("destination") or "",
                "urgency": item.get("urgency") or "",
                "trigger": item.get("trigger") or "",
                "raw_text": item.get("raw_text") or "",
                "source_quote": item.get("source_quote") or "",
                "verified": "",
                "corrected_entity_name": "",
                "corrected_raw_text": "",
                "notes": "",
            }
        )
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    logger.info("Exported %d review rows to %s", len(rows), out)
    print(f"Review CSV: {out} ({len(rows)} rows)")
    return out


def apply_review(path: Path = None) -> Dict[str, int]:
    csv_path = path or (settings.gold_dir / "review_facts.csv")
    if not csv_path.exists():
        logger.warning("Review CSV not found: %s", csv_path)
        return {"verified": 0, "rejected": 0, "corrected": 0, "unchanged": 0}
    decisions: Dict[str, Dict[str, str]] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("fact_key"):
                decisions[row["fact_key"].strip()] = row
    aliases = load_aliases()
    stats = {"verified": 0, "rejected": 0, "corrected": 0, "unchanged": 0, "missing": 0}
    for ef in sorted(settings.extracted_dir.glob("*.json")):
        if ef.name == "cache":
            continue
        data = json.loads(ef.read_text(encoding="utf-8"))
        facts = data.get("merged_facts")
        if facts is None:
            logger.warning("%s has no merged_facts; run merge first", ef.name)
            continue
        changed = False
        for cat in REVIEW_TYPES:
            kept = []
            for item in facts.get(cat, []) or []:
                provs = item.get("provenances") or ([item.get("provenance")] if item.get("provenance") else [])
                provs = [p for p in provs if p]
                if not provs:
                    continue
                key = f"{provs[0].get('workflow_id', 'default')}|{cat}|{fact_key(cat, item, aliases)}"
                row = decisions.get(key)
                if row is None:
                    stats["missing"] += 1
                    kept.append(item)
                    continue
                verdict = (row.get("verified") or "").strip().lower()
                if verdict in ("no", "reject", "rejected", "false", "0"):
                    stats["rejected"] += 1
                    changed = True
                    continue
                patched = False
                if (row.get("corrected_entity_name") or "").strip():
                    field = "drug_name" if cat == "dosings" else ("name" if cat == "criteria" else "destination")
                    item[field] = row["corrected_entity_name"].strip()
                    patched = True
                if (row.get("corrected_raw_text") or "").strip() and cat == "dosings":
                    item["raw_text"] = row["corrected_raw_text"].strip()
                    patched = True
                if verdict in ("yes", "true", "1", "verified"):
                    stats["verified"] += 1
                elif patched:
                    stats["corrected"] += 1
                else:
                    stats["unchanged"] += 1
                if patched:
                    changed = True
                kept.append(item)
            facts[cat] = kept
        if changed:
            ef.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Review applied: {stats}")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["export", "apply"])
    args = ap.parse_args()
    if args.action == "export":
        export_review()
    else:
        apply_review()


if __name__ == "__main__":
    main()
