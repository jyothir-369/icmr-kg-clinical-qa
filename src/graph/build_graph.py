"""Deterministic graph builder: extracted facts + parsed chunks + manifest ->
nodes/relationships with stable ids. Used by the Neo4j loader and by the
offline idempotency simulator, so both agree by construction."""

import hashlib
import json
import re
from typing import Any, Dict, List

from src.config import settings
from src.extraction.merge import fact_key, load_aliases, norm_name


def _h(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:20]


def slug(s: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", (s or "").lower()).strip("_")
    return s[:60] or "unknown"


def condition_id_for_workflow(wf: str, aliases: dict, icd_codes=None) -> str:
    if icd_codes:
        return str(icd_codes[0]).strip()
    syn = aliases.get("synonyms") or {}
    return syn.get(norm_name(wf.replace("_", " ")), syn.get(norm_name(wf), slug(wf.replace("_", " "))))


def build_graph(embeddings: Dict[str, List[float]] = None) -> Dict[str, Any]:
    embeddings = embeddings or {}
    aliases = load_aliases()
    nodes: Dict[tuple, Dict[str, Any]] = {}
    rels: Dict[tuple, Dict[str, Any]] = {}

    def add_node(label, key, props):
        nodes[(label, key)] = {"label": label, "key": key, "properties": props}

    def add_rel(rtype, slabel, skey, tlabel, tkey, props=None):
        rels[(rtype, slabel, skey, tlabel, tkey)] = {
            "type": rtype,
            "source_label": slabel,
            "source_key": skey,
            "target_label": tlabel,
            "target_key": tkey,
            "properties": props or {},
        }

    checksums = {}
    cs_path = settings.data_dir / "raw" / "checksums.json"
    if cs_path.exists():
        checksums = json.loads(cs_path.read_text(encoding="utf-8"))

    # Manifest documents/workflows/conditions + chunks
    workflow_doc = {}
    for pf in sorted(settings.parsed_dir.glob("*.json")):
        if pf.name == "triage_report.json":
            continue
        parsed = json.loads(pf.read_text(encoding="utf-8"))
        doc_id = parsed.get("doc_id") or pf.stem
        man = parsed.get("manifest") or {}
        sha = (checksums.get(doc_id) or {}).get("sha256")
        add_node(
            "Document",
            doc_id,
            {
                "id": doc_id,
                "title": man.get("title") or f"{doc_id} STW",
                "specialty": man.get("specialty") or parsed.get("specialty") or "",
                "volume": man.get("volume", ""),
                "edition_year": man.get("edition_year", ""),
                "url": man.get("url", ""),
                "sha256": sha,
            },
        )
        for wf in parsed.get("workflows", []) or []:
            wid = wf.get("id")
            if not wid:
                continue
            workflow_doc[wid] = doc_id
            add_node(
                "Workflow",
                wid,
                {
                    "id": wid,
                    "name": wf.get("name") or wid.replace("_", " ").title(),
                    "population": "adult",
                    "icd_codes": wf.get("icd_codes", []),
                },
            )
            add_rel("CONTAINS", "Document", doc_id, "Workflow", wid)
            cid = condition_id_for_workflow(wid, aliases, wf.get('icd_codes'))
            icd = (wf.get("icd_codes") or [None])[0]
            add_node(
                "Condition",
                cid,
                {"id": cid, "name": wid.replace("_", " ").title(), "aliases": [wid], "icd10": icd, "icd11": None},
            )
            add_rel("FOR_CONDITION", "Workflow", wid, "Condition", cid)
        for ch in parsed.get("chunks", []) or []:
            cid_chunk = ch.get("chunk_id")
            if not cid_chunk:
                continue
            add_node(
                "Chunk",
                cid_chunk,
                {
                    "chunk_id": cid_chunk,
                    "doc_id": doc_id,
                    "workflow_id": ch.get("workflow_id"),
                    "page": ch.get("page"),
                    "section_type": ch.get("section_type"),
                    "text": ch.get("text", ""),
                    "embedding": embeddings.get(cid_chunk),
                },
            )
            add_rel("FROM_DOC", "Chunk", cid_chunk, "Document", doc_id, {"page": ch.get("page")})

    # Facts
    CAT_NODE = {
        "symptoms": "Symptom",
        "signs": "Sign",
        "investigations": "Investigation",
        "treatments": "Treatment",
        "dosings": "Dosing",
        "referrals": "Referral",
        "complications": "Complication",
        "risk_factors": "RiskFactor",
        "criteria": "Criterion",
        "steps": "Step",
        "decisions": "Decision",
    }
    COND_REL = {
        "symptoms": "PRESENTS_WITH",
        "signs": "PRESENTS_WITH",
        "investigations": "EVALUATED_BY",
        "treatments": "TREATED_WITH",
        "referrals": "REFERRED_VIA",
        "complications": "MAY_CAUSE",
        "risk_factors": "HAS_RISK_FACTOR",
        "criteria": "DIAGNOSED_BY",
    }

    # G6/V7: snapshot path when USE_SNAPSHOT=1 (PDFs/LLM unavailable).
    import os as _os
    _snap = settings.data_dir / "snapshot" / "facts.jsonl"
    _extracted_files = sorted(settings.extracted_dir.glob("*.json"))
    if _os.getenv("USE_SNAPSHOT") == "1" and _snap.exists():
        _by_doc: Dict[str, Any] = {}
        for _line in _snap.read_text(encoding="utf-8").splitlines():
            if not _line.strip():
                continue
            _r = json.loads(_line)
            _item = dict(_r.get("item") or {})
            _item["source_quote"] = _r.get("quote", "")
            _item.setdefault("provenances", [{"chunk_id": _r.get("chunk_id"), "page": _r.get("page"), "workflow_id": _r.get("workflow"), "doc_id": _r.get("doc")}])
            if _r.get("condition_id"):
                _item["condition_id"] = _r["condition_id"]
            _by_doc.setdefault(_r["doc"], {}).setdefault(_r["type"], []).append(_item)
        _extracted_files = []
        for _doc, _facts_by_cat in _by_doc.items():
            _extracted_files.append({"merged_facts": _facts_by_cat})  # type: ignore[assignment]

    for _ef in _extracted_files:
        if isinstance(_ef, dict):
            data = _ef
        else:
            if "extracted_offline" in str(_ef):
                continue
            if _ef.name == "cache":
                continue
            data = json.loads(_ef.read_text(encoding="utf-8"))
        facts_by_cat = data.get("merged_facts")
        if facts_by_cat is None:
            facts_by_cat = {}
            for sec in data.get("sections_extracted", []):
                for cat, items in (sec.get("facts") or {}).items():
                    facts_by_cat.setdefault(cat, []).extend(items)
        for cat, items in facts_by_cat.items():
            label = CAT_NODE.get(cat)
            if not label:
                continue
            for item in items or []:
                provs = item.get("provenances") or ([item.get("provenance")] if item.get("provenance") else [])
                provs = [p for p in provs if p and p.get("chunk_id")]
                if not provs:
                    raise ValueError(
                        f"Refusing fact without provenance: {cat} {item.get('name') or item.get('drug_name')}"
                    )
                wf = str(provs[0].get("workflow_id", "default"))
                cond = item.get('condition_id') or condition_id_for_workflow(wf, aliases)
                fk = fact_key(cat, item, aliases)
                fid = _h(wf, cat, fk)
                props = {
                    "id": fid,
                    "source_quote": item.get("source_quote", ""),
                    "page": provs[0].get("page"),
                    "workflow_id": wf,
                }
                for f in (
                    "name",
                    "severity",
                    "type",
                    "when",
                    "drug_name",
                    "dose_value",
                    "dose_unit",
                    "route",
                    "frequency",
                    "duration",
                    "population",
                    "condition_ctx",
                    "raw_text",
                    "destination",
                    "urgency",
                    "trigger",
                    "threshold",
                    "components",
                    "order",
                    "title",
                    "care_level",
                    "text",
                    "question",
                    "criteria_text",
                ):
                    if item.get(f) is not None:
                        v = item[f]
                        props[f] = v.value if hasattr(v, "value") else v
                if cat in (
                    "symptoms",
                    "signs",
                    "investigations",
                    "treatments",
                    "complications",
                    "risk_factors",
                    "criteria",
                ):
                    props["name"] = item.get("name", "")
                add_node(label, fid, props)
                if wf in workflow_doc or True:
                    add_node(
                        "Workflow",
                        wf,
                        {"id": wf, "name": wf.replace("_", " ").title(), "population": "adult", "icd_codes": []},
                    )
                add_node(
                    "Condition",
                    cond,
                    {"id": cond, "name": wf.replace("_", " ").title(), "aliases": [wf], "icd10": None, "icd11": None},
                )
                if cat in COND_REL:
                    add_rel(COND_REL[cat], "Condition", cond, label, fid)
                if cat == "treatments":
                    add_node("Treatment", fid, props)
                if cat == "dosings":
                    drug = (aliases.get("drugs") or {}).get(
                        norm_name(item.get("drug_name", "")), norm_name(item.get("drug_name", ""))
                    )
                    add_node("Drug", drug, {"name": drug, "aliases": [item.get("drug_name", "")]})
                    add_rel("HAS_DOSING", "Drug", drug, "Dosing", fid)
                    tid = _h(wf, "treatment_for_dosing", drug)
                    add_node(
                        "Treatment",
                        tid,
                        {
                            "id": tid,
                            "name": drug,
                            "type": "drug",
                            "source_quote": item.get("source_quote", ""),
                            "page": provs[0].get("page"),
                            "workflow_id": wf,
                        },
                    )
                    add_rel("TREATED_WITH", "Condition", cond, "Treatment", tid)
                    add_rel("USES_DRUG", "Treatment", tid, "Drug", drug)
                    add_rel("HAS_DOSING", "Treatment", tid, "Dosing", fid)
                    for p in provs:
                        add_rel("SUPPORTED_BY", "Treatment", tid, "Chunk", p.get("chunk_id"))
                if cat == "steps":
                    add_rel("HAS_STEP", "Condition", cond, "Step", fid)
                    cl = item.get("care_level")
                    if cl:
                        clv = cl.value if hasattr(cl, "value") else str(cl)
                        add_node("CareLevel", clv, {"name": clv})
                        add_rel("AT_LEVEL", "Step", fid, "CareLevel", clv)
                if cat == "decisions":
                    add_rel("HAS_DECISION", "Condition", cond, "Decision", fid)
                    add_rel("BRANCH", "Condition", cond, "Decision", fid)
                for p in provs:
                    add_rel("SUPPORTED_BY", label, fid, "Chunk", p.get("chunk_id"))
        for edge in data.get("see_also_edges", []) or []:
            s, t = edge.get("source_id"), edge.get("target_id")
            if s and t:
                add_rel("SEE_ALSO", "Workflow", str(s), "Workflow", str(t))
    # Step NEXT chains per workflow
    steps_by_wf: Dict[str, List[Dict[str, Any]]] = {}
    for (label, key), n in nodes.items():
        if label == "Step":
            steps_by_wf.setdefault(n["properties"].get("workflow_id", ""), []).append(n)
    for wf, lst in steps_by_wf.items():
        lst.sort(key=lambda n: (n["properties"].get("order", 0), n["key"]))
        for a, b in zip(lst, lst[1:]):
            add_rel("NEXT", "Step", a["key"], "Step", b["key"])
    # G4/V12: precompute parent workflows onto Workflow nodes at build/load
    # time (replaces per-query parsed-chunk scanning in entity_linker).
    # Parent = workflow whose chunks mention the condition name most (>=2).
    chunk_texts: Dict[str, str] = {}
    for n in nodes.values():
        if n["label"] == "Chunk":
            wf = str(n["properties"].get("workflow_id") or "")
            chunk_texts[wf] = chunk_texts.get(wf, "") + " " + (n["properties"].get("text") or "").lower()
    for (label, key), n in list(nodes.items()):
        if label != "Workflow":
            continue
        props = n["properties"]
        # Condition sub-topics: conditions sharing this workflow's chunks
        cond = key
        parents = []
        for (clabel, ckey), cn in nodes.items():
            if clabel != "Condition" or ckey == cond:
                continue
            nm = (cn["properties"].get("name") or "").lower()
            if nm and chunk_texts.get(str(key), "").count(nm) >= 2:
                parents.append(str(ckey))
        props["parent_workflows"] = parents
        props["child_conditions"] = parents
    return {
        "nodes": sorted(nodes.values(), key=lambda n: (n["label"], str(n["key"]))),
        "relationships": sorted(
            rels.values(),
            key=lambda r: (r["type"], r["source_label"], str(r["source_key"]), r["target_label"], str(r["target_key"])),
        ),
    }


def summarize(graph) -> Dict[str, Any]:
    from collections import Counter

    return {
        "node_counts": dict(Counter(n["label"] for n in graph["nodes"])),
        "rel_counts": dict(Counter(r["type"] for r in graph["relationships"])),
        "total_nodes": len(graph["nodes"]),
        "total_relationships": len(graph["relationships"]),
    }
