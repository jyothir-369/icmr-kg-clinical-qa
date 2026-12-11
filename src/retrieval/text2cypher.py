"""Guarded Text2Cypher: off unless ENABLE_TEXT2CYPHER=true AND an LLM key is
set. Validator rejects writes, non-allow-listed CALLs, missing/oversized
LIMIT, and multiple statements. Execution always via read-only session."""

import os
import re
from typing import Any, Dict, List

from src.config import logger, settings

FORBIDDEN = [
    r"\bcreate\b",
    r"\bmerge\b",
    r"\bdelete\b",
    r"\bdetach\b",
    r"\bset\b",
    r"\bremove\b",
    r"\bdrop\b",
    r"\bload\s+csv\b",
    r"\bforeach\b",
    r"\bapoc\b",
    r"::",
    r"\bcall\s+dbms\b",
    r"\bshow\b.*\bindex(es)?\b",
]
ALLOWED_CALLS = {"db.index.vector.querynodes", "db.index.fulltext.querynodes"}
MAX_LIMIT = 25


def validate_cypher(query: str) -> bool:
    q = query.strip().rstrip(";").strip()
    if not q:
        return False
    # single statement only
    if ";" in q:
        logger.warning("Text2Cypher rejected: multiple statements")
        return False
    q_lower = q.lower()
    if not (
        q_lower.startswith("match")
        or q_lower.startswith("call")
        or q_lower.startswith("with")
        or q_lower.startswith("unwind")
    ):
        logger.warning(f"Text2Cypher rejected: must start with MATCH/CALL/WITH/UNWIND: {query!r}")
        return False
    for pat in FORBIDDEN:
        if re.search(pat, q_lower):
            logger.warning(f"Text2Cypher rejected forbidden pattern {pat!r}: {query}")
            return False
    for call_target in re.findall(r"\bcall\s+([a-zA-Z0-9_.]+)", q_lower):
        if call_target not in ALLOWED_CALLS:
            logger.warning(f"Text2Cypher rejected unallowed CALL {call_target!r}")
            return False
    m = re.search(r"\blimit\s+(\d+)", q_lower)
    if not m:
        logger.warning("Text2Cypher rejected: missing LIMIT")
        return False
    if int(m.group(1)) > MAX_LIMIT:
        logger.warning(f"Text2Cypher rejected: LIMIT {m.group(1)} > {MAX_LIMIT}")
        return False
    return True


def text2cypher_enabled() -> bool:
    return (
        os.getenv("ENABLE_TEXT2CYPHER", "").lower() in ("true", "1", "yes")
        and bool(settings.llm_api_key)
        and bool(settings.llm_model)
    )


def generate_and_execute_text2cypher(question: str) -> List[Dict[str, Any]]:
    if not text2cypher_enabled():
        return []
    from src.graph.neo4j_client import Neo4jClient
    from src.llm import complete_text

    schema_description = """
Nodes: (:Document{id,title,specialty}) CONTAINS (:Workflow{id,name,icd_codes,population})
  -[:FOR_CONDITION]-> (:Condition{id,name,aliases})
  (:Chunk{chunk_id,doc_id,workflow_id,page,text,section_type}) -[:FROM_DOC]-> (:Document)
Facts (each -[:SUPPORTED_BY]-> Chunk, with source_quote,page,workflow_id):
  (:Symptom/:Sign/:Investigation/:Treatment/:Complication/:RiskFactor/:Criterion{name,...})
  (:Referral{destination,trigger,urgency})  (:Drug{name})-[:HAS_DOSING]->(:Dosing{dose_value,dose_unit,route,frequency,raw_text,source_quote,page})
Condition -[:PRESENTS_WITH|EVALUATED_BY|TREATED_WITH|REFERRED_VIA|DIAGNOSED_BY|MAY_CAUSE]-> facts
"""
    system = (
        "You are a Cypher generator for a medical knowledge graph. Generate ONE "
        "read-only MATCH query only (no CREATE/MERGE/DELETE/SET). Always end with "
        f"LIMIT {MAX_LIMIT}. Return only the Cypher.\n" + schema_description
    )
    user = (
        f"Question: {question}\nReturn columns: quote, page, doc, workflow, chunk_id "
        "(quote = a fact source_quote or chunk text supporting the answer)."
    )
    try:
        query_text = complete_text(system, user, temperature=0.0).strip()
        if "```" in query_text:
            parts = query_text.split("```")
            query_text = parts[1].strip()
            if query_text.lower().startswith("cypher"):
                query_text = query_text[6:].strip()
        if not validate_cypher(query_text):
            return []
        with Neo4jClient(timeout=5.0) as client:
            rows = client.execute_read(query_text)
        formatted = []
        for r in rows:
            formatted.append(
                {
                    "quote": r.get("quote") or r.get("text", ""),
                    "page": r.get("page", 1),
                    "doc": r.get("doc") or r.get("doc_id", "unknown"),
                    "workflow": r.get("workflow") or r.get("workflow_id", "default"),
                    "chunk_id": r.get("chunk_id", "unknown"),
                    "fact_type": "text2cypher",
                }
            )
        return [f for f in formatted if f["quote"]]
    except Exception as e:
        logger.warning(f"Text2Cypher execution failed: {e}")
        return []
