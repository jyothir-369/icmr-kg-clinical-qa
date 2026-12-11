"""Intent-specific parameterized READ-ONLY Cypher templates.

Every query returns: quote, page, doc, workflow, chunk_id, fact_type, details.
Filters are parameterized ($entity_names, $workflow_ids) — no string
interpolation of user text. Falls back to parsed-chunk search only when the
graph yields nothing, so retrieval stays usable offline (honestly labelled
fact_type='parsed_chunk').
"""

from typing import Any, Dict, List

from src.config import logger
from src.graph.neo4j_client import Neo4jClient
from src.retrieval.entity_linker import workflow_filter_ids
from src.retrieval.vector import DEBUG_OFFLINE, search_parsed_chunks

_COMMON = """
RETURN coalesce({q}) AS quote,
       coalesce({p}, ch.page, 1) AS page,
       coalesce(ch.doc_id, 'unknown') AS doc,
       coalesce(ch.workflow_id, 'default') AS workflow,
       ch.chunk_id AS chunk_id,
       '{ft}' AS fact_type,
       {details} AS details
LIMIT 10
"""

# WHERE fragments parameterized by entity names / workflow ids.
_WF = "( $workflow_ids = [] OR ch.workflow_id IN $workflow_ids )"


def _by_intent(intent: str) -> Dict[str, str]:
    templates = {
        "dosing": f"""
            MATCH (dr:Drug)-[:HAS_DOSING]->(d:Dosing)-[:SUPPORTED_BY]->(ch:Chunk)
            WHERE ($workflow_ids = [] OR ch.workflow_id IN $workflow_ids)
              AND ( $entity_names = [] OR any(n IN $entity_names WHERE toLower(dr.name)=toLower(n) OR toLower(coalesce(d.drug_name,''))=toLower(n) OR toLower(coalesce(d.raw_text,'')) CONTAINS toLower(n)) )
            {
            _COMMON.format(
                q="d.source_quote, d.raw_text, ch.text",
                p="d.page",
                ft="dosing",
                details="{drug: dr.name, dose_value: d.dose_value, dose_unit: d.dose_unit, route: d.route, frequency: d.frequency, raw_text: d.raw_text}",
            )
        }""",
        "referral": f"""
            MATCH (cond:Condition)-[:REFERRED_VIA]->(r:Referral)-[:SUPPORTED_BY]->(ch:Chunk)
            WHERE {_WF}
              AND ( $entity_names = [] OR any(n IN $entity_names WHERE toLower(coalesce(r.destination,'')) CONTAINS toLower(n) OR toLower(coalesce(r.trigger,'')) CONTAINS toLower(n) OR toLower(cond.id)=toLower(n)) )
            {
            _COMMON.format(
                q="r.source_quote, ch.text",
                p="r.page",
                ft="referral",
                details="{destination: r.destination, trigger: r.trigger, urgency: r.urgency, condition: cond.id}",
            )
        }""",
        "investigation": f"""
            MATCH (cond:Condition)-[:EVALUATED_BY]->(i:Investigation)-[:SUPPORTED_BY]->(ch:Chunk)
            WHERE {_WF}
              AND ( $entity_names = [] OR any(n IN $entity_names WHERE toLower(i.name) CONTAINS toLower(n) OR toLower(cond.id)=toLower(n) OR toLower(coalesce(cond.name,''))=toLower(n)) )
            {
            _COMMON.format(
                q="i.source_quote, ch.text",
                p="i.page",
                ft="investigation",
                details="{name: i.name, condition: cond.id}",
            )
        }""",
        "treatment": f"""
            MATCH (cond:Condition)-[:TREATED_WITH]->(t:Treatment)-[:SUPPORTED_BY]->(ch:Chunk)
            WHERE {_WF}
              AND ( $entity_names = [] OR any(n IN $entity_names WHERE toLower(cond.id)=toLower(n) OR toLower(coalesce(cond.name,''))=toLower(n) OR toLower(t.name) CONTAINS toLower(n)) )
            {
            _COMMON.format(
                q="t.source_quote, ch.text", p="t.page", ft="treatment", details="{name: t.name, condition: cond.id}"
            )
        }""",
        "diagnosis_criteria": f"""
            MATCH (cond:Condition)-[:DIAGNOSED_BY]->(cr:Criterion)-[:SUPPORTED_BY]->(ch:Chunk)
            WHERE {_WF}
              AND ( $entity_names = [] OR any(n IN $entity_names WHERE toLower(cond.id)=toLower(n) OR toLower(cr.name) CONTAINS toLower(n)) )
            {
            _COMMON.format(
                q="cr.source_quote, ch.text",
                p="cr.page",
                ft="criterion",
                details="{name: cr.name, threshold: cr.threshold, condition: cond.id}",
            )
        }""",
        "complication": f"""
            MATCH (cond:Condition)-[:MAY_CAUSE]->(co:Complication)-[:SUPPORTED_BY]->(ch:Chunk)
            WHERE {_WF}
              AND ( $entity_names = [] OR any(n IN $entity_names WHERE toLower(cond.id)=toLower(n) OR toLower(co.name) CONTAINS toLower(n)) )
            {
            _COMMON.format(
                q="co.source_quote, ch.text",
                p="co.page",
                ft="complication",
                details="{name: co.name, condition: cond.id}",
            )
        }""",
        "definition": f"""
            MATCH (cond:Condition {"{WF}"})-[:PRESENTS_WITH]->(s)-[:SUPPORTED_BY]->(ch:Chunk)
            WHERE {_WF}
              AND ( $entity_names = [] OR any(n IN $entity_names WHERE toLower(cond.id)=toLower(n) OR toLower(coalesce(cond.name,''))=toLower(n)) )
            {
            _COMMON.format(
                q="s.source_quote, ch.text",
                p="s.page",
                ft="definition",
                details="{label: labels(s)[0], name: s.name, condition: cond.id}",
            )
        }""",
        "pathway": f"""
            MATCH (cond:Condition)-[:TREATED_WITH]->(t:Treatment)-[:SUPPORTED_BY]->(ch:Chunk)
            WHERE {_WF}
              AND ( $entity_names = [] OR any(n IN $entity_names WHERE toLower(cond.id)=toLower(n) OR toLower(coalesce(cond.name,''))=toLower(n)) )
            {
            _COMMON.format(
                q="t.source_quote, ch.text",
                p="t.page",
                ft="pathway",
                details="{name: t.name, condition: cond.id, care_levels: []}",
            )
        }""",
        "comparison": f"""
            MATCH (cond:Condition)-[:TREATED_WITH]->(t:Treatment)-[:SUPPORTED_BY]->(ch:Chunk)
            WHERE {_WF}
            {
            _COMMON.format(
                q="t.source_quote, ch.text", p="t.page", ft="comparison", details="{name: t.name, condition: cond.id}"
            )
        }""",
    }
    return templates


def query_by_intent(intent: str, entities: List[Dict[str, Any]], question: str) -> List[Dict[str, Any]]:
    entity_names = [e["name"] for e in entities if e.get("name")]
    # also allow matching on canonical ids (e.g. chronic_kidney_disease)
    entity_names += [e["id"] for e in entities if e.get("id") and e["id"] not in entity_names]
    workflow_ids = workflow_filter_ids(entities)

    queries = _by_intent(intent)
    query = queries.get(intent)
    if intent == "definition" and query:
        query = query.replace("{WF}", "")  # placeholder removed; filter is in WHERE
    if intent in ("diagnosis_criteria",):
        # Criterion nodes may lack source_quote name in some builds; fall through
        pass

    results: List[Dict[str, Any]] = []
    if query:
        try:
            client = Neo4jClient(timeout=3.0)
            client.connect()
            client.driver.verify_connectivity()
            with client:
                results = client.execute_read(
                    query,
                    {
                        "entity_names": entity_names,
                        "workflow_ids": workflow_ids,
                        "intent": intent,
                    },
                )
        except Exception as e:
            logger.debug(f"Cypher template ({intent}) skipped (Neo4j offline?): {e}")

    # diagnosis_criteria without Criterion rows: fall back to presenting signs
    if intent == "diagnosis_criteria" and not results:
        try:
            client = Neo4jClient(timeout=3.0)
            client.connect()
            client.driver.verify_connectivity()
            with client:
                q2 = f"""
                MATCH (cond:Condition)-[:PRESENTS_WITH]->(s)-[:SUPPORTED_BY]->(ch:Chunk)
                WHERE {
                    _WF
                } AND ( $entity_names = [] OR any(n IN $entity_names WHERE toLower(cond.id)=toLower(n) OR toLower(coalesce(cond.name,''))=toLower(n)) )
                {
                    _COMMON.format(
                        q="s.source_quote, ch.text",
                        p="s.page",
                        ft="diagnosis_criteria",
                        details="{label: labels(s)[0], name: s.name, condition: cond.id}",
                    )
                }"""
                results = client.execute_read(q2, {"entity_names": entity_names, "workflow_ids": workflow_ids})
        except Exception as e:
            logger.debug(f"diagnosis fallback skipped: {e}")

    if not results and DEBUG_OFFLINE:
        # G4/V12: keyword fallback only behind DEBUG_OFFLINE=1 (tagged).
        for r in search_parsed_chunks(
            question, workflow_id=(workflow_ids[0] if len(workflow_ids) == 1 else None), limit=5
        ):
            r["offline_debug"] = True
            results.append(r)

    # Strip templating residue, keep only rows with a real quote.
    return [r for r in results if r.get("quote")]
