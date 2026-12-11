"""Router: intent -> (templates + hybrid vector/fulltext + 1-hop graph
expansion) -> EvidencePack built ONLY from retrieved rows.

Confidence = f(entity link score, retrieval scores, evidence count).
Empty pack flagged `insufficient` when nothing retrieved or confidence low —
callers must then refuse (no fabrication). Text2Cypher only if templates+
hybrid return nothing AND the feature flag is on.
"""

from typing import Any, Dict, List

from src.config import logger
from src.retrieval.cypher_templates import query_by_intent
from src.retrieval.entity_linker import link_entities, workflow_filter_ids
from src.retrieval.intent import classify_intent
from src.retrieval.text2cypher import generate_and_execute_text2cypher, text2cypher_enabled
from src.retrieval.vector import hybrid_vector_search

MAX_FACTS = 8
CONFIDENCE_THRESHOLD = 0.35


class EvidencePack:
    def __init__(
        self,
        question,
        intent,
        entities,
        facts,
        chunks,
        citations,
        graph_path,
        confidence,
        insufficient=False,
        ambiguous=False,
        candidates=None,
    ):
        self.question = question
        self.intent = intent
        self.entities = entities
        self.facts = facts
        self.chunks = chunks
        self.citations = citations
        self.graph_path = graph_path
        self.confidence = confidence
        self.insufficient = insufficient
        self.ambiguous = ambiguous
        self.candidates = candidates or []

    def to_dict(self):
        return {
            "question": self.question,
            "intent": self.intent,
            "entities": self.entities,
            "facts": self.facts,
            "chunks": self.chunks,
            "citations": self.citations,
            "graph_path": self.graph_path,
            "confidence": self.confidence,
            "insufficient": self.insufficient,
            "ambiguous": self.ambiguous,
        }


def _graph_expand(entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """1-hop expansion: chunks supporting facts about linked conditions.
    G4 fix: match against both Condition.id and Workflow.id using case-insensitive
    comparison, since workflow_filter_ids returns lowercase strings."""
    if not entities:
        return []
    try:
        from src.graph.neo4j_client import Neo4jClient

        wf = workflow_filter_ids(entities)
        entity_ids = [e["id"] for e in entities]
        with Neo4jClient(timeout=3.0) as client:
            rows = client.execute_read(
                """
            MATCH (cond:Condition)-[:PRESENTS_WITH|EVALUATED_BY|TREATED_WITH|REFERRED_VIA]->(f)-[:SUPPORTED_BY]->(ch:Chunk)
            WHERE any(w IN $wf WHERE toLower(cond.id)=toLower(w))
               OR any(n IN $entity_ids WHERE toLower(cond.id)=toLower(n))
            RETURN coalesce(f.source_quote, ch.text) AS quote, coalesce(f.page, ch.page, 1) AS page,
                   coalesce(ch.doc_id,'unknown') AS doc, coalesce(ch.workflow_id,'default') AS workflow,
                   ch.chunk_id AS chunk_id, 'graph_expand' AS fact_type,
                   {condition: cond.id, label: labels(f)[0]} AS details LIMIT 5
            """,
                {"wf": wf, "entity_ids": entity_ids},
            )
            return [r for r in rows if r.get("quote")]
    except Exception as e:
        logger.debug(f"graph expansion skipped: {e}")
        return []


_PATHWAY_INTENTS = {"pathway", "referral", "comparison"}


def _graph_pathway(entities, intent):
    """G4: graph-native retrieval over Step-NEXT/AT_LEVEL, Decision branches
    and SEE_ALSO. Returns (rows, ordered graph_path). Empty when the graph
    has no Step/Decision facts (pre-G2) - never fabricated.
    G4 fix: match Condition.id and Workflow.id case-insensitively."""
    if intent not in _PATHWAY_INTENTS or not entities:
        return [], []
    try:
        from src.graph.neo4j_client import Neo4jClient

        wf = workflow_filter_ids(entities)
        entity_ids = [e["id"] for e in entities]
        with Neo4jClient(timeout=3.0) as client:
            rows = client.execute_read(
                """
                MATCH (cond:Condition)
                WHERE any(w IN $wf WHERE toLower(cond.id)=toLower(w))
                   OR any(n IN $entity_ids WHERE toLower(cond.id)=toLower(n))
                OPTIONAL MATCH path = (cond)-[:HAS_STEP]->(s:Step)-[:NEXT*0..6]->(s2:Step)
                OPTIONAL MATCH (s)-[:AT_LEVEL]->(lvl:CareLevel)
                OPTIONAL MATCH (cond)-[:BRANCH|HAS_DECISION]->(d:Decision)
                OPTIONAL MATCH (w:Workflow)-[:SEE_ALSO]->(w2:Workflow)
                WHERE any(wid IN $wf WHERE toLower(w.id)=toLower(wid))
                RETURN collect(DISTINCT s) AS steps, collect(DISTINCT d) AS decisions,
                       collect(DISTINCT lvl) AS levels,
                       collect(DISTINCT w2) AS see_also, cond.id AS cond
                """,
                {"wf": wf, "entity_ids": entity_ids},
            )
        path_rows, graph_path = [], []
        for r in rows:
            cond = r.get("cond")
            for st in r.get("steps") or []:
                graph_path.append({"type": "Step", "id": str(st.get("id", "")), "condition": cond})
                path_rows.append({
                    "quote": st.get("source_quote") or st.get("text") or st.get("title") or "",
                    "page": st.get("page", 1), "doc": st.get("doc_id", "unknown"),
                    "workflow": st.get("workflow_id", cond or "default"),
                    "chunk_id": st.get("chunk_id", "unknown"), "fact_type": "pathway",
                    "details": {"step_id": str(st.get("id", "")), "condition": cond},
                })
            for lvl in r.get("levels") or []:
                graph_path.append({"type": "AT_LEVEL", "id": str(lvl.get("name", "")), "condition": cond})
            for d in r.get("decisions") or []:
                graph_path.append({"type": "BRANCH", "id": str(d.get("id", "")), "condition": cond})
            for w2 in r.get("see_also") or []:
                graph_path.append({"type": "SEE_ALSO", "id": str(w2.get("id", "")), "from": cond})
        path_rows = [r for r in path_rows if r["quote"]]
        return path_rows, graph_path
    except Exception as e:
        logger.debug(f"graph pathway retrieval skipped: {e}")
        return [], []


def _score_row(r: Dict[str, Any], entities) -> float:
    s = 0.0
    if r.get("rrf_score"):
        s += min(1.0, float(r["rrf_score"]) * 30)
    if r.get("vector_score"):
        s += float(r["vector_score"])
    if r.get("fulltext_score"):
        s += min(1.0, float(r["fulltext_score"]))
    if r.get("score"):
        s += min(1.0, float(r["score"]) / 5)
    if r.get("fact_type") in (
        "dosing",
        "referral",
        "investigation",
        "treatment",
        "criterion",
        "complication",
        "definition",
        "pathway",
        "comparison",
        "diagnosis_criteria",
    ):
        s += 0.5
    wf_ids = set(workflow_filter_ids(entities))
    if wf_ids and r.get("workflow") in wf_ids:
        s += 0.3
    return s


def route_and_retrieve(question: str, *, use_text2cypher: bool = True,
                       use_graph_expansion: bool = True) -> EvidencePack:
    intent = classify_intent(question)

    if intent == "out_of_scope":
        return EvidencePack(question, intent, [], [], [], [], [], 0.0, insufficient=True)

    linked = link_entities(question)
    entities = list(linked)
    ambiguous = getattr(linked, "ambiguous", False)

    template_rows = query_by_intent(intent, entities, question)
    _wf_ids = workflow_filter_ids(entities)
    wf_id = _wf_ids[0] if _wf_ids else None
    vector_rows = hybrid_vector_search(question, workflow_id=wf_id, limit=5)
    expand_rows = _graph_expand(entities) if (entities and use_graph_expansion) else []
    pathway_rows, graph_path = _graph_pathway(entities, intent) if use_graph_expansion else ([], [])

    all_rows = template_rows + vector_rows + expand_rows + pathway_rows

    if not all_rows and use_text2cypher and text2cypher_enabled():
        try:
            all_rows.extend(generate_and_execute_text2cypher(question))
        except Exception as e:
            logger.warning(f"Text2Cypher fallback failed: {e}")

    # Rank, dedupe by quote, cap. For dosing/referral/criteria intents, facts
    # of that type outrank generic chunk text (a "DIABETIC KETOACIDOSIS" header
    # chunk must not bury the actual dose fact).
    _intent_boost = {
        "dosing": "dosing",
        "referral": "referral",
        "diagnosis_criteria": "criterion",
        "investigation": "investigation",
    }
    _boost = _intent_boost.get(intent)

    def _rank(r):
        s = _score_row(r, entities)
        if _boost and r.get("fact_type") == _boost:
            s += 2.0
        d = r.get("details") or {}
        # drug-named dose rows whose drug is mentioned in the question rank top
        if intent == "dosing" and d.get("drug"):
            ql = question.lower()
            if str(d["drug"]).lower() in ql:
                s += 5.0
        return -s

    scored = sorted(all_rows, key=_rank)
    facts, chunks, citations = [], [], []
    seen_quotes, seen_cites = set(), set()
    for r in scored:
        quote = (r.get("quote") or r.get("text") or "").strip()
        if not quote or quote in seen_quotes:
            continue
        seen_quotes.add(quote)
        page = r.get("page", 1)
        doc = r.get("doc", "unknown")
        workflow = r.get("workflow", "default")
        chunk_id = r.get("chunk_id", "unknown")
        fact = {
            "quote": quote,
            "page": page,
            "doc": doc,
            "workflow": workflow,
            "chunk_id": chunk_id,
            "fact_type": r.get("fact_type", intent),
            "details": r.get("details", {}),
        }
        if r.get("offline_debug"):
            fact["offline_debug"] = True
        facts.append(fact)
        _chunk = {"chunk_id": chunk_id, "doc_id": doc, "workflow_id": workflow, "page": page, "text": quote}
        if r.get("offline_debug"):
            _chunk["offline_debug"] = True
        chunks.append(_chunk)
        key = (doc, workflow, page)
        if key not in seen_cites:
            seen_cites.add(key)
            citations.append(
                {
                    "doc": doc,
                    "workflow": workflow,
                    "page": page,
                    "citation_str": f"[{str(workflow).upper()}, p. {page}]",
                }
            )
        if len(facts) >= MAX_FACTS:
            break

    entity_score = max([e.get("score", 0.5) for e in entities], default=0.3)
    top_score = _score_row(scored[0], entities) if scored else 0.0
    retrieval_score = min(1.0, top_score)
    confidence = (
        round(0.5 * entity_score + 0.35 * retrieval_score + 0.15 * min(1.0, len(facts) / 3), 3) if facts else 0.0
    )
    if intent == "unknown" and not entities:
        confidence = min(confidence, 0.4)

    insufficient = len(facts) == 0 or confidence < CONFIDENCE_THRESHOLD

    return EvidencePack(
        question,
        intent,
        entities,
        facts,
        chunks,
        citations,
        graph_path=graph_path,
        confidence=confidence,
        insufficient=insufficient,
        ambiguous=ambiguous,
        candidates=getattr(linked, "candidates", []),
    )
