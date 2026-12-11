import json
import os
from typing import Any, Dict, List, Optional

from src.config import logger, settings
from src.graph.neo4j_client import Neo4jClient

_EMBEDDER = None
DEBUG_OFFLINE = os.getenv("DEBUG_OFFLINE", "") == "1"


def get_embedder():
    global _EMBEDDER
    if _EMBEDDER is None:
        try:
            from sentence_transformers import SentenceTransformer

            _EMBEDDER = SentenceTransformer(settings.embedding_model)
        except Exception as e:
            logger.debug(f"Could not load SentenceTransformer: {e}")
    return _EMBEDDER


def search_parsed_chunks(question: str, workflow_id: Optional[str] = None, limit: int = 5) -> List[Dict[str, Any]]:
    q_words = [w.lower() for w in question.split() if len(w) > 2]
    matched = []

    parsed_dir = settings.parsed_dir
    if not parsed_dir.exists():
        return []

    for pf in parsed_dir.glob("*.json"):
        if pf.name == "triage_report.json":
            continue
        try:
            with open(pf, "r", encoding="utf-8") as f:
                data = json.load(f)
                doc_id = data.get("doc_id", "unknown")
                for ch in data.get("chunks", []):
                    w_id = ch.get("workflow_id", "default")
                    if workflow_id and w_id != workflow_id:
                        continue
                    text = ch.get("text", "")
                    text_lower = text.lower()

                    score = sum(1 for w in q_words if w in text_lower)
                    if score > 0 or not q_words:
                        matched.append(
                            {
                                "score": score,
                                "quote": text,
                                "page": ch.get("page", 1),
                                "doc": doc_id,
                                "workflow": w_id,
                                "chunk_id": ch.get("chunk_id", "unknown"),
                                "fact_type": "parsed_chunk",
                            }
                        )
        except Exception as e:
            logger.debug(f"Error reading parsed file {pf}: {e}")

    matched.sort(key=lambda x: x["score"], reverse=True)
    return matched[:limit]


def reciprocal_rank_fusion(
    vector_results: List[Dict[str, Any]], fulltext_results: List[Dict[str, Any]], k: int = 60
) -> List[Dict[str, Any]]:
    scores: Dict[str, float] = {}
    row_map: Dict[str, Dict[str, Any]] = {}

    for rank, r in enumerate(vector_results):
        cid = r.get("chunk_id")
        if not cid:
            continue
        row_map[cid] = r
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)

    for rank, r in enumerate(fulltext_results):
        cid = r.get("chunk_id")
        if not cid:
            continue
        row_map[cid] = r
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)

    sorted_cids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    fused = []
    for cid in sorted_cids:
        row = row_map[cid]
        row["rrf_score"] = scores[cid]
        fused.append(row)
    return fused


def hybrid_vector_search(question: str, workflow_id: Optional[str] = None, limit: int = 5) -> List[Dict[str, Any]]:
    vector_results = []
    fulltext_results = []

    embedder = get_embedder()
    query_embedding = None
    if embedder:
        try:
            query_embedding = embedder.encode(question).tolist()
        except Exception:
            pass

    try:
        client = Neo4jClient(timeout=1.0)
        client.connect()
        client.driver.verify_connectivity()
        with client:
            if query_embedding:
                vec_query = """
                CALL db.index.vector.queryNodes('chunk_embedding_index', $limit, $embedding)
                YIELD node AS ch, score
                WHERE ($workflow_id IS NULL OR ch.workflow_id = $workflow_id)
                RETURN ch.chunk_id AS chunk_id,
                       ch.text AS quote,
                       coalesce(ch.page, 1) AS page,
                       coalesce(ch.doc_id, 'unknown') AS doc,
                       coalesce(ch.workflow_id, 'default') AS workflow,
                       score AS vector_score
                """
                vector_results = client.execute_read(
                    vec_query, {"limit": limit * 2, "embedding": query_embedding, "workflow_id": workflow_id}
                )

            ft_query = """
            CALL db.index.fulltext.queryNodes('chunk_text_fulltext', $query)
            YIELD node AS ch, score
            WHERE ($workflow_id IS NULL OR ch.workflow_id = $workflow_id)
            RETURN ch.chunk_id AS chunk_id,
                   ch.text AS quote,
                   coalesce(ch.page, 1) AS page,
                   coalesce(ch.doc_id, 'unknown') AS doc,
                   coalesce(ch.workflow_id, 'default') AS workflow,
                   score AS fulltext_score
            LIMIT $limit
            """
            clean_q = " ".join([w for w in question.split() if len(w) > 2]) or question
            fulltext_results = client.execute_read(
                ft_query, {"query": clean_q, "limit": limit * 2, "workflow_id": workflow_id}
            )
    except Exception as e:
        logger.debug(f"Neo4j hybrid search skipped (offline): {e}")

    fused = reciprocal_rank_fusion(vector_results, fulltext_results)
    if not fused and DEBUG_OFFLINE:
        # G4/V12: parsed-chunk keyword fallback exists ONLY behind
        # DEBUG_OFFLINE=1 (local debugging). Results are tagged so the
        # verifier reports offline_debug; eval refuses to run under it.
        logger.warning("DEBUG_OFFLINE=1: using parsed-chunk keyword fallback (NOT for evaluation)")
        for r in search_parsed_chunks(question, workflow_id, limit):
            r["offline_debug"] = True
            fused.append(r)

    return fused[:limit]
