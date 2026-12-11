import json
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.api.deps import get_answer_fn, get_neo4j_client
from src.config import logger, settings
from src.graph.neo4j_client import close_shared_driver, get_client
from src.qa.safety import DISCLAIMER


def _neo4j_labels(client):
    labels = [
        "Document",
        "Workflow",
        "Condition",
        "Chunk",
        "Drug",
        "Dosing",
        "Symptom",
        "Sign",
        "Investigation",
        "Treatment",
        "Referral",
        "Complication",
        "RiskFactor",
        "Criterion",
        "Step",
        "Decision",
        "CareLevel",
        "Reference",
    ]
    counts = {}
    for l in labels:
        res = client.execute_read(f"MATCH (n:{l}) RETURN count(n) AS cnt")
        counts[l] = res[0]["cnt"] if res else 0
    return counts


def _parsed_fallback():
    parsed_files = []
    if settings.parsed_dir.exists():
        parsed_files = [
            f
            for f in settings.parsed_dir.glob("*.json")
            if not f.name.endswith("_debug.md") and f.name != "triage_report.json"
        ]
    wfs, specs = 0, []
    for pf in parsed_files:
        try:
            with open(pf, "r", encoding="utf-8") as f:
                data = json.load(f)
                spec = data.get("specialty")
                if spec and spec not in specs:
                    specs.append(spec)
                wfs += len(data.get("workflows", []) or [])
        except Exception:
            pass
    return wfs, specs


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.neo4j_ok = False
    try:
        client = get_client(timeout=2.0)
        client.verify()
        app.state.neo4j_ok = True
        logger.info("Neo4j connection verified successfully.")
    except Exception as e:
        logger.warning(f"Neo4j startup verification warning (api still serves parsed fallback): {e}")
    try:
        from src.retrieval.vector import get_embedder

        get_embedder()
        logger.info("Embedding model initialized (or unavailable; vector search degrades gracefully).")
    except Exception as e:
        logger.warning(f"Embedding model initialization warning: {e}")
    yield
    logger.info("Shutting down API lifespan...")
    close_shared_driver()


app = FastAPI(title="ICMR KG Clinical Q&A API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)


class AskResponse(BaseModel):
    answer: str
    citations: List[Dict[str, Any]]
    evidence: List[Dict[str, Any]]
    graph_path: List[Dict[str, Any]]
    intent: str
    entities: List[Dict[str, Any]]
    confidence: float
    verifier: Dict[str, Any]
    refused: bool
    disclaimer: str
    latency_ms: float
    request_id: str


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    if isinstance(exc, HTTPException):
        raise exc
    rid = getattr(request.state, "request_id", "unknown")
    logger.error(f"[{rid}] Unhandled error on {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(status_code=500, content={"detail": "Internal server error.", "request_id": rid})


@app.get("/health")
def health_check(client=Depends(get_neo4j_client)):
    neo4j_status = "unreachable"
    try:
        client.verify()
        neo4j_status = "connected"
    except Exception as e:
        logger.debug(f"health: neo4j unreachable: {e}")
    degraded = neo4j_status != "connected"
    return {
        "status": "degraded" if degraded else "healthy",
        "neo4j": neo4j_status,
        "llm_configured": bool(settings.llm_api_key and settings.llm_model),
        "checks": {"neo4j": neo4j_status},
    }


@app.get("/stats")
def get_stats(client=Depends(get_neo4j_client)):
    try:
        client.verify()
        counts = _neo4j_labels(client)
        rels = client.execute_read("MATCH ()-[r]->() RETURN type(r) AS rel, count(r) AS cnt")
        rel_counts = {str(r["rel"]): r["cnt"] for r in rels}
        wfs, specs = _parsed_fallback()
        return {
            "workflows_count": counts.get("Workflow", 0),
            "specialties": specs,
            "nodes_count": counts,
            "relationships_count": rel_counts,
            "total_nodes": sum(counts.values()),
            "total_relationships": sum(rel_counts.values()),
            "source": "neo4j",
            "status": "operational",
        }
    except Exception as e:
        logger.warning(f"/stats falling back to parsed files (neo4j unavailable): {e}")
        wfs, specs = _parsed_fallback()
        return {
            "workflows_count": wfs,
            "specialties": specs,
            "nodes_count": {},
            "relationships_count": {},
            "total_nodes": 0,
            "total_relationships": 0,
            "source": "parsed_fallback",
            "status": "degraded_neo4j_unreachable",
        }


@app.get("/graph/subgraph")
def get_subgraph(condition: Optional[str] = None, limit: int = 200, client=Depends(get_neo4j_client)):
    limit = max(1, min(limit, 1000))
    try:
        client.verify()
        query = """
        MATCH (c:Condition)
        WHERE $condition IS NULL OR toLower(coalesce(c.id,'')) CONTAINS toLower($condition)
                                     OR toLower(coalesce(c.name,'')) CONTAINS toLower($condition)
        OPTIONAL MATCH (c)-[r]->(n)
        RETURN coalesce(c.id, c.name) AS cid, coalesce(c.name, c.id) AS cname,
               labels(n) AS nlabels, coalesce(n.id, n.name, n.chunk_id) AS nid,
               coalesce(n.name, n.id, n.chunk_id) AS nname, type(r) AS rel
        LIMIT $limit
        """
        rows = client.execute_read(query, {"condition": condition, "limit": limit})
    except Exception as e:
        logger.warning(f"/graph/subgraph neo4j unavailable: {e}")
        return {"nodes": [], "edges": [], "source": "unavailable", "status": "degraded_neo4j_unreachable"}
    nodes, edges, seen = [], [], set()
    for r in rows:
        cid = r.get("cid")
        cname = r.get("cname") or cid
        if cid and cid not in seen:
            seen.add(cid)
            nodes.append({"id": cid, "label": cname, "group": "condition"})
        if r.get("nid"):
            nid = str(r["nid"])
            if nid not in seen:
                seen.add(nid)
                nodes.append(
                    {
                        "id": nid,
                        "label": str(r.get("nname") or nid),
                        "group": (r.get("nlabels") or ["entity"])[0].lower(),
                    }
                )
            if cid:
                edges.append({"from": cid, "to": nid, "label": r.get("rel") or ""})
    return {"nodes": nodes, "edges": edges, "source": "neo4j", "status": "operational"}


@app.post("/ask", response_model=AskResponse)
def ask_question(req: AskRequest, request: Request, answer_fn=Depends(get_answer_fn)):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    start_time = time.time()
    try:
        res = answer_fn(req.question)
    except Exception as e:
        logger.error(f"[{request_id}] Error handling /ask request: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error. Request ID: {request_id}")
    latency = (time.time() - start_time) * 1000
    return AskResponse(
        answer=res.answer,
        citations=res.citations,
        evidence=res.evidence,
        graph_path=res.graph_path,
        intent=res.intent,
        entities=res.entities,
        confidence=res.confidence,
        verifier=res.verifier,
        refused=res.refused,
        disclaimer=DISCLAIMER.strip(),
        latency_ms=round(latency, 2),
        request_id=request_id,
    )
