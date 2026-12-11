"""Live end-to-end (docker compose) acceptance: skipped unless Neo4j is up."""

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.graph.neo4j_client import get_client

client = TestClient(app, raise_server_exceptions=False)


def _neo4j_up():
    try:
        get_client(timeout=2.0).verify()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _neo4j_up(), reason="Neo4j not reachable (docker compose up neo4j first)")


def test_live_health_connected():
    r = client.get("/health")
    assert r.json()["neo4j"] == "connected" and r.json()["status"] == "healthy"


def test_live_stats_nonempty():
    r = client.get("/stats").json()
    assert r["source"] == "neo4j" and r["total_nodes"] > 0, r


def test_live_ask_returns_evidence():
    r = client.post("/ask", json={"question": "What is acute kidney injury?"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["answer"] and d["evidence"] and d["citations"], d


def test_live_ask_refusal_zero_citations():
    r = client.post("/ask", json={"question": "What is the weather in Delhi?"})
    d = r.json()
    assert d["refused"] is True and d["citations"] == []


def test_live_subgraph_nonempty():
    r = client.get("/graph/subgraph?condition=aki").json()
    assert r["nodes"] and r["edges"], r
