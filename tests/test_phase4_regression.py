"""F7 deployment-acceptance regression tests (mocked pipeline).

Covers: shared-driver singleton, /ask invokes answer() exactly once,
truthful /health (degraded when Neo4j down, healthy when up), sanitized
500s (no exception text leaked), CORS echo from env origins, /stats truth,
and /graph/subgraph shape. Live-Neo4j checks are in test_phase4_live.py
(skipped when Neo4j is down) — these run anywhere.
"""

import pytest
from fastapi.testclient import TestClient

from src.api.deps import get_answer_fn, get_neo4j_client
from src.api.main import app
from src.config import settings
from src.graph import neo4j_client as nc


class _FakeClient:
    def __init__(self, ok=True):
        self.ok = ok
        self.calls = []

    def verify(self):
        if not self.ok:
            raise RuntimeError("SECRET-DOWN-DETAIL connection refused at bolt://internal:7687")

    def execute_read(self, query, parameters=None):
        self.calls.append(query)
        if "RETURN type(r)" in query:
            return [{"rel": "SUPPORTED_BY", "cnt": 5}]
        if "count(n)" in query:
            return [{"cnt": 3}]
        return [
            {
                "cid": "aki",
                "cname": "Acute Kidney Injury",
                "nlabels": ["Symptom"],
                "nid": "s1",
                "nname": "Oliguria",
                "rel": "PRESENTS_WITH",
            }
        ]


@pytest.fixture
def client():
    c = TestClient(app, raise_server_exceptions=False)
    yield c
    app.dependency_overrides.clear()


def _override(client_obj, answer_fn=None):
    app.dependency_overrides[get_neo4j_client] = lambda: client_obj
    if answer_fn is not None:
        app.dependency_overrides[get_answer_fn] = lambda: answer_fn


def test_shared_driver_is_singleton():
    a = nc.get_client()
    b = nc.get_client()
    assert a is not b  # facades differ...
    a.connect()
    b.connect()
    assert a.driver is b.driver  # ...but the driver is SHARED (one pool)
    nc.close_shared_driver()
    assert nc._DRIVER is None


def test_ask_invokes_answer_exactly_once(client):
    calls = {"n": 0}

    def fake_answer(q):
        calls["n"] += 1
        from src.qa.answerer import AnswerResult

        return AnswerResult(
            answer="A [AKI, p. 6]",
            citations=[{"doc": "n", "workflow": "aki", "page": 6}],
            evidence=[{"quote": "x", "page": 6, "doc": "n", "workflow": "aki", "chunk_id": "c"}],
            intent="definition",
            entities=[],
            graph_path=[],
            confidence=0.9,
            refused=False,
            verifier={"passed": True, "violations": []},
        )

    _override(_FakeClient(ok=True), fake_answer)
    r = client.post("/ask", json={"question": "What is AKI?"})
    assert r.status_code == 200, r.text
    assert calls["n"] == 1
    assert r.json()["answer"].startswith("A ")


def test_health_truthful_down_and_up(client):
    _override(_FakeClient(ok=False))
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "degraded" and r.json()["neo4j"] == "unreachable"
    _override(_FakeClient(ok=True))
    r = client.get("/health")
    assert r.json()["status"] == "healthy" and r.json()["neo4j"] == "connected"


def test_stats_truthful_neo4j_and_fallback(client):
    _override(_FakeClient(ok=True))
    r = client.get("/stats").json()
    assert r["source"] == "neo4j" and r["nodes_count"]["Workflow"] == 3
    assert r["total_relationships"] == 5
    _override(_FakeClient(ok=False))
    r = client.get("/stats").json()
    assert r["source"] == "parsed_fallback" and r["status"].startswith("degraded")


def test_subgraph_shape(client):
    _override(_FakeClient(ok=True))
    r = client.get("/graph/subgraph?condition=aki").json()
    ids = {n["id"] for n in r["nodes"]}
    assert "aki" in ids and "s1" in ids
    assert r["edges"] and r["edges"][0]["label"] == "PRESENTS_WITH"


def test_ask_error_is_sanitized(client):
    def boom(q):
        raise RuntimeError("SECRET-DB-DETAIL password=hunter2 at bolt://internal")

    _override(_FakeClient(ok=True), boom)
    r = client.post("/ask", json={"question": "What is AKI?"})
    assert r.status_code == 500
    assert "SECRET-DB-DETAIL" not in r.text and "hunter2" not in r.text
    assert "request_id" in r.text.lower() or "Request ID" in r.text


def test_cors_reflects_env_origins(client):
    _override(_FakeClient(ok=True))
    origin = settings.cors_origins[0]
    r = client.get("/health", headers={"Origin": origin})
    assert r.headers.get("access-control-allow-origin") == origin
    r2 = client.get("/health", headers={"Origin": "http://evil.example.com"})
    assert r2.headers.get("access-control-allow-origin") != "http://evil.example.com"


def test_ask_validates_length(client):
    _override(_FakeClient(ok=True), lambda q: None)
    r = client.post("/ask", json={"question": "x" * 501})
    assert r.status_code == 422
