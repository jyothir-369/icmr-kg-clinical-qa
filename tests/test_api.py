from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json()


def test_stats_endpoint():
    response = client.get("/stats")
    assert response.status_code == 200
    assert "workflows_count" in response.json()


def test_ask_endpoint_valid():
    response = client.post("/ask", json={"question": "What is acute kidney injury?"})
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "citations" in data
    assert "intent" in data
    assert "latency_ms" in data
    assert "request_id" in data
