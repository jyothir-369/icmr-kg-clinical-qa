import pytest

from src.graph.neo4j_client import Neo4jClient


def test_neo4j_connectivity_optional():
    client = Neo4jClient()
    try:
        client.verify()
        client.close()
    except Exception:
        pytest.skip("Neo4j not running; skipping integration graph tests.")
