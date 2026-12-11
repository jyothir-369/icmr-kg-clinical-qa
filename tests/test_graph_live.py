"""Live Neo4j graph tests (G3).

Skipped ONLY when CI_NO_NEO4J=1. Unreachable without it -> FAIL loudly.
Also covers: loader requires explicit --reset/--append, validate exit 2
unreachable is covered by fixture fail, mutation-in-tx must make live
validation fail (then rollback via append load).
"""
import os

import pytest

pytestmark = pytest.mark.skipif(os.getenv("CI_NO_NEO4J") == "1", reason="CI_NO_NEO4J=1 set")

@pytest.fixture(scope="module")
def live_client():
    from src.graph.neo4j_client import Neo4jClient
    client = Neo4jClient()
    try:
        client.verify()
    except Exception as e:
        pytest.fail(f"Neo4j unreachable and CI_NO_NEO4J not set: {e}")
    return client

def test_live_graph_validates(live_client):
    from src.graph.validate import live_failures, validate_live
    live = validate_live(live_client)
    assert not live_failures(live), live_failures(live)

def test_live_counts_nonempty(live_client):
    rows = live_client.execute_read("MATCH (n) RETURN count(n) AS cnt")
    assert rows and rows[0]["cnt"] > 100

def test_live_mutation_caught_and_restored(live_client):
    """Delete one SUPPORTED_BY in tx -> live_failures non-empty -> append restores."""
    from src.graph.validate import live_failures, validate_live
    def _delete(tx):
        tx.run("MATCH (f)-[r:SUPPORTED_BY]->(:Chunk) WITH r LIMIT 1 DELETE r").consume()
    live_client.run_in_transaction(_delete)
    try:
        fails = live_failures(validate_live(live_client))
        assert fails, "mutation not caught by live validation"
    finally:
        from src.graph.loader import load_graph
        load_graph(reset=False)
    assert not live_failures(validate_live(live_client))

def test_loader_requires_explicit_mode():
    from src.graph.loader import load_graph
    with pytest.raises(ValueError):
        load_graph()
