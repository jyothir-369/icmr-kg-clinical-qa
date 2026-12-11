"""Shared FastAPI dependencies: one Neo4j client + one answer() call per
request. Tests override ``get_answer_fn`` / ``get_neo4j_client`` via
``app.dependency_overrides`` so the exactly-once property is provable."""

from src.graph.neo4j_client import get_client
from src.qa.answerer import answer as _answer


def get_neo4j_client():
    return get_client(timeout=2.0)


def get_answer_fn():
    return _answer
