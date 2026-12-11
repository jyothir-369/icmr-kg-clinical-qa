import pytest

from src.config import settings


def test_neo4j_connection():
    try:
        from neo4j import GraphDatabase

        driver = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))
        driver.verify_connectivity()
        driver.close()
    except Exception as e:
        pytest.skip(f"Neo4j not available: {e}")
