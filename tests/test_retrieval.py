from src.retrieval.entity_linker import link_entities
from src.retrieval.intent import classify_intent
from src.retrieval.text2cypher import validate_cypher


def test_entity_linker_word_boundary():
    # "admission" contains substring "dm", but word boundary should prevent matching "dm" (Type 2 Diabetes / DM)
    entities = link_entities("Patient got admission in hospital")
    matched_ids = [e["id"] for e in entities]
    assert "type_2_diabetes_mellitus" not in matched_ids
    assert "t2dm" not in matched_ids

    # AKI alias test
    entities_aki = link_entities("Patient has acute kidney injury or aki")
    matched_ids_aki = [e["id"] for e in entities_aki]
    assert "acute_kidney_injury" in matched_ids_aki or any("aki" in str(e).lower() for e in matched_ids_aki)


def test_intent_classification():
    assert classify_intent("What is the dose of amoxicillin?") == "dosing"
    assert classify_intent("When should I refer this patient?") == "referral"
    assert classify_intent("What blood investigations are needed?") == "investigation"
    assert classify_intent("What is the weather in Delhi?") == "out_of_scope"
    assert classify_intent("What is the treatment for asthma?") == "treatment"


def test_text2cypher_validator():
    # Valid query
    valid_q = "MATCH (ch:Chunk) RETURN ch.text AS quote, ch.page AS page LIMIT 5"
    assert validate_cypher(valid_q) is True

    # Invalid queries containing dangerous DDL/DML
    assert validate_cypher("MATCH (n) DETACH DELETE n LIMIT 5") is False
    assert validate_cypher("CREATE (n:Test) RETURN n LIMIT 1") is False
    assert validate_cypher("CALL apoc.cypher.runWrite('...') RETURN 1 LIMIT 1") is False
    assert validate_cypher("MATCH (ch:Chunk) RETURN ch.text") is False  # Missing LIMIT
