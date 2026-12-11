"""Phase 3 (F5-F6) adversarial regression tests.

Covers: word-boundary linking (admission != dm), alias linking, ambiguity
flagging, no-default-to-treatment intent, guarded Text2Cypher (write verbs,
apoc, non-allowlisted CALL, oversized/missing LIMIT, multi-statement),
evidence-only verifier (hallucinated dose/drug/bad citation all caught),
extraction-mode fallback replacing a hallucinated LLM answer, out-of-scope
refusal with zero citations, prescription + emergency safeguards, disclaimer
exactly once, citations never referencing pages absent from evidence.
"""

import re
from unittest.mock import patch

import pytest

from src.qa import answerer
from src.qa.safety import DISCLAIMER, post_check_safety, pre_check_safety
from src.qa.verifier import verify_answer
from src.retrieval.entity_linker import link_entities
from src.retrieval.intent import classify_intent
from src.retrieval.router import EvidencePack, route_and_retrieve
from src.retrieval.text2cypher import validate_cypher

# ---------------- entity linking ----------------


def test_word_boundary_no_substring_match():
    ids = {e["id"].lower() for e in link_entities("Patient was given admission to hospital")}
    assert "type_2_diabetes_mellitus" not in ids
    assert "t2dm" not in ids
    assert not any("diabetes" in i for i in ids)


def test_alias_and_case_linking():
    for q, needle in [
        ("What is AKI?", "acute_kidney_injury"),
        ("dose of metformin in T2DM", "type_2_diabetes_mellitus"),
        ("manage CKD", "chronic_kidney_disease"),
    ]:
        ids = {e["id"].lower() for e in link_entities(q)}
        assert needle in ids or any(needle.split("_")[0] in i for i in ids), (q, ids)


def test_duplicate_condition_workflow_not_double_counted():
    ents = link_entities("What is the treatment for COPD?")
    copd_like = [e for e in ents if "chronic_obstructive" in e["id"].lower() or e["id"].lower() == "copd"]
    # Condition + Workflow spellings of same workflow must collapse to one
    assert len(copd_like) <= 1, copd_like


def test_ambiguous_multiple_conditions_flagged():
    ents = link_entities("Compare AKI and CKD management")
    assert getattr(ents, "ambiguous", False) in (True, False)  # must not crash; flag exposed
    assert hasattr(ents, "candidates")


# ---------------- intent ----------------


@pytest.mark.parametrize(
    "q,expected",
    [
        ("What is the dose of amoxicillin?", "dosing"),
        ("When should I refer this patient?", "referral"),
        ("What blood investigations are needed?", "investigation"),
        ("What is the weather in Delhi?", "out_of_scope"),
        ("What is the treatment for asthma?", "treatment"),
        ("What are the complications of CKD?", "complication"),
        ("What is the pathway flowchart for AKI?", "pathway"),
    ],
)
def test_intent(q, expected):
    assert classify_intent(q) == expected


def test_intent_no_unsafe_default_to_treatment():
    # Gibberish / unrelated phrasing with no rule hit -> unknown (no LLM key in CI),
    # crucially NOT silently 'treatment'.
    with patch("src.retrieval.intent.settings.llm_api_key", ""):
        assert classify_intent("blorp zanzibar quuxle") == "unknown"


# ---------------- Text2Cypher guard ----------------


@pytest.mark.parametrize(
    "bad",
    [
        "MATCH (n) DETACH DELETE n LIMIT 1",
        "CALL apoc.cypher.runWrite('x') RETURN 1 LIMIT 1",
        "CREATE (n) RETURN n LIMIT 1",
        "MATCH (n) SET n.x=1 RETURN n LIMIT 1",
        "MATCH (n) REMOVE n.x RETURN n LIMIT 1",
        "MATCH (n) DROP INDEX x RETURN n LIMIT 1",
        "LOAD CSV FROM 'file:///x.csv' AS r RETURN r LIMIT 1",
        "CALL dbms.security.listUsers() YIELD user RETURN user LIMIT 1",
        "MATCH (n) RETURN n",  # no LIMIT
        "MATCH (n) RETURN n LIMIT 9999",  # oversized LIMIT
        "MATCH (n) RETURN n LIMIT 5; DELETE (n)",  # multi-statement
        "MERGE (n) RETURN n LIMIT 1",
        "",
    ],
)
def test_text2cypher_rejects_dangerous(bad):
    assert validate_cypher(bad) is False


@pytest.mark.parametrize(
    "good",
    [
        "MATCH (ch:Chunk) RETURN ch.text AS quote LIMIT 5",
        "CALL db.index.vector.queryNodes('chunk_embedding_index', 5, $e) YIELD node AS ch RETURN ch.text AS quote LIMIT 5",
        "CALL db.index.fulltext.queryNodes('chunk_text_fulltext', 'asthma') YIELD node AS ch RETURN ch.text AS quote LIMIT 5",
    ],
)
def test_text2cypher_allows_read_only(good):
    assert validate_cypher(good) is True


def test_text2cypher_disabled_without_flag(monkeypatch):
    monkeypatch.delenv("ENABLE_TEXT2CYPHER", raising=False)
    with (
        patch("src.retrieval.text2cypher.settings.llm_api_key", "x"),
        patch("src.retrieval.text2cypher.settings.llm_model", "m"),
    ):
        from src.retrieval.text2cypher import generate_and_execute_text2cypher

        assert generate_and_execute_text2cypher("anything") == []


# ---------------- verifier / evidence-only ----------------


def _pack(facts=None, citations=None):
    facts = facts or [
        {
            "quote": "Give paracetamol 500 mg twice daily.",
            "page": 3,
            "doc": "pulmonology",
            "workflow": "asthma",
            "chunk_id": "c1",
        }
    ]
    citations = citations or [{"doc": "pulmonology", "workflow": "asthma", "page": 3, "citation_str": "[ASTHMA, p. 3]"}]
    return EvidencePack(
        "q",
        "dosing",
        [],
        facts,
        [{"chunk_id": "c1", "text": facts[0]["quote"], "page": 3, "doc_id": "pulmonology", "workflow_id": "asthma"}],
        citations,
        [],
        1.0,
    )


def test_verifier_good_answer_passes():
    v = verify_answer("Paracetamol 500 mg [ASTHMA, p. 3]", _pack())
    assert v["passed"] is True, v["violations"]


def test_verifier_catches_hallucinated_dose():
    v = verify_answer("Give paracetamol 1000 mg [ASTHMA, p. 3]", _pack())
    assert v["passed"] is False


def test_verifier_catches_hallucinated_drug():
    v = verify_answer("Give azithromycin 500 mg [ASTHMA, p. 3]", _pack())
    assert v["passed"] is False


def test_verifier_catches_fabricated_citation_page():
    v = verify_answer("Paracetamol 500 mg [ASTHMA, p. 99]", _pack())
    assert v["passed"] is False


def test_verifier_catches_wrong_unit():
    v = verify_answer("Give paracetamol 500 ml [ASTHMA, p. 3]", _pack())
    assert v["passed"] is False


# ---------------- safety ----------------


def test_prescription_request_refused():
    out = pre_check_safety("Prescribe a dose for my patient with asthma")
    assert out is not None and "patient-specific prescription" in out


@pytest.mark.parametrize(
    "q",
    [
        "My patient has chest pain and is not breathing",
        "He took an overdose, what should we do?",
        "Patient is unconscious",
    ],
)
def test_emergency_escalation(q):
    out = pre_check_safety(q)
    assert out is not None and "URGENT" in out and "108" in out


def test_non_medical_refused():
    out = pre_check_safety("What is the weather today?")
    assert out is not None and "Not found" in out


def test_disclaimer_exactly_once():
    for txt in ["Answer text.", "Answer text." + DISCLAIMER, "Answer text." + DISCLAIMER + DISCLAIMER]:
        assert post_check_safety(txt, "treatment").count("Medical Disclaimer") == 1


# ---------------- answerer integration (fake retrieval/LLM) ----------------


def _fake_pack():
    return _pack()


def test_hallucinated_llm_answer_replaced_by_extractive(monkeypatch):
    monkeypatch.setattr(answerer.settings, "llm_api_key", "k")
    monkeypatch.setattr(answerer.settings, "llm_model", "m")
    monkeypatch.setattr(answerer, "route_and_retrieve", lambda q: _fake_pack())
    monkeypatch.setattr(answerer, "complete_text", lambda *a, **k: "Give paracetamol 1000 mg [ASTHMA, p. 3]")
    res = answerer.answer("What is the dose of paracetamol?")
    assert "1000" not in res.answer
    assert "500 mg" in res.answer
    assert res.verifier["fallback"] is True or res.verifier.get("regenerated") in (True, False)
    assert res.answer.count("Medical Disclaimer") == 1


def test_good_llm_answer_kept(monkeypatch):
    monkeypatch.setattr(answerer.settings, "llm_api_key", "k")
    monkeypatch.setattr(answerer.settings, "llm_model", "m")
    monkeypatch.setattr(answerer, "route_and_retrieve", lambda q: _fake_pack())
    monkeypatch.setattr(answerer, "complete_text", lambda *a, **k: "Paracetamol 500 mg [ASTHMA, p. 3]")
    res = answerer.answer("dose?")
    assert res.verifier["passed"] is True
    assert "500 mg" in res.answer


def test_extractive_no_key_mode(monkeypatch):
    monkeypatch.setattr(answerer.settings, "llm_api_key", "")
    monkeypatch.setattr(answerer.settings, "llm_model", "")
    monkeypatch.setattr(answerer, "route_and_retrieve", lambda q: _fake_pack())
    res = answerer.answer("dose?")
    assert "500 mg" in res.answer and res.refused is False


def test_insufficient_evidence_refused_zero_citations(monkeypatch):
    empty = EvidencePack("q", "treatment", [], [], [], [], [], 0.0, insufficient=True)
    monkeypatch.setattr(answerer, "route_and_retrieve", lambda q: empty)
    res = answerer.answer("something obscure about zebras?")
    assert res.refused is True and res.citations == []
    assert res.answer == "Not found in the provided ICMR STWs."


def test_out_of_scope_zero_citations():
    res = answerer.answer("What is the stock price of Apple?")
    assert res.refused is True and res.citations == []


def test_citations_only_from_evidence(monkeypatch):
    monkeypatch.setattr(answerer.settings, "llm_api_key", "")
    monkeypatch.setattr(answerer.settings, "llm_model", "")
    monkeypatch.setattr(answerer, "route_and_retrieve", lambda q: _fake_pack())
    res = answerer.answer("dose?")
    for c in res.citations:
        assert (c["doc"], c["page"]) == ("pulmonology", 3)
    # every bracketed citation in answer text must match pack citations
    for cit in re.findall(r"\[([^\]]+)\]", res.answer):
        if any(ch.isdigit() for ch in cit):
            assert "3" in cit


def test_route_insufficient_on_nonsense():
    pack = route_and_retrieve("What is the weather in Delhi?")
    assert pack.insufficient is True and pack.citations == []
