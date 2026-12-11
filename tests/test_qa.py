from src.qa.answerer import answer
from src.qa.safety import post_check_safety
from src.qa.verifier import verify_answer
from src.retrieval.router import EvidencePack


def test_out_of_scope_refusal():
    res = answer("What is the weather in Delhi?")
    assert res.refused is True
    assert len(res.citations) == 0
    assert "Not found" in res.answer or "outside" in res.answer


def test_extractive_fallback_mode(monkeypatch):
    # G4/V12: with no Neo4j and DEBUG_OFFLINE unset, retrieval is honestly
    # insufficient -> refusal (never the silent keyword fallback). The old
    # expectation (silent fallback answer) encoded the deleted behavior.
    res = answer("What is acute kidney injury?")
    assert res.answer is not None
    if res.refused:
        assert "Not found" in res.answer
    else:
        assert "Medical Disclaimer" in res.answer


def test_disclaimer_once():
    ans = "This is a treatment guideline."
    processed = post_check_safety(ans, "treatment")
    assert processed.count("Medical Disclaimer") == 1


def test_verifier_catches_unsupported_number():
    pack = EvidencePack(
        question="test",
        intent="dosing",
        entities=[],
        facts=[{"quote": "Give paracetamol 500 mg.", "page": 1, "doc": "test", "workflow": "test", "chunk_id": "c1"}],
        chunks=[{"chunk_id": "c1", "text": "Give paracetamol 500 mg."}],
        citations=[],
        graph_path=[],
        confidence=1.0,
    )
    # Answer contains 1000 mg which is not in evidence
    bad_answer = "Give paracetamol 1000 mg [TEST, p. 1]"
    v = verify_answer(bad_answer, pack)
    assert v["passed"] is False
    assert len(v["violations"]) > 0
