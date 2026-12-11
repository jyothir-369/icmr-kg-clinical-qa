from unittest.mock import patch

from src.extraction.extractor import normalize, verify_grounding
from src.schema.models import Provenance


def test_normalization_and_grounding():
    chunk = "Patient presents with acute-onset oliguria and fever."
    quote1 = "acute-onset oliguria"
    quote2 = "acute onset  oliguria"  # whitespace/hyphen variant
    quote3 = "fabricated quote"

    assert normalize(quote1) in normalize(chunk)
    assert normalize(quote2) in normalize(chunk)
    assert normalize(quote3) not in normalize(chunk)

    prov = Provenance(doc_id="aki", workflow_id="aki", page=1, chunk_id="aki_p1_0")
    fact_valid = {"source_quote": "acute-onset oliguria", "name": "oliguria", "provenance": prov.model_dump()}
    fact_invalid = {"source_quote": "fabricated quote", "name": "fabricated", "provenance": prov.model_dump()}

    assert verify_grounding(fact_valid, chunk, "aki", "aki") is True
    assert verify_grounding(fact_invalid, chunk, "aki", "aki") is False


def test_extraction_with_fake_llm(tmp_path):
    with patch("src.extraction.extractor.complete_json") as mock_complete_json:
        mock_complete_json.return_value = {
            "symptoms": [{"name": "fever", "source_quote": "fever"}],
            "treatments": [],
            "investigations": [],
            "dosings": [],
            "referrals": [],
            "complications": [],
            "risk_factors": [],
            "signs": [],
        }
        from src.extraction.extractor import extract_chunk_facts

        chunk = {
            "chunk_id": "test_c0",
            "doc_id": "test_doc",
            "workflow_id": "test_wf",
            "page": 1,
            "section_type": "when_to_suspect",
            "text": "Patient has high grade fever and chills.",
        }
        res = extract_chunk_facts(chunk, "test_doc")
        assert len(res["symptoms"]) == 1
        assert res["symptoms"][0]["name"] == "fever"
        assert res["symptoms"][0]["source_quote"] == "fever"
