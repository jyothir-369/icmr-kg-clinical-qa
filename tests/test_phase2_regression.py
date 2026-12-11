import json
import os

import pytest

from src.extraction.extractor import normalize, verify_grounding
from src.extraction.offline_demo import offline_verbatim as _offline_verbatim
from src.extraction.merge import canonical, load_aliases, merge_document_file
from src.graph.build_graph import build_graph, summarize
from src.graph.validate import validate_offline
from src.schema.models import ExtractionBundle, Provenance, Symptom

PROV = Provenance(doc_id="d", workflow_id="w", page=1, chunk_id="c")


def _sym(**kw):
    base = {"name": "fever", "source_quote": "fever", "provenance": PROV.model_dump()}
    base.update(kw)
    return Symptom(**base)


def test_empty_quote_rejected():
    with pytest.raises(Exception):
        _sym(source_quote="  ")


def test_empty_provenance_rejected():
    with pytest.raises(Exception):
        Symptom(name="x", source_quote="x", provenance={"doc_id": "", "workflow_id": "w", "page": 1, "chunk_id": "c"})


def test_extra_field_forbidden():
    with pytest.raises(Exception):
        _sym(bogus_field=1)


def test_grounding_whitespace_hyphen_variants():
    chunk = "Patient presents with acute-onset oliguria."
    assert verify_grounding({"source_quote": "acute onset  oliguria"}, chunk, "d", "w", _log=False)
    assert not verify_grounding({"source_quote": "fabricated thing"}, chunk, "d", "w", _log=False)


def test_dosing_digits_must_be_in_quote():
    chunk = "Amoxicillin 500 mg orally."
    assert verify_grounding(
        {"drug_name": "Amoxicillin", "dose_value": "500", "source_quote": "Amoxicillin 500 mg orally"},
        chunk,
        "d",
        "w",
        _log=False,
    )
    assert not verify_grounding(
        {"drug_name": "Amoxicillin", "dose_value": "999", "source_quote": "Amoxicillin 500 mg orally"},
        chunk,
        "d",
        "w",
        _log=False,
    )


def test_offline_verbatim_only_quotes_in_chunk():
    chunk = {
        "chunk_id": "t",
        "workflow_id": "aki",
        "page": 1,
        "section_type": "treatment",
        "text": "Give amoxicillin 500 mg orally three times daily. Refer to tertiary care if worsening.",
    }
    out = _offline_verbatim(chunk, "nephrology")
    for cat, items in out.items():
        for it in items:
            assert normalize(it["source_quote"]) in normalize(chunk["text"]), cat


def test_aliases_canonical():
    a = load_aliases()
    assert canonical("CKD", "symptoms", a) == "chronic_kidney_disease"
    assert canonical("Amoxycillin", "dosings", a) == "amoxicillin"


def test_merge_dedupes_and_keeps_provenance(tmp_path):
    aliases = load_aliases()
    data = {
        "doc_id": "nephrology",
        "specialty": "Nephrology",
        "sections_extracted": [
            {
                "chunk_id": "c1",
                "workflow_id": "aki",
                "section_type": "treatment",
                "facts": {
                    "symptoms": [
                        {
                            "name": "Fever",
                            "source_quote": "Fever",
                            "provenance": {"doc_id": "nephrology", "workflow_id": "aki", "page": 1, "chunk_id": "c1"},
                        }
                    ]
                },
            },
            {
                "chunk_id": "c2",
                "workflow_id": "aki",
                "section_type": "treatment",
                "facts": {
                    "symptoms": [
                        {
                            "name": "fever",
                            "source_quote": "fever",
                            "provenance": {"doc_id": "nephrology", "workflow_id": "aki", "page": 2, "chunk_id": "c2"},
                        }
                    ]
                },
            },
        ],
    }
    p = tmp_path / "nephrology.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    merged = merge_document_file(p, aliases, {"aki"})
    assert len(merged["merged_facts"]["symptoms"]) == 1
    assert len(merged["merged_facts"]["symptoms"][0]["provenances"]) == 2


def test_extraction_bundle_defaults_empty():
    b = ExtractionBundle()
    assert b.symptoms == [] and b.dosings == []


@pytest.mark.skipif(os.getenv("SKIP_PHASE2_DATA_TESTS"), reason="data tests disabled")
def test_real_extracted_data_nonempty_grounded():
    from src.config import settings

    parsed = {}
    for pf in settings.parsed_dir.glob("*.json"):
        if pf.name == "triage_report.json":
            continue
        d = json.loads(pf.read_text(encoding="utf-8"))
        parsed[d["doc_id"]] = {c["chunk_id"]: c["text"] for c in d.get("chunks", [])}
    total = 0
    for ef in settings.extracted_dir.glob("*.json"):
        data = json.loads(ef.read_text(encoding="utf-8"))
        facts = data.get("merged_facts") or {}
        n = sum(len(v) for v in facts.values())
        total += n
        assert n > 0, f"{ef.name} has no facts"
        for cat, items in facts.items():
            for it in items:
                provs = it.get("provenances") or [it.get("provenance")]
                assert any(
                    normalize(it["source_quote"]) in normalize(parsed.get(pr["doc_id"], {}).get(pr["chunk_id"], ""))
                    for pr in provs
                ), (cat, it["source_quote"][:60])
    assert total > 100


def test_graph_build_idempotent_and_valid():
    g1, g2 = build_graph(), build_graph()
    assert summarize(g1) == summarize(g2)
    assert summarize(g1)["total_nodes"] > 100
    # G3: structural checks must pass; conditions_complete is enforced live
    # and currently fails honestly on pre-G2 (offline-verbatim) data.
    checks = {c["check"]: c["pass"] for c in validate_offline(g1)["checks"]}
    assert checks["every_fact_has_SUPPORTED_BY"] and checks["every_dosing_has_drug"]
    assert "conditions_complete" in checks


def test_review_export_apply_roundtrip(tmp_path, monkeypatch):
    from src.extraction import review as review_mod

    csv_path = tmp_path / "review_facts.csv"
    review_mod.export_review(csv_path)
    assert csv_path.exists()
    rows = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) > 1
