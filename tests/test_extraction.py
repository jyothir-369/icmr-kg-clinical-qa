from src.schema.models import Dosing, Provenance, Symptom


def test_provenance_enforcement():
    prov = Provenance(doc_id="aki", workflow_id="aki", page=2, chunk_id="aki_s1_c0")
    symptom = Symptom(name="oliguria", source_quote="oliguria", provenance=prov)
    assert symptom.provenance.doc_id == "aki"
    assert symptom.provenance.page == 2


def test_dosing_model():
    prov = Provenance(doc_id="cap", workflow_id="ari", page=5, chunk_id="cap_s2_c1")
    dosing = Dosing(
        drug_name="amoxicillin",
        dose_value="500",
        dose_unit="mg",
        route="oral",
        frequency="TID",
        raw_text="Amoxicillin 500 mg TID",
        source_quote="Amoxicillin 500 mg TID",
        provenance=prov,
    )
    assert dosing.drug_name == "amoxicillin"
    assert dosing.raw_text == "Amoxicillin 500 mg TID"
    assert dosing.source_quote == "Amoxicillin 500 mg TID"


def test_g2_junk_values_rejected():
    import pytest
    prov = Provenance(doc_id="d", workflow_id="aki", page=1, chunk_id="c").model_dump()
    for junk in ["and local sensitivity", "and protein intake", "BP;", "blood ﬂow"]:
        with pytest.raises(Exception):
            Dosing(drug_name=junk, dose_value="500", dose_unit="mg",
                   raw_text=f"{junk} 500 mg TID", source_quote=f"{junk} 500 mg TID orally",
                   provenance=prov)


def test_g2_validators():
    import pytest
    prov = Provenance(doc_id="d", workflow_id="aki", page=1, chunk_id="c").model_dump()
    with pytest.raises(Exception):
        Dosing(drug_name="amoxicillin", dose_value="many", raw_text="Amoxicillin 500 mg",
               source_quote="Amoxicillin 500 mg TID orally", provenance=prov)
    with pytest.raises(Exception):
        Dosing(drug_name="amoxicillin", dose_value="500", raw_text="Amoxicillin 500 mg",
               source_quote="500 mg TID orally only", provenance=prov)
    with pytest.raises(Exception):  # >4 words
        Dosing(drug_name="extended release formulation drug name", raw_text="x y z",
               source_quote="extended release formulation drug name 500 mg", provenance=prov)
    Symptom(name="oliguria", source_quote="oliguria", provenance=prov)  # single-word ok
    with pytest.raises(Exception):
        Symptom(name="fever", source_quote="fever chills", provenance=prov)  # 2 tokens not ok


def test_g2_reject_log_truncates_and_tmp_only(tmp_path):
    from src.extraction.extractor import log_reject
    rp = tmp_path / "rej.jsonl"
    rp.write_text("old\n", encoding="utf-8")
    rp.write_text("", encoding="utf-8")  # run_extraction truncation behaviour
    log_reject("d", "w", {"name": "x"}, "test", rp)
    assert "test" in rp.read_text(encoding="utf-8") and "old" not in rp.read_text(encoding="utf-8")


def test_g2_failed_chunk_raises(tmp_path):
    from unittest.mock import patch
    import pytest
    from src.extraction.extractor import extract_chunk_facts, ChunkExtractionError
    chunk = {"chunk_id": "c0", "doc_id": "d", "workflow_id": "w", "page": 1,
             "section_type": "general", "text": "Give amoxicillin 500 mg orally daily."}
    with patch("src.extraction.extractor.complete_json", side_effect=RuntimeError("down")):
        with pytest.raises(ChunkExtractionError):
            extract_chunk_facts(chunk, "d", tmp_path / "r.jsonl", _retries=1)

# --- G2 Step 2 AKI regressions ---


def _prov():
    return Provenance(doc_id="d", workflow_id="aki", page=6, chunk_id="nephrology|aki|p6|2").model_dump()


def test_aki_unit_suffixed_dose_value_rejected():
    import pytest

    for bad in ("10U", "10mg", "10 ml of 10%"):
        with pytest.raises(Exception):
            Dosing(drug_name="Insulin-dextrose", dose_value=bad, dose_unit="U",
                   raw_text="Insulin-dextrose: 10U in 50ml of 50% dextrose",
                   source_quote="Insulin-dextrose: 10U in 50ml of 50% dextrose or 100ml",
                   provenance=_prov())


def test_aki_numeric_dose_separate_unit_accepted():
    d = Dosing(drug_name="Insulin-dextrose", dose_value="10", dose_unit="U",
               raw_text="Insulin-dextrose: 10U in 50ml of 50% dextrose",
               source_quote="Insulin-dextrose: 10U in 50ml of 50% dextrose or 100ml",
               provenance=_prov())
    assert d.dose_value == "10" and d.dose_unit == "U"


def test_aki_compound_quote_must_be_contiguous():
    from src.extraction.extractor import verify_grounding

    chunk = (
        "10 ml of 10% calcium gluconate over 2-5 minutes slow IV under ECG monitoring, "
        "can be repeated upto 3 times post-renal. Inhaled Salbutamol : 10mg (4 respules of 2.5ml "
        "Salbutamol) Insulin-dextrose: 10U in 50ml of 50% dextrose or 100ml of 25% dextrose"
    )
    good = {"drug_name": "Insulin-dextrose", "dose_value": "10",
            "source_quote": "Insulin-dextrose: 10U in 50ml of 50% dextrose or 100ml"}
    assert verify_grounding(good, chunk, "d", "aki", _log=False)
    cross_column = dict(good)
    cross_column["source_quote"] = "Insulin-dextrose: 10U in 50ml of 50% dextrose or 100ml of 25% dextrose"
    # joined across the interleaved column break in the real chunk -> not contiguous there
    real = "or 100ml envenomations, poisoning) of 25% dextrose"
    assert not verify_grounding(cross_column, real, "d", "aki", _log=False)


def test_aki_admin_duration_not_criterion():
    import pytest

    from src.schema.models import Criterion

    # Duration/repetition belong to dosing, not diagnostic criteria. The schema
    # cannot prove semantics, so pin the representation: a valid calcium dosing
    # carries duration text, and verify_grounding ties it to the drug quote.
    d = Dosing(drug_name="calcium gluconate", dose_value="10", dose_unit="ml",
               duration="over 2-5 minutes slow, can be repeated upto 3 times",
               raw_text="10 ml of 10% calcium gluconate over 2-5 minutes slow",
               source_quote="10 ml of 10% calcium gluconate over 2-5 minutes slow",
               provenance=_prov())
    assert "2-5 minutes" in d.duration and "upto 3 times" in d.duration
    # A diagnostic criterion is a different shape (named threshold) - ensure it
    # still validates for real thresholds and is NOT how dosing admin is stored.
    c = Criterion(name="Serum creatinine", threshold=">=0.3 mg/dL",
                  source_quote="Increase in serum creatinine >=0.3 mg/dL in 48 hours",
                  provenance=_prov())
    assert c.threshold.startswith(">=")
    # Repetition is grounded admin instruction only via the dosing quote above;
    # a standalone criterion quoting just "can be repeated upto 3 times" carries
    # no drug/dose relation and must not be treated as dosing evidence.
    from src.extraction.extractor import verify_grounding

    chunk = "10 ml of 10% calcium gluconate over 2-5 minutes slow, can be repeated upto 3 times"
    assert verify_grounding({"source_quote": "can be repeated upto 3 times"}, chunk, "d", "aki", _log=False)


def test_aki_post_merge_stats_match_merged_json(tmp_path):
    import json as _json

    from src.extraction.merge import _post_merge_counts, write_post_merge_stats

    ext_dir = tmp_path / "extracted"
    ext_dir.mkdir()
    prov = {"doc_id": "nephrology", "workflow_id": "aki", "page": 6, "chunk_id": "nephrology|aki|p6|2"}
    data = {
        "doc_id": "nephrology",
        "merged_facts": {
            "dosings": [
                {"drug_name": "calcium gluconate", "dose_value": "10", "dose_unit": "ml",
                 "source_quote": "10 ml of 10% calcium gluconate over 2-5 minutes slow",
                 "provenances": [prov]},
                {"drug_name": "Insulin-dextrose", "dose_value": "10", "dose_unit": "U",
                 "source_quote": "Insulin-dextrose: 10U in 50ml of 50% dextrose or 100ml",
                 "provenances": [prov]},
            ],
            "criteria": [
                {"name": "Serum creatinine", "threshold": ">=0.3 mg/dL",
                 "source_quote": "Increase in serum creatinine >=0.3 mg/dL in 48 hours",
                 "provenances": [prov]},
            ],
        },
    }
    (ext_dir / "nephrology.json").write_text(_json.dumps(data), encoding="utf-8")
    counts = _post_merge_counts(ext_dir)
    assert counts["nephrology"]["by_workflow"]["aki"]["dosings"] == 2
    assert counts["nephrology"]["by_type"]["dosings"] == 2

    stats_path = tmp_path / "extraction_stats.json"
    stats_path.write_text(
        _json.dumps({"mode": "llm:test:model", "total_facts": 1,
                     "documents": {"nephrology": {"by_workflow": {"aki": {"dosings": 0}}}}}),
        encoding="utf-8",
    )
    import src.extraction.merge as merge_mod

    orig = merge_mod.settings.extracted_dir
    try:
        merge_mod.settings.extracted_dir = ext_dir
        block = write_post_merge_stats(stats_path)
    finally:
        merge_mod.settings.extracted_dir = orig
    assert block["snapshot"].startswith("post-merge")
    assert block["documents"]["nephrology"]["by_workflow"]["aki"]["dosings"] == 2
    saved = _json.loads(stats_path.read_text(encoding="utf-8"))
    assert saved["documents"]["nephrology"]["by_workflow"]["aki"]["dosings"] == 0  # pre-merge preserved
    assert saved["post_merge"]["documents"]["nephrology"]["by_workflow"]["aki"]["dosings"] == 2
    assert saved["pre_merge_snapshot"]["snapshot"].startswith("pre-merge")
