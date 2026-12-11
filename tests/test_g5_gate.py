"""G5 W11: mutation tests - gate must fail on each corruption. Temp dirs only."""
import json
import pytest
from src.eval.gold_lock import GoldLockError, verify_lock, sha256_bytes
from src.eval.review import validate_reviews
from src.eval.run_integrity import validate_run, ALL_SYSTEMS

def _row(i, **kw):
    r = {"id": f"q{i}", "category": "single_hop",
         "question": f"Q{i}?", "reference_answer": "A.",
         "required_facts": ["x"], "gold_citations": [{"doc": "nephrology", "page": 6}],
         "numeric_checks": [], "should_refuse": False,
         "review_status": "human_verified", "reviewer": "Dr Human",
         "reviewed_at": "2026-12-11T00:00:00Z", "review_verdict": "approved"}
    r.update(kw); return r

def _write_gold(tmp, rows, lock=True, sha=None):
    p = tmp / "gold_qa.jsonl"
    data = "".join(json.dumps(r) + "\n" for r in rows).encode()
    p.write_bytes(data)
    if lock:
        (tmp / "GOLD.lock").write_text(json.dumps({
            "file": "gold_qa.jsonl",
            "sha256": sha or sha256_bytes(data), "created": "2026-12-11",
            "item_count": len(rows)}), encoding="utf-8")
    return p

def test_lock_missing_fails(tmp_path):
    p = _write_gold(tmp_path, [_row(1)], lock=False)
    with pytest.raises(GoldLockError): verify_lock(p)

def test_lock_mismatch_fails(tmp_path):
    p = _write_gold(tmp_path, [_row(1)], sha="0"*64)
    with pytest.raises(GoldLockError): verify_lock(p)

def test_content_changed_fails(tmp_path):
    rows = [_row(1)]; p = _write_gold(tmp_path, rows)
    rows[0]["question"] = "tampered"
    p.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
    with pytest.raises(GoldLockError): verify_lock(p)

def test_duplicate_ids_fail(tmp_path):
    p = _write_gold(tmp_path, [_row(1), _row(1)])
    with pytest.raises(GoldLockError): verify_lock(p)

def test_review_below_90_fails():
    rows = [_row(i) for i in range(53)]
    for r in rows[:10]: r["review_status"] = "pending_human_review"
    res = validate_reviews(rows)
    assert not res.passed and res.valid_count == 43 and res.threshold == 48

def test_review_missing_reviewer_fails():
    rows = [_row(i) for i in range(53)]
    rows[0]["reviewer"] = ""
    assert validate_reviews(rows).valid_count == 52
    rows[0]["reviewer"] = "X"; rows[0]["reviewed_at"] = ""
    assert validate_reviews(rows).valid_count == 52

def test_review_48_of_53_passes():
    rows = [_row(i) for i in range(53)]
    for r in rows[:5]: r["review_status"] = "pending_human_review"
    assert validate_reviews(rows).passed

def _run_row(sys_name, qid, **kw):
    r = {"system": sys_name, "question_id": qid, "judge": {"verdict": "PASS"},
         "ragas_faithfulness": 0.9, "ragas_answer_relevancy": 0.8,
         "llm_available": True, "answer": "ok", "should_refuse": False,
         "refused": False, "gold_sha256": "abc", "gold_version": ""}
    r.update(kw); return r

def _full_rows():
    return [_run_row(s, f"q{i}") for s in ALL_SYSTEMS for i in range(2)]

def test_missing_and_duplicate_rows_fail():
    rows = _full_rows()[:-1]
    assert any("missing row" in e for e in
               validate_run(rows, ["q0","q1"], gold_sha256="abc"))
    rows = _full_rows() + [_run_row("LLM_Only", "q0")]
    assert any("duplicate" in e for e in
               validate_run(rows, ["q0","q1"], gold_sha256="abc"))

def test_placeholder_llm_only_fails():
    rows = _full_rows()
    rows[0] = _run_row("LLM_Only", "q0", llm_available=False,
                       answer="LLM unavailable (no live LLM configured).")
    errs = validate_run(rows, ["q0","q1"], gold_sha256="abc")
    assert any("placeholder" in e for e in errs)

def test_incomplete_judge_ragas_fail():
    rows = _full_rows(); rows[1]["judge"] = None
    assert any("missing judge" in e for e in
               validate_run(rows, ["q0","q1"], gold_sha256="abc"))
    rows = _full_rows(); rows[1]["ragas_faithfulness"] = None
    assert any("missing ragas" in e for e in
               validate_run(rows, ["q0","q1"], gold_sha256="abc"))

def test_mixed_gold_sha_fails():
    rows = _full_rows(); rows[0]["gold_sha256"] = "zzz"
    assert any("mixed gold sha" in e for e in
               validate_run(rows, ["q0","q1"], gold_sha256="abc"))


# __T2__
