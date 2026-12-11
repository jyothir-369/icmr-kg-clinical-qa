"""Evaluation runner (Phase F8).

Runs LLM-only, vector-only, KG-hybrid and the verifier-off ablation on the
identical gold questions, scoring each with ``src.eval.metrics`` and writing
raw rows to ``reports/runs/<timestamp>.jsonl`` (never overwriting an earlier
run). No summary text is written here — aggregation lives in
``src.eval.report`` so every reported number is recomputable from raw rows.

Each row records: system, question_id, category, question, answer,
correctness (substring fact recall), numeric_em (null when N/A),
citation P/R (null when no gold citations), context P/R, refusal accuracy,
refused flag, false_citation (cited despite should_refuse), latency_ms,
tokens (word-count proxy), llm_available.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import fitz  # noqa: E402

from src.config import logger, settings  # noqa: E402
from src.eval.baselines import HybridPipeline, LLMOnlyBaseline, VectorOnlyBaseline  # noqa: E402
from src.eval.metrics import (  # noqa: E402
    compute_citation_precision_recall,
    compute_context_precision_recall,
    compute_correctness,
    compute_numeric_exact_match,
    compute_refusal_accuracy,
)

REFUSAL_MARKERS = ("Not found in the provided ICMR STWs", "Refused")


def _page_texts() -> dict:
    import re
    import unicodedata

    def norm(s: str) -> str:
        s = unicodedata.normalize("NFKC", str(s))
        s = s.replace("ﬂ", "fl").replace("ﬁ", "fi").replace("β", "beta")
        s = s.replace("–", "-").replace("—", "-")
        return re.sub(r"\s+", " ", s.lower()).strip()

    texts = {}
    for doc in ("nephrology", "pulmonology", "endocrinology"):
        pdf = settings.raw_dir / f"{doc}.pdf"
        if not pdf.exists():
            continue
        d = fitz.open(str(pdf))
        for i in range(len(d)):
            texts[(doc, i + 1)] = norm(d[i].get_text())
    return texts


def is_refused(answer_text: str, result: dict) -> bool:
    if result.get("refused") is not None:
        return bool(result["refused"])
    return any(m in answer_text for m in REFUSAL_MARKERS)


def run_evaluation(systems_filter=None, *, with_judge=True,
                   with_ragas=True, gold_dir=None) -> Path:
    # G4/V12: evaluation under DEBUG_OFFLINE=1 measures the keyword fallback,
    # not the graph system - refuse loudly.
    import os

    if os.getenv("DEBUG_OFFLINE") == "1":
        raise RuntimeError("DEBUG_OFFLINE=1 set: refusing to run evaluation (would measure keyword fallback)")
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = settings.reports_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    from src.eval.gold_lock import GoldLockError, selected_gold_file, verify_lock
    gdir = Path(gold_dir) if gold_dir else settings.gold_dir
    gold_path = selected_gold_file(gdir, settings.gold_version)
    try:
        sel = verify_lock(gold_path, settings.gold_version)
    except GoldLockError as e:
        raise RuntimeError(f"gold lock verification failed: {e}") from e
    questions = sel.rows
    page_texts = _page_texts()

    systems: dict = {
        "LLM_Only": LLMOnlyBaseline(),
        "Vector_Only": VectorOnlyBaseline(),
        "KG_Hybrid": HybridPipeline(verify=True),
        "KG_Hybrid_NoVerifier": HybridPipeline(verify=False),
        "KG_Hybrid_NoText2Cypher": HybridPipeline(use_text2cypher=False),
        "KG_Hybrid_NoGraphExpansion": HybridPipeline(use_graph_expansion=False),
    }
    if systems_filter:
        systems = {k: v for k, v in systems.items() if k in systems_filter}

    from datetime import timezone
    from src.eval.run_integrity import finalize_run, new_run_id

    run_id = new_run_id()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_file = runs_dir / f"{timestamp}.jsonl"
    if run_file.exists():
        run_file = runs_dir / f"{timestamp}_b.jsonl"
    tmp_file = run_file.with_suffix(".tmp.jsonl")
    gold_by_id = {q["id"]: q for q in questions}
    complete = True
    judge_errors: list = []
    records_all: list = []

    logger.info("Eval: %d questions x %d systems -> %s", len(questions), len(systems), run_file)
    with open(tmp_file, "w", encoding="utf-8") as rf:
        for q in questions:
            for sys_name, system in systems.items():
                res = system.run(q["question"])
                ans = res["answer"]
                refused = is_refused(ans, res)
                should_refuse = bool(q["should_refuse"])
                citations = res.get("citations") or []
                prec, rec = compute_citation_precision_recall(citations, q.get("gold_citations") or [])
                ctx_prec, ctx_rec = compute_context_precision_recall(
                    res.get("contexts") or [], q.get("gold_citations") or [], page_texts
                )
                det = compute_correctness(
                    ans, q.get("reference_answer", ""), q.get("required_facts") or [])
                # G5/W6: LLM-only placeholder must FAIL the run, not score.
                if sys_name == "LLM_Only" and not res.get("llm_available"):
                    complete = False
                    judge_errors.append(f"LLM_Only unavailable at {q['id']}")
                record = {
                    "system": sys_name,
                    "question_id": q["id"],
                    "category": q["category"],
                    "question": q["question"],
                    "answer": ans,
                    "citations": citations,
                    "contexts": res.get("contexts") or [],
                    "gold_version": settings.gold_version,
                    "gold_sha256": sel.sha256,
                    "run_id": run_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "feature_flags": res.get("feature_flags") or
                        getattr(system, "feature_flags", {}),
                    "model": settings.llm_model,
                    "tokens_actual": None,
                    "tokens_proxy": res["tokens"],
                    "judge": None,
                    "ragas_faithfulness": None,
                    "ragas_answer_relevancy": None,
                    "error": None,
                    "correctness": det,
                    "correctness_det": det,
                    "numeric_em": compute_numeric_exact_match(ans, q.get("numeric_checks") or []),
                    "citation_precision": prec,
                    "citation_recall": rec,
                    "context_precision": ctx_prec,
                    "context_recall": ctx_rec,
                    "refusal_accuracy": compute_refusal_accuracy(refused, should_refuse),
                    "refused": refused,
                    "should_refuse": should_refuse,
                    "false_citation": bool(citations) and should_refuse,
                    "latency_ms": res["latency_ms"],
                    "tokens": res["tokens"],
                    "llm_available": bool(res.get("llm_available")),
                }
                records_all.append(record)
                rf.write(json.dumps(record, ensure_ascii=False) + "\n")
                rf.flush()
            print(f"done {q['id']}", flush=True)
    # G5/W4+W5: enrich with judge + RAGAS in-memory, rewrite atomically.
    if with_judge:
        from src.eval.judge import JudgeUnavailable, judge_answer
        for rec in records_all:
            try:
                rec["judge"] = judge_answer(rec, gold_by_id[rec["question_id"]])
            except JudgeUnavailable as e:
                complete = False
                rec["error"] = f"judge unavailable: {e}"
                judge_errors.append(str(e))
    if with_ragas:
        from src.eval.ragas_eval import evaluate_rows
        rag = evaluate_rows(records_all)
        meta_path = run_file.with_suffix(".ragas.json")
        meta_path.write_text(json.dumps(
            {k: v for k, v in rag.items() if k != "per_row"},
            indent=2, default=str), encoding="utf-8")
        if rag["status"] != "COMPLETE":
            complete = False
            judge_errors.append(f"RAGAS {rag['status']}: {rag.get('reason')}")
        for rec in records_all:
            sc = rag["per_row"].get((rec["system"], rec["question_id"]), {})
            rec["ragas_faithfulness"] = sc.get("faithfulness")
            rec["ragas_answer_relevancy"] = sc.get("answer_relevancy")
            rec["ragas_status"] = sc.get("status")
    tmp_file.write_text(
        "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n"
                for r in records_all), encoding="utf-8")
    final = finalize_run(tmp_file, run_file, complete)
    if not complete:
        raise RuntimeError(
            f"evaluation INCOMPLETE (preserved as {final.name}): "
            + "; ".join(judge_errors[:5]))
    logger.info("Eval complete: %s", run_file)
    return run_file


if __name__ == "__main__":
    run_evaluation()
