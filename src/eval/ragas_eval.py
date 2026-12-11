"""G5/W5: RAGAS faithfulness + answer relevancy (ragas 0.4.4 API).
Returns BLOCKED dict when deps/credentials missing; never invents scores.
Refusal/no-context rows: recorded as status='excluded_refusal_or_no_context'
with null scores (ragas requires contexts) - coverage check treats null
for refusal items as explicitly handled, not silently scored."""
from __future__ import annotations
import importlib
from datetime import datetime, timezone

class RagasUnavailable(RuntimeError): pass

def ragas_version() -> str:
    try:
        m = importlib.import_module("ragas")
        return str(getattr(m, "__version__", "unknown"))
    except Exception:
        return ""

def _evaluator_model() -> str:
    try:
        from src.config import settings
        return settings.llm_model or ""
    except Exception:
        return ""

def _make_evaluator():
    """Build ragas LLM wrapper from project settings; raise if unavailable."""
    try:
        from src.config import settings
        from src.llm import _resolve_key, _resolve_provider
        if not settings.llm_model or not _resolve_key(_resolve_provider()):
            raise RagasUnavailable("no LLM model/key for RAGAS evaluator")
    except RagasUnavailable:
        raise
    except Exception as e:
        raise RagasUnavailable(f"evaluator config error: {e}") from e
    try:
        from langchain_openai import ChatOpenAI
        from ragas.llms import LangchainLLMWrapper
    except Exception as e:
        raise RagasUnavailable(f"langchain_openai/ragas llm wrapper missing: {e}") from e
    from src.llm import _resolve_base_url
    provider = _resolve_provider()
    llm = ChatOpenAI(model=settings.llm_model,
        api_key=_resolve_key(provider), base_url=_resolve_base_url(provider),
        temperature=0.0, max_retries=0)
    return LangchainLLMWrapper(llm)
# __P2__

def evaluate_rows(rows, evaluator=None):
    """rows: run_eval records. Returns {status, version, model, timestamp,
    per_row: {(system,qid): {faithfulness, answer_relevancy, status}}}"""
    base = {"version": ragas_version(), "model": _evaluator_model(),
            "timestamp": datetime.now(timezone.utc).isoformat()}
    try:
        ev = evaluator if evaluator is not None else _make_evaluator()
    except RagasUnavailable as e:
        return {**base, "status": "BLOCKED", "reason": str(e), "per_row": {}}
    try:
        from ragas import EvaluationDataset, evaluate
        from ragas.dataset_schema import SingleTurnSample
        from ragas.metrics.collections import AnswerRelevancy, Faithfulness
    except Exception as e:
        return {**base, "status": "BLOCKED",
                "reason": f"ragas import failed: {e}", "per_row": {}}
    samples, keys, per_row = [], [], {}
    for r in rows:
        key = (r.get("system"), r.get("question_id"))
        ctx = [c for c in (r.get("contexts") or []) if str(c).strip()]
        if r.get("should_refuse") or r.get("refused") or not ctx:
            per_row[key] = {"faithfulness": None, "answer_relevancy": None,
                "status": "excluded_refusal_or_no_context"}
            continue
        samples.append(SingleTurnSample(user_input=r.get("question",""),
            retrieved_contexts=ctx, response=r.get("answer","")))
        keys.append(key)
    if not samples:
        return {**base, "status": "BLOCKED",
                "reason": "no scorable (non-refusal, with-context) rows",
                "per_row": per_row}
    try:
        ds = EvaluationDataset.from_list([s.model_dump() for s in samples])
        result = evaluate(ds, metrics=[Faithfulness(), AnswerRelevancy()],
                          llm=ev, raise_exceptions=False, show_progress=False)
    except Exception as e:
        return {**base, "status": "BLOCKED",
                "reason": f"ragas evaluate failed: {e}", "per_row": per_row}
    try:
        frame = result.to_pandas()
    except Exception as e:
        return {**base, "status": "BLOCKED",
                "reason": f"ragas result parse failed: {e}", "per_row": per_row}
    for i, key in enumerate(keys):
        try:
            row = frame.iloc[i]
            per_row[key] = {
                "faithfulness": float(row["faithfulness"]) if "faithfulness" in frame else None,
                "answer_relevancy": float(row["answer_relevancy"]) if "answer_relevancy" in frame else None,
                "status": "scored"}
        except Exception as e:
            per_row[key] = {"faithfulness": None, "answer_relevancy": None,
                            "status": f"error: {e}"}
    return {**base, "status": "COMPLETE", "per_row": per_row}
