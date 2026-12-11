"""G5/W3+W4: LLM judges (semantic gold audit + answer-quality).
Unavailable LLM -> BLOCKED, never PASS. Temperature 0, strict schema."""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Callable, Optional
from pydantic import BaseModel, Field

PROMPT_VERSION = "g5-judge-v1"

class SemanticVerdict(str, Enum):
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    WRONG_PAGE = "WRONG_PAGE"
    NUMERIC_MISMATCH = "NUMERIC_MISMATCH"
    HUMAN_REVIEW_REQUIRED = "HUMAN_REVIEW_REQUIRED"

class SemanticJudgeOutput(BaseModel):
    verdict: SemanticVerdict
    answerable_from_source: bool
    answers_question: bool
    claims_supported: bool
    missing_claims: list = Field(default_factory=list)
    numeric_match: bool
    unsupported_interpretation: bool
    citations_correct: bool
    evidence_excerpts: list = Field(default_factory=list)
    cited_pages_checked: list = Field(default_factory=list)
    rationale: str = ""
    clinical_ambiguity: bool = False

class AnswerJudgeOutput(BaseModel):
    correctness_score: float = Field(ge=0.0, le=1.0)
    required_fact_coverage: float = Field(ge=0.0, le=1.0)
    faithfulness: float = Field(ge=0.0, le=1.0)
    unsupported_claims: list = Field(default_factory=list)
    contradictions: list = Field(default_factory=list)
    numeric_unit_accuracy: float = Field(ge=0.0, le=1.0)
    citation_relevance: float = Field(ge=0.0, le=1.0)
    refusal_appropriate: bool = True
    verdict: str = "PASS"
    rationale: str = ""

class JudgeUnavailable(RuntimeError): pass
def _default_judge_fn(system: str, user: str, schema) -> dict:
    from src.llm import _resolve_key, _resolve_provider, complete_json
    from src.config import settings
    if not settings.llm_model or not _resolve_key(_resolve_provider()):
        raise JudgeUnavailable("LLM unavailable: no model/key configured")
    return complete_json(system, user, schema, temperature=0.0)

SEMANTIC_SYSTEM = ("You are a strict clinical-source auditor. Judge ONLY "
  "against the cited source excerpts. Flag any clinical ambiguity for "
  "HUMAN_REVIEW_REQUIRED; never approve it automatically. Return JSON only.")
ANSWER_SYSTEM = ("You are a strict evaluator of clinical QA answers. "
  "Return JSON only.")

def judge_gold_item(item: dict, source_texts: dict,
                    judge_fn: Optional[Callable] = None) -> dict:
    fn = judge_fn or _default_judge_fn
    cites = item.get("gold_citations") or []
    excerpts = []
    for c in cites:
        txt = source_texts.get((c.get("doc"), c.get("page")), "")
        excerpts.append(f"[{c.get('doc')} p.{c.get('page')}]\n{txt[:3000]}")
    user = ("Rubric: SUPPORTED only if every material claim is in the "
      "excerpts with matching numbers/units/drugs and correct page. Use "
      "WRONG_PAGE/NUMERIC_MISMATCH/UNSUPPORTED as applicable; ambiguous "
      "clinical interpretation -> HUMAN_REVIEW_REQUIRED.\n\n"
      f"QUESTION: {item.get('question')}\n"
      f"REFERENCE ANSWER: {item.get('reference_answer')}\n"
      f"REQUIRED FACTS: {item.get('required_facts')}\n"
      f"NUMERIC CHECKS: {item.get('numeric_checks')}\n"
      f"CITATIONS: {cites}\nSOURCE EXCERPTS:\n" + "\n\n".join(excerpts))
    inp_hash = hashlib.sha256(user.encode()).hexdigest()[:16]
    try:
        out = fn(SEMANTIC_SYSTEM, user, SemanticJudgeOutput)
    except JudgeUnavailable:
        raise
    except Exception as e:
        raise JudgeUnavailable(f"semantic judge provider error: {e}") from e
    parsed = SemanticJudgeOutput(**out) if isinstance(out, dict) else out
    if parsed.clinical_ambiguity and \
            parsed.verdict == SemanticVerdict.SUPPORTED:
        parsed.verdict = SemanticVerdict.HUMAN_REVIEW_REQUIRED
    return {"question_id": item.get("id"), "verdict": parsed.verdict.value,
        "detail": parsed.model_dump(mode="json"), "input_hash": inp_hash,
        "prompt_version": PROMPT_VERSION}
def judge_answer(row: dict, gold_item: dict,
                 judge_fn: Optional[Callable] = None) -> dict:
    fn = judge_fn or _default_judge_fn
    user = (f"QUESTION: {row.get('question')}\n"
      f"REFERENCE: {gold_item.get('reference_answer')}\n"
      f"REQUIRED FACTS: {gold_item.get('required_facts')}\n"
      f"NUMERIC CHECKS: {gold_item.get('numeric_checks')}\n"
      f"SHOULD_REFUSE: {gold_item.get('should_refuse')}\n"
      f"SYSTEM: {row.get('system')}\nANSWER: {row.get('answer')}\n"
      f"CITATIONS: {row.get('citations')}\n"
      f"RETRIEVED CONTEXTS: {row.get('contexts')}\n"
      f"REFUSED: {row.get('refused')}")
    inp_hash = hashlib.sha256(user.encode()).hexdigest()[:16]
    try:
        out = fn(ANSWER_SYSTEM, user, AnswerJudgeOutput)
    except JudgeUnavailable:
        raise
    except Exception as e:
        raise JudgeUnavailable(f"answer judge provider error: {e}") from e
    parsed = AnswerJudgeOutput(**out) if isinstance(out, dict) else out
    return {"question_id": row.get("question_id"),
        "system": row.get("system"), "judge": parsed.model_dump(),
        "raw": out if isinstance(out, dict) else parsed.model_dump(),
        "input_hash": inp_hash, "prompt_version": PROMPT_VERSION,
        "model": _model_name(), "provider": _provider_name()}

def _model_name() -> str:
    try:
        from src.config import settings
        return settings.llm_model or ""
    except Exception:
        return ""

def _provider_name() -> str:
    try:
        from src.llm import _resolve_provider
        return _resolve_provider()
    except Exception:
        return ""

BLOCKING_VERDICTS = {"UNSUPPORTED", "WRONG_PAGE", "NUMERIC_MISMATCH"}

def run_semantic_audit(rows: list, source_texts: dict, out_path,
                       judge_fn: Optional[Callable] = None) -> dict:
    """Returns summary; BLOCKED (not PASS) when judge unavailable."""
    records, status = [], "COMPLETE"
    try:
        for item in rows:
            if item.get("should_refuse"):
                records.append({"question_id": item.get("id"),
                    "verdict": "SUPPORTED",
                    "detail": {"rationale": "refusal item; no source claim"},
                    "prompt_version": PROMPT_VERSION})
                continue
            records.append(judge_gold_item(item, source_texts, judge_fn))
    except JudgeUnavailable as e:
        status = "BLOCKED"
        records.append({"error": str(e)})
    summary = {"status": status, "prompt_version": PROMPT_VERSION,
        "model": _model_name(), "provider": _provider_name(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_items": len(rows), "records": records,
        "blocking": [r["question_id"] for r in records
                     if r.get("verdict") in BLOCKING_VERDICTS]}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(summary, indent=2, default=str),
                              encoding="utf-8")
    return summary
