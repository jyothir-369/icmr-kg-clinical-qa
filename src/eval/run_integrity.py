"""G5/W8: raw-run integrity validation + atomic finalization."""
from __future__ import annotations
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from pydantic import BaseModel

PRIMARY_SYSTEMS = ["LLM_Only", "Vector_Only", "KG_Hybrid"]
ABLATIONS = ["KG_Hybrid_NoVerifier", "KG_Hybrid_NoText2Cypher",
             "KG_Hybrid_NoGraphExpansion"]
ALL_SYSTEMS = PRIMARY_SYSTEMS + ABLATIONS

class RunRow(BaseModel):
    system: str
    question_id: str
    category: str = ""
    question: str = ""
    answer: str = ""
    citations: list = []
    contexts: list = []
    correctness_det: float = 0.0
    numeric_em: object = None
    citation_precision: object = None
    citation_recall: object = None
    context_precision: object = None
    context_recall: object = None
    refusal_accuracy: float = 0.0
    refused: bool = False
    should_refuse: bool = False
    latency_ms: float = 0.0
    tokens_actual: object = None
    tokens_proxy: object = None
    judge: object = None
    ragas_faithfulness: object = None
    ragas_answer_relevancy: object = None
    gold_version: str = ""
    gold_sha256: str = ""
    run_id: str = ""
    timestamp: str = ""
    feature_flags: dict = {}
    model: str = ""
    provider: str = ""
    llm_available: bool = False
    error: object = None
# __P2__

def validate_run(rows, gold_ids, gold_version="", gold_sha256="",
                 systems=None, require_judge=True, require_ragas=True):
    systems = systems or ALL_SYSTEMS
    errors, seen = [], set()
    gold_set = set(gold_ids)
    for r in rows:
        key = (r.get("system"), r.get("question_id"))
        if key in seen: errors.append(f"duplicate row {key}")
        seen.add(key)
        if r.get("question_id") not in gold_set:
            errors.append(f"unexpected question_id {key}")
        if gold_sha256 and r.get("gold_sha256") not in (None, "", gold_sha256):
            errors.append(f"mixed gold sha on {key}")
        if r.get("system") == "LLM_Only" and r.get("llm_available") is False \
                and "unavailable" in str(r.get("answer","")).lower():
            errors.append(f"placeholder LLM_Only row {key}")
        if require_judge and r.get("judge") is None:
            errors.append(f"missing judge {key}")
        if require_ragas and r.get("should_refuse") is not True \
                and not r.get("refused"):
            if r.get("ragas_faithfulness") is None or \
               r.get("ragas_answer_relevancy") is None:
                errors.append(f"missing ragas {key}")
        if r.get("error"):
            errors.append(f"row error {key}: {r.get('error')}")
    for s in systems:
        for qid in gold_ids:
            if (s, qid) not in seen:
                errors.append(f"missing row {(s, qid)}")
    return errors

def finalize_run(tmp_path, final_path, complete):
    tmp_path, final_path = Path(tmp_path), Path(final_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    if complete:
        os.replace(tmp_path, final_path)
        final_path.with_suffix(".complete.json").write_text(json.dumps(
            {"run_id": final_path.stem,
             "completed_at": datetime.now(timezone.utc).isoformat()}),
            encoding="utf-8")
        return final_path
    dest = final_path.with_name(final_path.stem + ".partial.jsonl")
    os.replace(tmp_path, dest)
    return dest

def new_run_id():
    return uuid.uuid4().hex[:12]

def load_run(path):
    return [json.loads(l) for l in
            Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
