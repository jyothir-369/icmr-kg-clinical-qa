from dataclasses import dataclass
from typing import Any, Dict, List

from src.config import logger, settings
from src.llm import complete_text
from src.qa.prompts import QA_SYSTEM_PROMPT, format_evidence_for_prompt
from src.qa.safety import post_check_safety, pre_check_safety
from src.qa.verifier import verify_answer
from src.retrieval.router import route_and_retrieve


@dataclass
class AnswerResult:
    answer: str
    citations: List[Dict[str, Any]]
    evidence: List[Dict[str, Any]]
    intent: str
    entities: List[Dict[str, Any]]
    graph_path: List[Dict[str, Any]]
    confidence: float
    refused: bool
    verifier: Dict[str, Any]
    feature_flags: Dict[str, Any] = None


def answer(question: str, verify: bool = True, use_text2cypher: bool = True,
           use_graph_expansion: bool = True) -> AnswerResult:
    """Answer a question from retrieved evidence.

    ``verify=False`` is the F8 ablation: generation (incl. extractive
    composition) is identical, but the verifier step is skipped entirely
    (no violation detection, no regeneration, no extractive fallback), so
    any unverified numbers/citations reach the answer verbatim.
    """
    # 1. Safety Pre-Check
    safety_refusal = pre_check_safety(question)
    if safety_refusal:
        return AnswerResult(
            answer=safety_refusal,
            citations=[],
            evidence=[],
            intent="safety_refusal",
            entities=[],
            graph_path=[],
            confidence=0.0,
            refused=True,
            verifier={"passed": True, "violations": [], "regenerated": False, "fallback": False},
            feature_flags={"verify": verify, "use_text2cypher": use_text2cypher, "use_graph_expansion": use_graph_expansion},
        )

    # 2. Retrieval
    try:
        pack = route_and_retrieve(question, use_text2cypher=use_text2cypher,
                                  use_graph_expansion=use_graph_expansion)
    except TypeError:
        # backward-compat with 1-arg mocks/callers (pre-G5 signature)
        pack = route_and_retrieve(question)
    if pack.insufficient or pack.intent == "out_of_scope" or not pack.facts:
        not_found_msg = "Not found in the provided ICMR STWs."
        return AnswerResult(
            answer=not_found_msg,
            citations=[],
            evidence=[],
            intent=pack.intent,
            entities=pack.entities,
            graph_path=pack.graph_path,
            confidence=pack.confidence,
            refused=True,
            verifier={"passed": True, "violations": [], "regenerated": False, "fallback": False},
            feature_flags={"verify": verify, "use_text2cypher": use_text2cypher, "use_graph_expansion": use_graph_expansion},
        )

    evidence_text = format_evidence_for_prompt(pack.facts, pack.chunks)

    # 3. Generation (LLM mode if API key set, otherwise extractive mode)
    generated_text = ""
    used_fallback = False

    if settings.llm_api_key and settings.llm_model:
        try:
            user_prompt = f"{evidence_text}\n\nQuestion: {question}\nAnswer:"
            generated_text = complete_text(QA_SYSTEM_PROMPT, user_prompt, temperature=0.0)
        except Exception as e:
            logger.warning(f"LLM generation failed, falling back to extractive mode: {e}")
            used_fallback = True
    else:
        used_fallback = True

    if used_fallback or not generated_text.strip():
        # Extractive fallback mode: compose answer from top fact quotes with citations
        extractive_lines = ["Based on the ICMR Standard Treatment Workflows:"]
        for f in pack.facts[:3]:
            q = f.get("quote", "").strip()
            wf = f.get("workflow", "STW").upper()
            pg = f.get("page", 1)
            extractive_lines.append(f'- "{q}" [{wf}, p. {pg}]')
        generated_text = "\n".join(extractive_lines)

    # 4. Verification (skipped only for the F8 verifier-off ablation)
    if not verify:
        v_res = {"passed": True, "violations": [], "regenerated": False, "fallback": used_fallback, "skipped": True}
        regenerated = False
        final_answer = post_check_safety(generated_text, pack.intent)
        return AnswerResult(
            answer=final_answer,
            citations=pack.citations,
            evidence=pack.facts,
            intent=pack.intent,
            entities=pack.entities,
            graph_path=pack.graph_path,
            confidence=pack.confidence,
            refused=False,
            verifier=v_res,
            feature_flags={"verify": verify, "use_text2cypher": use_text2cypher, "use_graph_expansion": use_graph_expansion},
        )
    v_res = verify_answer(generated_text, pack)
    regenerated = False

    if not v_res["passed"] and settings.llm_api_key and settings.llm_model and not used_fallback:
        try:
            violations: List[Any] = v_res.get("violations") or []  # type: ignore[assignment]
            violations_str = "; ".join(str(v) for v in violations)
            repair_prompt = f"{evidence_text}\n\nQuestion: {question}\nPrevious Answer had verification violations: {violations_str}.\nPlease rewrite the answer adhering strictly to the evidence and correct citations. Answer:"
            generated_text = complete_text(QA_SYSTEM_PROMPT, repair_prompt, temperature=0.0)
            regenerated = True
            v_res = verify_answer(generated_text, pack)
        except Exception:
            pass

    # Model itself said insufficient -> honest refusal, no fabricated answer.
    if generated_text.strip().startswith("Not found in the provided ICMR STWs"):
        return AnswerResult(
            answer="Not found in the provided ICMR STWs.",
            citations=[],
            evidence=[],
            intent=pack.intent,
            entities=pack.entities,
            graph_path=pack.graph_path,
            confidence=pack.confidence,
            refused=True,
            verifier={"passed": True, "violations": [], "regenerated": regenerated, "fallback": used_fallback},
        )

    if not v_res["passed"]:
        # Fall back to extractive mode if verification still fails
        extractive_lines = ["Based on the ICMR Standard Treatment Workflows:"]
        for f in pack.facts[:3]:
            q = f.get("quote", "").strip()
            wf = f.get("workflow", "STW").upper()
            pg = f.get("page", 1)
            extractive_lines.append(f'- "{q}" [{wf}, p. {pg}]')
        generated_text = "\n".join(extractive_lines)
        v_res["fallback"] = True
        # G4/V14: re-verify the extractive fallback; passed reports the FINAL
        # answer, initial_passed preserves the first verdict.
        v_res["initial_passed"] = bool(v_res.get("passed", False))
        fb = verify_answer(generated_text, pack)
        v_res["passed"] = bool(fb["passed"])
        v_res["violations"] = fb["violations"]

    v_res.setdefault("initial_passed", bool(v_res.get("passed", False)))
    v_res["regenerated"] = regenerated

    # 5. Safety Post-Check (Disclaimer)
    final_answer = post_check_safety(generated_text, pack.intent)

    return AnswerResult(
        answer=final_answer,
        citations=pack.citations,
        evidence=pack.facts,
        intent=pack.intent,
        entities=pack.entities,
        graph_path=pack.graph_path,
        confidence=pack.confidence,
        refused=False,
        verifier=v_res,
    )


def generate_answer(question: str) -> str:
    res = answer(question)
    return res.answer
