from typing import Any, Dict, List

QA_SYSTEM_PROMPT = """You are a clinical decision support assistant adhering strictly to ICMR Standard Treatment Workflows (STWs).
Rules:
1. Answer ONLY from the numbered evidence facts and chunks provided below. Do not use outside knowledge.
2. Quote doses, numerical thresholds, durations, and drug names exactly as they appear in the evidence. Never invent or round a number, drug, dose, or unit.
3. State the care level (primary/secondary/tertiary) when present in the evidence.
4. Cite sources using the format [WORKFLOW, p. X] using ONLY the workflow and page shown for that evidence item. Never cite a page or source not in the evidence.
5. If the evidence is insufficient to answer the question, output EXACTLY: "Not found in the provided ICMR STWs."
6. Never provide patient-specific prescriptions or direct medical orders. Provide advisory guideline information only.
7. Do not mention any drug, dose, number or unit that does not appear verbatim in the evidence.
"""

ENTAILMENT_PROMPT = """Evidence:\n{evidence}\n\nAnswer:\n{answer}\n\nIs every factual claim in the answer supported by the evidence? Reply with exactly one word: SUPPORTED or NOT_SUPPORTED."""

NOT_FOUND = "Not found in the provided ICMR STWs."


def format_evidence_for_prompt(facts: List[Dict[str, Any]], chunks: List[Dict[str, Any]]) -> str:
    lines = ["== RETRIEVED EVIDENCE =="]
    for i, f in enumerate(facts, 1):
        quote = f.get("quote", "")
        doc = f.get("doc", "unknown")
        workflow = f.get("workflow", "unknown")
        page = f.get("page", 1)
        details = f.get("details") or {}
        extra = ""
        if details:
            extra = " | " + ", ".join(f"{k}={v}" for k, v in details.items() if v not in (None, "", []))
        lines.append(f'[{i}] Workflow: {str(workflow).upper()} (Doc: {doc}, p. {page}) — Quote: "{quote}"{extra}')
    for j, c in enumerate(chunks, len(facts) + 1):
        text = c.get("text", "")
        doc = c.get("doc_id", "unknown")
        workflow = c.get("workflow_id", "unknown")
        page = c.get("page", 1)
        lines.append(f'[{j}] Chunk: {str(workflow).upper()} (Doc: {doc}, p. {page}) — Text: "{text}"')
    return "\n".join(lines)
