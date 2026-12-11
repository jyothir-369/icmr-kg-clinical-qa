import sys

from src.qa.answerer import answer


def _safe_print(text: str) -> None:
    """Print even when stdout is cp1252 (Windows default): replace glyphs
    that the console cannot encode instead of crashing mid-answer."""
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode("ascii", "replace").decode("ascii"))


def main():
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        question = "What is the management of acute kidney injury?"
    _safe_print(f"Question: {question}\n")
    res = answer(question)
    _safe_print(f"Intent: {res.intent} | Confidence: {res.confidence} | Refused: {res.refused}")
    _safe_print(f"Entities: {res.entities}")
    _safe_print(
        f"Verifier: passed={res.verifier.get('passed')} regenerated={res.verifier.get('regenerated')} fallback={res.verifier.get('fallback')} violations={res.verifier.get('violations')}\n"
    )
    _safe_print(f"Answer:\n{res.answer}\n")
    _safe_print("Evidence:")
    for e in res.evidence:
        _safe_print(
            f' - [{str(e.get("workflow", "")).upper()}, p. {e.get("page")}] (Doc: {e.get("doc")}, chunk: {e.get("chunk_id")}) "{e.get("quote", "")}"'
        )
    _safe_print("\nCitations:")
    for c in res.citations:
        _safe_print(
            f" - {c.get('citation_str')} (Doc: {c.get('doc')}, Workflow: {c.get('workflow')}, Page: {c.get('page')})"
        )
    if not res.citations:
        _safe_print(" - (none - refused / insufficient evidence)")


if __name__ == "__main__":
    main()
