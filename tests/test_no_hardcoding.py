import re
from pathlib import Path

FORBIDDEN_LITERALS = [
    "calcium gluconate",
    "amoxicillin 500",
    "akf_aki",
    'workflows_count": 7',
    "100%",
    "acute kidney injury stw",
]


def test_no_hardcoding_in_src():
    src_dir = Path(__file__).resolve().parent.parent / "src"
    violations = []

    # Regex patterns
    # 1. id: "..." with underscore in src/retrieval
    retrieval_dir = src_dir / "retrieval"
    id_underscore_pattern = re.compile(r'"id"\s*:\s*"[^"]+_[^"]+"')

    # 2. literal page-number citation pattern like p. \d in src/
    page_citation_pattern = re.compile(r"p\.\s*\d+", re.IGNORECASE)

    for path in src_dir.rglob("*"):
        if path.is_file() and path.suffix in [".py", ".md", ".json", ".cypher"]:
            # Exclude src/ui
            if any(p.name == "ui" for p in path.parents) or path.parent.name == "ui":
                continue
            try:
                content = path.read_text(encoding="utf-8")
                content_lower = content.lower()

                for lit in FORBIDDEN_LITERALS:
                    if lit in content_lower:
                        violations.append(f"{path}: found forbidden literal '{lit}'")

                # Check page citation pattern across all src files
                if page_citation_pattern.search(content):
                    violations.append(f"{path}: found literal page citation pattern (e.g. 'p. X')")

                # Check underscore id pattern in retrieval/
                if retrieval_dir in path.parents or path.parent == retrieval_dir:
                    if id_underscore_pattern.search(content):
                        violations.append(
                            f"{path}: found hard-coded ID with underscore in retrieval: {id_underscore_pattern.search(content).group(0)}"
                        )

            except Exception:
                pass

    assert not violations, "Hardcoding violations found in src/:\n" + "\n".join(violations)
