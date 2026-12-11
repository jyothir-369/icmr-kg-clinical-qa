"""F8 metric + report tests (fixtures only; no live stack required)."""

from pathlib import Path

from src.eval.metrics import (
    bootstrap_confidence_interval,
    compute_citation_precision_recall,
    compute_correctness,
    compute_numeric_exact_match,
    compute_refusal_accuracy,
    mean_skip_none,
)


def test_metrics_fixtures():
    assert compute_correctness("Acute kidney injury definition", "AKI", ["acute kidney injury"]) == 1.0
    assert compute_correctness("unrelated text", "AKI", ["acute kidney injury"]) == 0.0
    assert compute_numeric_exact_match("Give 500 mg", ["500 mg"]) == 1.0
    # No numeric checks -> not applicable, never inflated to 1.0
    assert compute_numeric_exact_match("anything", []) is None
    prec, rec = compute_citation_precision_recall(
        [{"doc": "nephrology", "page": 6}], [{"doc": "nephrology", "page": 6}]
    )
    assert prec == 1.0 and rec == 1.0
    # No gold citations (refusal items) -> N/A, not (1.0, 1.0)
    assert compute_citation_precision_recall([{"doc": "x", "page": 1}], []) == (None, None)
    assert compute_refusal_accuracy(True, True) == 1.0
    assert compute_refusal_accuracy(False, True) == 0.0


def test_mean_skip_none_denominator():
    mean, n = mean_skip_none([1.0, None, 0.5, None])
    assert n == 2 and mean == 0.75
    assert mean_skip_none([None, None]) == (0.0, 0)


def test_bootstrap_seeded_reproducible():
    a = bootstrap_confidence_interval([1.0, 0.0, 1.0, 1.0])
    b = bootstrap_confidence_interval([1.0, 0.0, 1.0, 1.0])
    assert a == b
    assert 0.0 <= a[0] <= a[1] <= 1.0


def test_eval_readme_block():
    readme_path = Path(__file__).resolve().parent.parent / "README.md"
    content = readme_path.read_text(encoding="utf-8")
    assert "<!-- EVAL:START -->" in content
    assert "<!-- EVAL:END -->" in content
    block = content.split("<!-- EVAL:START -->")[1].split("<!-- EVAL:END -->")[0]
    table = [l for l in block.splitlines() if l.strip().startswith("|") and "---" not in l]
    widths = {len(l.strip().strip("|").split("|")) for l in table}
    assert widths == {8}, f"README eval table column widths {widths}, expected uniform 8"
