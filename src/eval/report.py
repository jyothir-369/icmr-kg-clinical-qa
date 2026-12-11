"""Report generator (Phase F8/F9).

Reads the latest raw run in ``reports/runs/*.jsonl`` and generates
``reports/eval_report.md`` plus the README block between
``<!-- EVAL:START -->`` / ``<!-- EVAL:END -->`` markers. Every number is
computed from raw rows; denominators are shown for numeric/citation
metrics (None = not applicable, excluded from averages), 95% bootstrap CIs
(fixed seed) accompany headline correctness, per-category tables and the
verifier ablation are included, and the five most instructive failures are
listed with a root-cause class (parsing/extraction/linking/retrieval/
generation) derived from the row itself.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import logger, settings  # noqa: E402
from src.eval.metrics import bootstrap_confidence_interval, mean_skip_none  # noqa: E402

PRIMARY = ["LLM_Only", "Vector_Only", "KG_Hybrid"]


def _fmt_pct(v, denom=None):
    if v is None:
        return "n/a"
    s = f"{v * 100:.1f}%"
    return f"{s} (n={denom})" if denom is not None else s


def _agg(rows):
    corr = [r["correctness"] for r in rows]
    num_mean, num_n = mean_skip_none([r.get("numeric_em") for r in rows])
    prec_mean, prec_n = mean_skip_none([r.get("citation_precision") for r in rows])
    rec_mean, rec_n = mean_skip_none([r.get("citation_recall") for r in rows])
    ctxp_mean, ctxp_n = mean_skip_none([r.get("context_precision") for r in rows])
    ref = [r["refusal_accuracy"] for r in rows]
    lat = [r["latency_ms"] for r in rows]
    tok = [r["tokens"] for r in rows]
    lo, hi = bootstrap_confidence_interval(corr)
    return {
        "n": len(rows),
        "correctness": (sum(corr) / len(corr) if corr else 0.0, len(corr)),
        "ci": (lo, hi),
        "numeric": (num_mean, num_n),
        "precision": (prec_mean, prec_n),
        "recall": (rec_mean, rec_n),
        "context_precision": (ctxp_mean, ctxp_n),
        "refusal": (sum(ref) / len(ref) if ref else 0.0, len(ref)),
        "latency": sum(lat) / len(lat) if lat else 0.0,
        "tokens": sum(tok) / len(tok) if tok else 0.0,
        "false_citations": sum(1 for r in rows if r.get("false_citation")),
        "llm_available": any(r.get("llm_available") for r in rows),
    }


def _row(name, a):
    return (
        f"| {name} | {_fmt_pct(a['correctness'][0])} "
        f"[{a['ci'][0] * 100:.1f}–{a['ci'][1] * 100:.1f}] | "
        f"{_fmt_pct(a['numeric'][0], a['numeric'][1])} | "
        f"{_fmt_pct(a['precision'][0], a['precision'][1])} | "
        f"{_fmt_pct(a['recall'][0], a['recall'][1])} | "
        f"{_fmt_pct(a['refusal'][0])} | {a['latency']:.0f} ms | {a['tokens']:.0f} |"
    )


def _root_cause(r):
    if r.get("should_refuse") and not r.get("refused"):
        return ("intent/safety", "should refuse but answered")
    if r.get("false_citation"):
        return ("safety", "cited sources on a refusal item")
    ans = r.get("answer", "")
    if "LLM unavailable" in ans:
        return ("generation", "no live LLM configured (environment blocker)")
    if r.get("correctness", 0) == 0 and r.get("citation_precision") == 0:
        return ("retrieval", "top evidence off-page/wrong passage")
    if r.get("numeric_em") is not None and r.get("numeric_em") < 1.0 and r.get("citation_precision") not in (None, 0.0):
        return ("generation", "right page, dose/number not surfaced")
    if r.get("correctness", 0) < 1.0:
        return ("retrieval/generation", "partial fact coverage")
    return ("-", "above thresholds")


def generate_report(run_file=None):
    # G5/W9: v2 report (separate det/judge/RAGAS measurements) is authoritative
    # when the raw run carries G5 fields; legacy runs fall through below.
    try:
        from src.eval.report_v2 import generate_report_v2
        return generate_report_v2(run_file)
    except ImportError:
        pass
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = settings.reports_dir / "runs"
    if run_file is None:
        files = sorted(runs_dir.glob("*.jsonl"), key=lambda f: f.stat().st_mtime, reverse=True)
        if not files:
            from src.eval.run_eval import run_evaluation

            run_file = run_evaluation()
        else:
            run_file = files[0]
    records = [json.loads(l) for l in Path(run_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    by_sys = defaultdict(list)
    for r in records:
        by_sys[r["system"]].append(r)
    primary = [s for s in PRIMARY if s in by_sys]
    aggs = {s: _agg(rows) for s, rows in by_sys.items()}
    llm_live = any(a["llm_available"] for a in aggs.values())
    corr_label = "Correctness (LLM judge)" if llm_live else "Correctness (substring fact recall)"

    lines = []
    lines.append("# Evaluation Report (Phase F8/F9)\n")
    lines.append(f"- Source run: `reports/runs/{Path(run_file).name}` ({len(records)} rows)")
    lines.append(
        f"- Gold items: {len({r['question_id'] for r in records})} "
        f"(see `data/gold/gold_qa.jsonl`; PDF-verified via `python scripts/verify_gold.py`; "
        "human reviewer sign-off pending — see `data/gold/gold_review_sheet.csv`)"
    )
    lines.append(
        f"- LLM live in this run: **{llm_live}**. "
        + (
            "Correctness uses the rubric judge."
            if llm_live
            else "All provider keys in this environment are invalid/expired, so generation was "
            "extractive and correctness is normalised substring recall over required facts. "
            "Token figures are a word-count proxy, not billed tokens; no currency cost is reported."
        )
    )
    lines.append("")
    lines.append("## Overall (all gold items)\n")
    lines.append(
        "| System | " + corr_label + " [95% CI] | Numeric exact match | Citation precision | "
        "Citation recall | Refusal accuracy | Avg latency | Avg tokens (proxy) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for s in primary:
        lines.append(_row(s, aggs[s]))
    if "KG_Hybrid_NoVerifier" in aggs:
        lines.append("")
        lines.append("## Ablation: verifier on/off\n")
        lines.append(
            "| System | "
            + corr_label
            + " | Numeric exact match | Citation precision | Refusal accuracy | Avg latency |"
        )
        lines.append("|---|---|---|---|---|---|")
        for s in ("KG_Hybrid", "KG_Hybrid_NoVerifier"):
            if s in aggs:
                a = aggs[s]
                lines.append(
                    f"| {s} | {_fmt_pct(a['correctness'][0])} | {_fmt_pct(a['numeric'][0], a['numeric'][1])} | "
                    f"{_fmt_pct(a['precision'][0], a['precision'][1])} | {_fmt_pct(a['refusal'][0])} | {a['latency']:.0f} ms |"
                )
    lines.append("")
    lines.append("## Per-category correctness\n")
    cats = sorted({r["category"] for r in records})
    lines.append("| Category | " + " | ".join(primary) + " | n |")
    lines.append("|---|" + "---|" * len(primary) + "|")
    for c in cats:
        cells = []
        n = 0
        for s in primary:
            sub = [r for r in by_sys.get(s, []) if r["category"] == c]
            n = max(n, len(sub))
            cells.append(f"{(sum(r['correctness'] for r in sub) / len(sub) * 100):.1f}%" if sub else "—")
        lines.append(f"| {c} | " + " | ".join(cells) + f" | {n} |")
    # failure analysis: 5 worst KG_Hybrid rows (non-refusal order stable)
    hybrid = sorted(
        by_sys.get("KG_Hybrid", []), key=lambda r: (r["correctness"], r.get("numeric_em") or 0, r["question_id"])
    )
    lines.append("")
    lines.append("## Failure analysis (worst KG_Hybrid rows)\n")
    lines.append("| QID | Category | Correctness | Numeric EM | Root cause class | Detail |")
    lines.append("|---|---|---|---|---|---|")
    shown = 0
    for r in hybrid:
        if r["correctness"] >= 1.0 and (r.get("numeric_em") in (None, 1.0)):
            continue
        cls, detail = _root_cause(r)
        lines.append(
            f"| {r['question_id']} | {r['category']} | {r['correctness']:.2f} | "
            f"{r.get('numeric_em')} | {cls} | {detail} |"
        )
        shown += 1
        if shown >= 5:
            break
    if shown == 0:
        lines.append("| — | — | — | — | — | no KG_Hybrid failures at this threshold |")
    lines.append("")
    lines.append("## Targets vs. honest misses\n")

    def tgt(name, val, goal):
        ok = val is not None and val >= goal
        return f"- {name}: {_fmt_pct(val) if val is not None else 'n/a'} (target ≥{goal * 100:.0f}%) — {'MET' if ok else '**MISSED**'}"

    h = aggs.get("KG_Hybrid")
    if h:
        lines.append(tgt("KG_Hybrid numeric exact match", h["numeric"][0] if h["numeric"][1] else None, 0.90))
        lines.append(tgt("KG_Hybrid citation precision", h["precision"][0] if h["precision"][1] else None, 0.85))
        lines.append(tgt("KG_Hybrid refusal accuracy", h["refusal"][0], 0.90))
        path_h = [r for r in by_sys["KG_Hybrid"] if r["category"] in ("pathway_referral", "cross_stw")]
        path_v = [r for r in by_sys.get("Vector_Only", []) if r["category"] in ("pathway_referral", "cross_stw")]
        mh = sum(r["correctness"] for r in path_h) / len(path_h) if path_h else 0
        mv = sum(r["correctness"] for r in path_v) / len(path_v) if path_v else 0
        lines.append(
            f"- KG_Hybrid ≥ Vector_Only on pathway/multi-hop correctness: "
            f"{mh * 100:.1f}% vs {mv * 100:.1f}% — {'MET' if mh >= mv else '**MISSED**'}"
        )
    lines.append("")
    lines.append("## Limitations of this evaluation\n")
    lines.append("- Correctness is substring fact recall (no live LLM judge available in this environment).")
    lines.append(
        "- Gold items are PDF-verified but pending human reviewer sign-off (`data/gold/gold_review_sheet.csv`)."
    )
    lines.append(
        "- LLM_Only has no retrieval by design; with no live LLM it measures the unavailable path, not model knowledge."
    )
    lines.append("- Latency includes local embedding/graph calls on this machine; token counts are word-count proxies.")
    lines.append("")

    eval_path = settings.reports_dir / "eval_report.md"
    eval_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote %s", eval_path)

    # README block (exact column count = header count)
    block_rows = [_row(s, aggs[s]) for s in primary]
    readme_block = (
        "<!-- EVAL:START -->\n## Evaluation Results\n"
        f"Source: `reports/runs/{Path(run_file).name}` · correctness = substring fact recall "
        f"(no live LLM; see `reports/eval_report.md`).\n"
        "| System | Correctness [95% CI] | Numeric EM | Citation precision | Citation recall | Refusal accuracy | Avg latency | Avg tokens (proxy) |\n"
        "|---|---|---|---|---|---|---|---|\n" + "\n".join(block_rows) + "\n<!-- EVAL:END -->"
    )
    readme_path = Path(__file__).resolve().parent.parent.parent / "README.md"
    content = readme_path.read_text(encoding="utf-8")
    if "<!-- EVAL:START -->" in content and "<!-- EVAL:END -->" in content:
        pre = content.split("<!-- EVAL:START -->")[0]
        post = content.split("<!-- EVAL:END -->")[1]
        new = pre + readme_block + post
    else:
        new = content + "\n\n" + readme_block + "\n"
    readme_path.write_text(new, encoding="utf-8")
    logger.info("Updated README eval block from %s", run_file)
    return eval_path


if __name__ == "__main__":
    generate_report()
