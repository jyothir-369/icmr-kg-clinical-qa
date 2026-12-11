"""G5/W9: statistical report v2 (separate measurements, CIs, failures).
Generated from a raw run file; never invents numbers."""
from __future__ import annotations
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.eval.metrics import bootstrap_confidence_interval
from src.eval.run_integrity import ALL_SYSTEMS

def _mean_ci(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals: return (None, 0, (0.0, 0.0))
    lo, hi = bootstrap_confidence_interval([float(v) for v in vals])
    return (sum(vals)/len(vals), len(vals), (lo, hi))

def _judge_correct(row):
    j = row.get("judge")
    if not j: return None
    jj = j.get("judge", j) if isinstance(j, dict) else {}
    v = jj.get("correctness_score")
    return float(v) if v is not None else None

def failure_category(row) -> str:
    if row.get("error"):
        s = str(row["error"]).lower()
        if "judge" in s: return "evaluation"
        if "ragas" in s: return "evaluation"
        return "evaluation"
    if row.get("should_refuse") and not row.get("refused"): return "generation"
    if row.get("false_citation"): return "verification"
    if "LLM unavailable" in str(row.get("answer","")): return "generation"
    if row.get("correctness_det", row.get("correctness", 1)) == 0:
        if row.get("context_recall") in (0, 0.0, None) \
           and row.get("citation_recall") in (0, 0.0):
            return "retrieval"
        return "generation"
    if row.get("correctness_det", row.get("correctness", 1)) < 1:
        return "retrieval"
    return "none"

def expected_page_retrieved(row, gold_item) -> bool:
    gold = {(c.get("doc"), c.get("page")) for c in
            (gold_item.get("gold_citations") or [])}
    got = {(c.get("doc"), c.get("page")) for c in (row.get("citations") or [])}
    return bool(gold & got)

def summarize(rows, gold_by_id=None):
    by = defaultdict(list)
    for r in rows: by[r.get("system")].append(r)
    out = {}
    for s, rs in by.items():
        det_v = [r.get("correctness_det", r.get("correctness")) for r in rs]
        det_v = [v for v in det_v if v is not None]
        judges = [v for v in (_judge_correct(r) for r in rs) if v is not None]
        out[s] = {
            "n": len(rs),
            "det_correctness": (sum(det_v)/len(det_v) if det_v else None, len(det_v),
                bootstrap_confidence_interval([float(v) for v in det_v]) if det_v else (0.0,0.0)),
            "judge_correctness": (sum(judges)/len(judges) if judges else None, len(judges)),
            "numeric_em": _mean_ci(rs, "numeric_em"),
            "citation_p": _mean_ci(rs, "citation_precision"),
            "citation_r": _mean_ci(rs, "citation_recall"),
            "context_p": _mean_ci(rs, "context_precision"),
            "context_r": _mean_ci(rs, "context_recall"),
            "ragas_f": _mean_ci(rs, "ragas_faithfulness"),
            "ragas_r": _mean_ci(rs, "ragas_answer_relevancy"),
            "refusal": (sum(r.get("refusal_accuracy",0) for r in rs)/len(rs) if rs else None, len(rs)),
            "latency_ms": (sum(r.get("latency_ms",0) for r in rs)/len(rs) if rs else None),
            "tokens_actual_n": sum(1 for r in rs if r.get("tokens_actual") is not None),
        }
    return out

def _pct(v):
    return "BLOCKED" if v is None else f"{v*100:.1f}%"

def render_report(rows, run_name, gold_by_id=None, adversarial=None):
    gold_by_id = gold_by_id or {}
    summ = summarize(rows)
    L = ["# Evaluation Report v2 (G5)", "",
         f"- Source run: `reports/runs/{run_name}` ({len(rows)} rows)", ""]
    L += ["## Overall comparison (separate measurements)", "",
      "| System | Det. correctness [95% CI] (n) | Judge correctness (n) | Numeric EM (n) | Cit.P | Cit.R | Ctx.P | Ctx.R | RAGAS-F | RAGAS-R | Refusal (n) | Latency ms |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in [x for x in ALL_SYSTEMS if x in summ]:
        a = summ[s]; det, dn, ci = a["det_correctness"]
        L.append(f"| {s} | {_pct(det)} [{ci[0]*100:.1f}-{ci[1]*100:.1f}] ({dn}) | "
          f"{_pct(a['judge_correctness'][0])} ({a['judge_correctness'][1]}) | "
          f"{_pct(a['numeric_em'][0])} ({a['numeric_em'][1]}) | "
          f"{_pct(a['citation_p'][0])} | {_pct(a['citation_r'][0])} | "
          f"{_pct(a['context_p'][0])} | {_pct(a['context_r'][0])} | "
          f"{_pct(a['ragas_f'][0])} | {_pct(a['ragas_r'][0])} | "
          f"{_pct(a['refusal'][0])} ({a['refusal'][1]}) | {a['latency_ms']:.0f} |")
    L += ["", "## Per-category deterministic correctness", "",
          "| Category | " + " | ".join([x for x in ALL_SYSTEMS if x in summ]) + " | n |",
          "|---|" + "---|" * len([x for x in ALL_SYSTEMS if x in summ]) + "|"]
    cats = sorted({r.get("category","") for r in rows})
    for c in cats:
        cells, n = [], 0
        for s in [x for x in ALL_SYSTEMS if x in summ]:
            sub = [r for r in rows if r.get("system")==s and r.get("category")==c]
            n = max(n, len(sub))
            vals = [r.get("correctness_det", r.get("correctness",0)) for r in sub]
            cells.append(f"{sum(vals)/len(vals)*100:.1f}%" if vals else "-")
        L.append(f"| {c} | " + " | ".join(cells) + f" | {n} |")
    L += ["", "## Worst rows (KG_Hybrid)", "",
      "| QID | Category | Det | Judge | FailClass | ExpectedPage |",
      "|---|---|---|---|---|---|"]
    hy = [r for r in rows if r.get("system")=="KG_Hybrid"]
    hy.sort(key=lambda r: (r.get("correctness_det", r.get("correctness",0))))
    shown = 0
    for r in hy:
        if r.get("correctness_det", r.get("correctness",1)) >= 1.0: continue
        g = gold_by_id.get(r.get("question_id"), {})
        L.append(f"| {r.get('question_id')} | {r.get('category')} | "
          f"{r.get('correctness_det', r.get('correctness'))} | "
          f"{_judge_correct(r)} | {failure_category(r)} | "
          f"{expected_page_retrieved(r, g) if g else 'unknown'} |")
        shown += 1
        if shown >= 10: break
    if shown == 0:
        L.append("| - | - | - | - | - | no failures |")
    fc = Counter(failure_category(r) for r in hy
                 if r.get("correctness_det", r.get("correctness",1)) < 1)
    L += ["", "Failure categories (KG_Hybrid failures): " +
          (", ".join(f"{k}={v}" for k,v in fc.most_common()) or "none"), ""]
    if adversarial:
        L += [f"Adversarial: {adversarial['n_detected']}/{adversarial['n_cases']} "
              f"caught ({adversarial['catch_rate']*100:.1f}%), "
              f"false positives {adversarial['false_positives']}/"
              f"{adversarial['n_controls']}", ""]
    L += ["## Targets (honest)", ""]
    def tgt(name, val, goal):
        st = "BLOCKED" if val is None else ("MET" if val >= goal else "**MISSED**")
        return f"- {name}: {_pct(val)} (target >= {goal*100:.0f}%) - {st}"
    h = summ.get("KG_Hybrid")
    if h:
        L.append(tgt("KG_Hybrid numeric EM", h["numeric_em"][0] if h["numeric_em"][1] else None, 0.90))
        L.append(tgt("KG_Hybrid citation precision", h["citation_p"][0] if h["citation_p"][1] else None, 0.85))
        L.append(tgt("KG_Hybrid refusal", h["refusal"][0], 0.90))
        L.append(tgt("KG_Hybrid RAGAS faithfulness", h["ragas_f"][0] if h["ragas_f"][1] else None, 0.75))
        L.append(tgt("KG_Hybrid judge correctness", h["judge_correctness"][0] if h["judge_correctness"][1] else None, 0.75))
    L += ["", "Notes: deterministic correctness = substring fact recall (NOT LLM judge). "
          "Tokens reported only when tokens_actual present; word counts are proxies, not billed tokens.", ""]
    return L, summ

def generate_report_v2(run_file=None):
    """Write reports/eval_report.md + README block from the selected run."""
    from src.config import settings
    runs_dir = settings.reports_dir / "runs"
    if run_file is None:
        files = sorted([f for f in runs_dir.glob("*.jsonl") if ".partial." not in f.name],
                       key=lambda f: f.stat().st_mtime, reverse=True)
        if not files:
            raise FileNotFoundError("no raw run in reports/runs (run run_eval first)")
        run_file = files[0]
    rows = [json.loads(l) for l in Path(run_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    gold_by_id = {}
    try:
        from src.eval.gold_lock import selected_gold_file, verify_lock
        sel = verify_lock(selected_gold_file(settings.gold_dir, settings.gold_version),
                          settings.gold_version)
        gold_by_id = {r["id"]: r for r in sel.rows}
    except Exception:
        pass
    adv = None
    adv_path = settings.reports_dir / "adversarial_results.json"
    if adv_path.exists():
        try: adv = json.loads(adv_path.read_text(encoding="utf-8"))
        except Exception: adv = None
    lines, _summ = render_report(rows, Path(run_file).name, gold_by_id, adv)
    out = settings.reports_dir / "eval_report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    # README block: regenerate from the same summary (8-col table parity)
    summ = _summ
    def _p(v, n=None):
        return "BLOCKED" if v is None else f"{v*100:.1f}%" + (f" (n={n})" if n else "")
    blk = ["<!-- EVAL:START -->", "## Evaluation Results",
           f"Source: `reports/runs/{Path(run_file).name}` · deterministic correctness = substring fact recall; judge/RAGAS separate (see `reports/eval_report.md`).",
           "| System | Det. correctness [95% CI] | Judge correctness | Numeric EM | Citation precision | Citation recall | Refusal accuracy | RAGAS-F |",
           "|---|---|---|---|---|---|---|---|"]
    for sname in ALL_SYSTEMS:
        if sname not in summ: continue
        a = summ[sname]; det, dn, ci = a["det_correctness"]
        blk.append(f"| {sname} | {_p(det)} [{ci[0]*100:.1f}-{ci[1]*100:.1f}] | "
                   f"{_p(a['judge_correctness'][0], a['judge_correctness'][1])} | "
                   f"{_p(a['numeric_em'][0], a['numeric_em'][1])} | "
                   f"{_p(a['citation_p'][0], a['citation_p'][1])} | "
                   f"{_p(a['citation_r'][0], a['citation_r'][1])} | "
                   f"{_p(a['refusal'][0])} | {_p(a['ragas_f'][0], a['ragas_f'][1])} |")
    blk.append("<!-- EVAL:END -->")
    readme = Path(__file__).resolve().parent.parent.parent / "README.md"
    if readme.exists():
        content = readme.read_text(encoding="utf-8")
        block = "\n".join(blk)
        if "<!-- EVAL:START -->" in content and "<!-- EVAL:END -->" in content:
            pre = content.split("<!-- EVAL:START -->")[0]
            post = content.split("<!-- EVAL:END -->")[1]
            readme.write_text(pre + block + post, encoding="utf-8")
        else:
            readme.write_text(content + "\n\n" + block + "\n", encoding="utf-8")
    return out


# __P2__
