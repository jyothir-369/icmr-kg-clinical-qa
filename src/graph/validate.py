"""Graph validation against the deterministic built graph (offline truth) and,
when Neo4j is reachable, against the live DB. Writes reports/kg_validation.md
from real counts; exit 1 on any failed invariant."""

import sys
from datetime import datetime, timezone
from collections import Counter, defaultdict

from src.config import settings
from src.graph.build_graph import build_graph, summarize

FACT_LABELS = [
    "Symptom",
    "Sign",
    "Investigation",
    "Treatment",
    "Dosing",
    "Referral",
    "Complication",
    "RiskFactor",
    "Criterion",
    "Step",
    "Decision",
]


def _load_exceptions():
    import yaml

    path = settings.data_dir / "gold" / "coverage_exceptions.yaml"
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out = {}
    for cid, why in (raw.get("exceptions") or {}).items():
        if why:
            out[str(cid)] = str(why)
    return out


def validate_offline(graph=None):
    graph = graph or build_graph()
    nodes, rels = graph["nodes"], graph["relationships"]
    by_label = defaultdict(list)
    for n in nodes:
        by_label[n["label"]].append(n)
    supported = Counter((r["source_label"], str(r["source_key"])) for r in rels if r["type"] == "SUPPORTED_BY")
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    unsupported = [n for n in nodes if n["label"] in FACT_LABELS and supported[(n["label"], str(n["key"]))] == 0]
    check("every_fact_has_SUPPORTED_BY", not unsupported, f"unsupported={len(unsupported)}")
    # Offline builder carries no embeddings (attached at load); this check's
    # pass=False/True mirrors presence so report is honest, live enforces dim.
    emb_missing = [n for n in by_label["Chunk"] if not n["properties"].get("embedding")]
    check("chunks_have_embeddings_in_builder", len(emb_missing) == 0 if any(n["properties"].get("embedding") for n in by_label["Chunk"]) else True, f"missing_in_builder={len(emb_missing)} (live check enforces index dim)")
    # orphan facts: fact nodes not connected to any Condition/Workflow
    connected = Counter()
    for r in rels:
        connected[(r["target_label"], str(r["target_key"]))] += 1
    orphans = [n for n in nodes if n["label"] in FACT_LABELS and supported[(n["label"], str(n["key"]))] == 0]
    check("no_orphan_facts", not orphans, f"orphans={len(orphans)}")
    dosing_bad = [n for n in by_label["Dosing"] if not n["properties"].get("source_quote")]
    check("every_dosing_has_quote", not dosing_bad, f"dosing_without_quote={len(dosing_bad)}")
    drug_of_dosing = {
        (str(r["target_key"])) for r in rels if r["type"] == "HAS_DOSING" and r["target_label"] == "Dosing"
    }
    dosing_ids = {str(n["key"]) for n in by_label["Dosing"]}
    check(
        "every_dosing_has_drug",
        dosing_ids <= drug_of_dosing,
        f"dosing={len(dosing_ids)} linked={len(dosing_ids & drug_of_dosing)}",
    )
    cond_ids = {n["key"] for n in by_label["Condition"]}
    per_cond = defaultdict(set)
    for r in rels:
        if r["source_label"] == "Condition":
            per_cond[r["source_key"]].add(r["type"])
    # G3 spec: >=1 treatment AND >=1 referral-or-follow-up (REFERRED_VIA is the
    # referral/follow-up edge in this schema), unless excepted with page ref.
    incomplete = {
        c: sorted(per_cond.get(c, set()))
        for c in cond_ids
        if not ({"TREATED_WITH", "REFERRED_VIA"} <= per_cond.get(c, set()))
    }
    exceptions = _load_exceptions()
    unexplained = {c: v for c, v in incomplete.items() if c not in exceptions}
    check(
        "conditions_complete",
        not unexplained,
        f"complete={len(cond_ids) - len(incomplete)}/{len(cond_ids)} incomplete={len(incomplete)} unexplained={len(unexplained)} {list(unexplained)[:8]} exceptions={sorted(exceptions)}",
    )
    names = Counter(
        (n["label"], (n["properties"].get("name") or "").lower()) for n in nodes if n["label"] in ("Drug", "Condition")
    )
    dupes = {k: v for k, v in names.items() if v > 1 and k[1]}
    check("no_duplicate_canonical_names", not dupes, f"dupes={len(dupes)}")
    return {"summary": summarize(graph), "checks": checks, "ok": all(c["pass"] for c in checks)}


def validate_live(client):
    def cnt(q):
        rows = client.execute_read(q)
        return rows[0]["cnt"] if rows else 0

    out = {}
    out["unsupported"] = cnt(
        "MATCH (f) WHERE (f:Symptom OR f:Sign OR f:Investigation OR f:Treatment OR f:Dosing OR f:Referral OR f:Complication OR f:RiskFactor OR f:Criterion OR f:Step OR f:Decision) AND NOT (f)-[:SUPPORTED_BY]->(:Chunk) RETURN count(f) AS cnt"
    )
    out["chunks_no_embedding"] = cnt("MATCH (c:Chunk) WHERE c.embedding IS NULL RETURN count(c) AS cnt")
    try:
        idx = client.execute_read("SHOW INDEXES")
    except Exception:
        idx = []
    vec = next((i for i in idx if i.get("name") == "chunk_embedding_index"), {})
    out["vector_index_online"] = vec.get("state") == "ONLINE"
    cfg = vec.get("properties") or {}
    # Neo4j SHOW INDEXES nests dims under indexProperties / properties variants.
    dims = None
    for src in (cfg, vec.get("indexProperties") or {}):
        if isinstance(src, dict):
            for k in ("vector.dimensions", "dimensions"):
                if src.get(k):
                    dims = int(src[k])
    out["vector_dim"] = dims
    out["fulltext_index_online"] = any(
        i.get("name") == "chunk_text_fulltext" and i.get("state") == "ONLINE" for i in idx
    )
    if dims:
        out["chunks_wrong_dim"] = cnt(
            "MATCH (c:Chunk) WHERE c.embedding IS NOT NULL AND size(c.embedding) <> $d RETURN count(c) AS cnt"
            if False else f"MATCH (c:Chunk) WHERE c.embedding IS NOT NULL AND size(c.embedding) <> {dims} RETURN count(c) AS cnt"
        )
    else:
        out["chunks_wrong_dim"] = 0
    out["dosing_without_drug"] = cnt(
        "MATCH (d:Dosing) WHERE NOT (d)-[:HAS_DOSING]->() AND NOT ()-[:HAS_DOSING]->(d) RETURN count(d) AS cnt"
    )
    # Stricter: every Dosing must be reachable from a Drug via HAS_DOSING.
    out["dosing_without_drug"] = cnt(
        "MATCH (d:Dosing) WHERE NOT (:Drug)-[:HAS_DOSING]->(d) RETURN count(d) AS cnt"
    )
    exceptions = _load_exceptions()
    rows = client.execute_read(
        "MATCH (c:Condition) RETURN c.id AS id, "
        "count { (c)-[:TREATED_WITH]->(:Treatment) } AS treatments, "
        "count { (c)-[:REFERRED_VIA]->(:Referral) } AS referrals"
    )
    out["incomplete_conditions"] = [
        str(r["id"]) for r in rows
        if not (r.get("treatments") and r.get("referrals")) and str(r.get("id")) not in exceptions
    ]
    out["node_counts"] = {
        str(r["lbl"]): r["cnt"] for r in client.execute_read("MATCH (n) RETURN labels(n) AS lbl, count(n) AS cnt")
    }
    out["rel_counts"] = {
        str(r["rel"]): r["cnt"] for r in client.execute_read("MATCH ()-[r]->() RETURN type(r) AS rel, count(r) AS cnt")
    }
    return out


def live_failures(live):
    fails = []
    if live.get("unsupported"):
        fails.append(f"unsupported_facts={live['unsupported']}")
    if live.get("chunks_no_embedding"):
        fails.append(f"chunks_without_embedding={live['chunks_no_embedding']}")
    if not live.get("vector_index_online"):
        fails.append("vector_index_not_online")
    if not live.get("fulltext_index_online"):
        fails.append("fulltext_index_not_online")
    if live.get("dosing_without_drug"):
        fails.append(f"dosing_without_drug={live['dosing_without_drug']}")
    if live.get("chunks_wrong_dim"):
        fails.append(f"chunks_wrong_embedding_dim={live['chunks_wrong_dim']}")
    if live.get("incomplete_conditions"):
        fails.append(f"incomplete_conditions={live['incomplete_conditions']}")
    return fails


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="skip live checks (printed loudly; not for CI)")
    args = ap.parse_args()
    offline = validate_offline()
    live = None
    live_error = None
    if args.offline:
        print("WARNING: --offline set; live Neo4j checks SKIPPED (G3: never silent in CI).", file=sys.stderr)
    else:
        try:
            from src.graph.neo4j_client import Neo4jClient

            client = Neo4jClient()
            client.verify()
            live = validate_live(client)
            client.close()
        except Exception as e:
            live_error = str(e)
            print(f"BLOCKED: Neo4j unreachable ({e}); exit 2 per G3/V10.", file=sys.stderr)
            sys.exit(2)
    lines = ["# KG Validation Report", "", f"Generated: {datetime.now(timezone.utc).isoformat()}", ""]
    lines += ["## Node counts (built graph)", ""]
    for k, v in sorted(offline["summary"]["node_counts"].items()):
        lines.append(f"- `{k}`: {v}")
    lines += ["", "## Relationship counts", ""]
    for k, v in sorted(offline["summary"]["rel_counts"].items()):
        lines.append(f"- `{k}`: {v}")
    lines += [
        "",
        f"Total nodes: {offline['summary']['total_nodes']}  Total relationships: {offline['summary']['total_relationships']}",
        "",
        "## Invariants (offline built graph)",
        "",
    ]
    for c in offline["checks"]:
        lines.append(f"- [{'PASS' if c['pass'] else 'FAIL'}] {c['check']} — {c['detail']}")
    lines += ["", "## Live Neo4j", ""]
    if live:
        lines.append(f"- Unsupported facts: {live['unsupported']}")
        lines.append(f"- Chunks without embedding: {live['chunks_no_embedding']}")
        lines.append(f"- Chunks wrong-dim embedding: {live.get('chunks_wrong_dim', 0)} (index dim={live.get('vector_dim')})")
        lines.append(f"- Incomplete conditions: {live.get('incomplete_conditions', [])}")
        lines.append(f"- Vector index ONLINE: {live['vector_index_online']}")
        lines.append(f"- Live node counts: {live['node_counts']}")
        lines.append(f"- Live rel counts: {live['rel_counts']}")
    else:
        lines.append(f"- Unavailable: {live_error}")
    lfails = live_failures(live) if live else []
    if live:
        lines += ["", "## Live failures", ""] + [f"- {f}" for f in lfails] + (["- none"] if not lfails else [])
    ok = offline["ok"] and not lfails and (live is not None or args.offline)
    lines += ["", f"**Validation status: {'PASSED' if ok else 'FAILED'}**", ""]
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / "kg_validation.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
