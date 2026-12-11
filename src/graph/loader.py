"""Idempotent Neo4j loader (MERGE-based, deterministic ids from build_graph).
CLI: python -m src.graph.loader --reset | --append
Embeddings: batch-encoded with the configured sentence-transformers model when
available; dimension read from the model, vector-index DDL uses that dimension."""

import argparse
import json
import sys
from pathlib import Path

from src.config import logger, settings
from src.graph.build_graph import build_graph, summarize

MANAGED_LABELS = [
    "Document",
    "Workflow",
    "Condition",
    "Chunk",
    "Symptom",
    "Sign",
    "Investigation",
    "Treatment",
    "Drug",
    "Dosing",
    "Referral",
    "Complication",
    "RiskFactor",
    "Criterion",
    "Step",
    "Decision",
    "CareLevel",
    "Reference",
]


def apply_constraints(client, dim: int):
    path = Path(__file__).parent / "constraints.cypher"
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8").replace("__VECTOR_DIM__", str(dim))
    for q in [s.strip() for s in text.split(";") if s.strip()]:
        # CREATE VECTOR INDEX must run outside a transaction in Neo4j 5; execute_write handles it.
        client.execute_write(q)


def _embeddings_for_chunks(chunk_texts):
    """G3/V11: embedding failure RAISES (never load chunks without vectors)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(settings.embedding_model)
    ids = list(chunk_texts.keys())
    if not ids:
        raise RuntimeError("no chunks to embed")
    vecs = model.encode([chunk_texts[i] for i in ids], batch_size=64, show_progress_bar=False)
    dim = len(vecs[0])
    if any(len(v) != dim for v in vecs):
        raise RuntimeError(f"inconsistent embedding dimensions (first={dim})")
    return {cid: [float(x) for x in v] for cid, v in zip(ids, vecs)}, dim


def _check_extraction_mode():
    """G3/G2-V1: refuse non-llm:* and any extracted_offline contamination."""
    if "extracted_offline" in str(settings.extracted_dir):
        raise RuntimeError("refusing to load from data/extracted_offline/ (quarantined demo, G2/V1)")
    stats = settings.extracted_dir.parent.parent / "reports" / "extraction_stats.json"
    if not stats.exists():
        raise RuntimeError(f"extraction stats missing at {stats}; run extraction first")
    mode = json.loads(stats.read_text(encoding="utf-8")).get("mode", "")
    if not str(mode).startswith("llm:"):
        raise RuntimeError(f"refusing to load: extraction mode is {mode!r}, not llm:* (G2 must run first)")


def graph_with_embeddings():
    # First pass without embeddings to collect chunk texts deterministically.
    g0 = build_graph()
    texts = {n["key"]: n["properties"].get("text", "") for n in g0["nodes"] if n["label"] == "Chunk"}
    embs, dim = _embeddings_for_chunks(texts)
    return build_graph(embeddings=embs), dim


def _check_existing_index_dim(client, dim: int):
    """Refuse if pre-existing vector index dimension != new embedding dim."""
    try:
        idx = client.execute_read("SHOW INDEXES")
    except Exception:
        return
    for i in idx:
        if i.get("name") != "chunk_embedding_index":
            continue
        props = i.get("properties") or i.get("indexProperties") or {}
        if isinstance(props, dict):
            for k in ("vector.dimensions", "dimensions"):
                if props.get(k) and int(props[k]) != dim:
                    raise RuntimeError(
                        f"vector index dim {props[k]} != embedding dim {dim}; --reset cannot fix index, drop/recreate index first"
                    )


def load_graph(reset=None, client_factory=None) -> dict:
    if reset is None:
        raise ValueError("load_graph requires explicit reset=True/False (--reset/--append, no default)")
    from src.graph.neo4j_client import Neo4jClient

    client = client_factory() if client_factory else Neo4jClient()
    try:
        client.verify()
    except Exception as e:
        logger.error("Neo4j unreachable: %s", e)
        raise RuntimeError(f"Neo4j unreachable: {e}") from e
    _check_extraction_mode()
    graph, dim = graph_with_embeddings()
    for n in graph["nodes"]:
        if n["label"] == "Chunk":
            emb = n["properties"].get("embedding")
            if not emb or len(emb) != dim:
                raise RuntimeError(f"chunk {n['key']} embedding missing/wrong dim (expected {dim})")
    _check_existing_index_dim(client, dim)
    apply_constraints(client, dim)
    if reset:
        client.execute_write("MATCH (n) DETACH DELETE n")
    # Nodes in label order (parents first not required for MERGE).
    by_label: dict = {}
    for n in graph["nodes"]:
        by_label.setdefault(n["label"], []).append(n)
    for label in MANAGED_LABELS:
        batch = []
        for n in by_label.get(label, []):
            props = dict(n["properties"])
            if label == "Chunk":
                key_field, key_val = "chunk_id", props.pop("chunk_id", n["key"])
                if not props.get("embedding"):
                    props.pop("embedding", None)  # never SET null over a stored vector (idempotency)
            elif label == "Drug":
                key_field, key_val = "name", props.pop("name", n["key"])
            elif label == "CareLevel":
                key_field, key_val = "name", props.pop("name", n["key"])
            else:
                key_field, key_val = "id", props.pop("id", n["key"])
            batch.append({"key": key_val, "props": props})
        if not batch:
            continue
        # Drop None embedding so vector index creation does not reject mixed types on re-run.
        client.batch(
            f"UNWIND $batch AS row MERGE (n:{label} {{{key_field}: row.key}}) SET n += row.props", batch, size=500
        )
    # G3/V11: UNWIND-batch relationships grouped by (type, source_key_field, target_key_field)
    def _kf(lbl):
        return "chunk_id" if lbl == "Chunk" else ("name" if lbl in ("Drug", "CareLevel") else "id")

    rel_groups: dict = {}
    for r in graph["relationships"]:
        gk = (r["type"], _kf(r["source_label"]), r["source_label"], _kf(r["target_label"]), r["target_label"])
        rel_groups.setdefault(gk, []).append(
            {"sk": r["source_key"], "tk": r["target_key"], "props": r.get("properties") or {}}
        )
    for (rtype, sf, sl, tf, tl), rows in rel_groups.items():
        client.batch(
            f"UNWIND $batch AS row MATCH (s:{sl} {{{sf}: row.sk}}), (t:{tl} {{{tf}: row.tk}}) "
            f"MERGE (s)-[:{rtype}]->(t)",
            rows, size=1000,
        )
        with_props = [r for r in rows if r["props"]]
        if with_props:
            client.batch(
                f"UNWIND $batch AS row MATCH (s:{sl} {{{sf}: row.sk}})-[rel:{rtype}]->(t:{tl} {{{tf}: row.tk}}) SET rel += row.props",
                with_props, size=1000,
            )
    try:
        client.execute_write(
            "CREATE VECTOR INDEX chunk_embedding_index IF NOT EXISTS FOR (c:Chunk) ON (c.embedding) OPTIONS {indexConfig: {`vector.dimensions`: %d, `vector.similarity_function`: 'cosine'}}"
            % dim
        )
    except Exception as e:
        raise RuntimeError(f"vector index creation failed: {e}") from e
    client.close()
    return summarize(graph)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()
    if args.reset == args.append:
        ap.error("exactly one of --reset / --append is required (no default)")
    try:
        summary = load_graph(reset=args.reset)
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
