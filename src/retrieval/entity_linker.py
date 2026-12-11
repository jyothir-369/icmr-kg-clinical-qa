"""Entity linker: aliases + graph names with word boundaries, longest-match,
ambiguity detection (same span -> multiple distinct canonical entities),
and optional embedding similarity (thresholded) against entity names.

No hard-coded entity names/ids: aliases come from schema/aliases.yaml and
entity names from Neo4j (cached). If Neo4j is offline the alias map alone
still resolves, so retrieval degrades to parsed-chunk search honestly.
"""

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

from src.config import logger, settings

_EMBED_THRESHOLD = 0.55


def load_aliases() -> Dict[str, str]:
    alias_path = Path(__file__).resolve().parent.parent / "schema" / "aliases.yaml"
    if alias_path.exists():
        try:
            with open(alias_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
                out: Dict[str, str] = {}
                for section in ("synonyms", "drugs", "workflows"):
                    for k, v in (data.get(section) or {}).items():
                        out[str(k).lower()] = str(v)
                return out
        except Exception as e:
            logger.warning(f"Failed to load aliases.yaml: {e}")
    return {}


def _word_re(term: str) -> re.Pattern:
    # Word boundaries that also work for terms ending in digits/letters.
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(term.lower()) + r"(?![A-Za-z0-9])")


class EntityList(list):
    def __init__(self, iterable=None, ambiguous=False, candidates=None):
        super().__init__(iterable or [])
        self.ambiguous = ambiguous
        self.candidates = candidates or []


@lru_cache(maxsize=1)
def _neo4j_entities_cached() -> Tuple[Dict[str, Any], ...]:
    try:
        from src.graph.neo4j_client import Neo4jClient

        client = Neo4jClient(timeout=2.0)
        client.connect()
        client.driver.verify_connectivity()
        with client:
            rows = client.execute_read("""
            MATCH (c:Condition) RETURN coalesce(c.id, c.name) AS id, coalesce(c.name, c.id) AS name, 'Condition' AS type
            UNION
            MATCH (d:Drug) RETURN d.name AS id, d.name AS name, 'Drug' AS type
            UNION
            MATCH (s:Symptom) RETURN coalesce(s.id, s.name) AS id, s.name AS name, 'Symptom' AS type
            UNION
            MATCH (sg:Sign) RETURN coalesce(sg.id, sg.name) AS id, sg.name AS name, 'Sign' AS type
            UNION
            MATCH (i:Investigation) RETURN coalesce(i.id, i.name) AS id, i.name AS name, 'Investigation' AS type
            UNION
            MATCH (w:Workflow) RETURN w.id AS id, coalesce(w.name, w.id) AS name, 'Workflow' AS type
            UNION
            MATCH (t:Treatment) RETURN coalesce(t.id, t.name) AS id, t.name AS name, 'Treatment' AS type
            """)
            return tuple(
                {"id": str(r["id"]), "name": str(r["name"]), "type": str(r["type"])} for r in rows if r.get("name")
            )
    except Exception as e:
        # G4/V12: never cache an empty result - a transient outage at first
        # call must not permanently disable entity linking.
        logger.debug(f"Neo4j offline in entity_linker: {e}")
        _neo4j_entities_cached.cache_clear()
        return ()


def fetch_neo4j_entities() -> List[Dict[str, str]]:
    return list(_neo4j_entities_cached())


def _canonical_key(ent_id: str) -> str:
    """Collapse Condition(workflow-canonical) vs Workflow(short-id) duplicates
    that denote the same workflow, e.g. chronic_kidney_disease vs ckd."""
    e = ent_id.lower()
    aliases = _ALIASES
    # id itself is an alias value or an alias key -> resolve to value
    if e in aliases:
        return aliases[e].lower()
    rev = _ALIAS_REVERSE.get(e)
    if rev is not None:
        return e
    return e


_ALIASES = load_aliases()
_ALIAS_REVERSE: Dict[str, str] = {v.lower(): k for k, v in _ALIASES.items()}


def _embedding_candidates(question: str, entities: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Thresholded embedding similarity of question substrings is expensive;
    instead compare whole-question embedding to entity names. Only used when
    lexical matching found nothing, to avoid spurious links."""
    try:
        from src.retrieval.vector import get_embedder

        embedder = get_embedder()
        if embedder is None or not entities:
            return []
        import numpy as np

        qv = np.asarray(embedder.encode([question])[0])
        names = [e["name"] for e in entities]
        ev = np.asarray(embedder.encode(names))
        qn = qv / (np.linalg.norm(qv) or 1.0)
        en = ev / (np.linalg.norm(ev, axis=1, keepdims=True) + 1e-9)
        sims = en @ qn
        out = []
        for ent, sim in zip(entities, sims):
            if float(sim) >= _EMBED_THRESHOLD:
                out.append(
                    {
                        "id": ent["id"],
                        "name": ent["name"],
                        "type": ent["type"],
                        "score": round(float(sim), 3),
                        "matched_text": ent["name"],
                    }
                )
        out.sort(key=lambda x: -float(str(x["score"])))
        return out[:3]
    except Exception as e:
        logger.debug(f"embedding entity linking skipped: {e}")
        return []


def link_entities(question: str) -> EntityList:
    q_lower = question.lower()
    aliases = _ALIASES
    neo_entities = fetch_neo4j_entities()

    # span -> list of candidate dicts (for ambiguity)
    span_candidates: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    matched: List[Dict[str, Any]] = []
    seen_keys = set()

    def _add(start, end, ent):
        key = (start, end)
        span_candidates.setdefault(key, []).append(ent)
        ck = _canonical_key(ent["id"])
        # dedupe same canonical entity (Condition vs Workflow spelling)
        dedupe_key = (ck, ent["type"] if ent["type"] == "Drug" else "cond")
        if ent["type"] in ("Condition", "Workflow"):
            dedupe_key = (ck, "cond")
        if dedupe_key in seen_keys:
            return
        seen_keys.add(dedupe_key)
        matched.append(ent)

    # 1. Alias matches, longest alias first so multi-word wins over abbrev.
    for alias in sorted(aliases, key=len, reverse=True):
        canonical = aliases[alias]
        for m in _word_re(alias).finditer(q_lower):
            match_ent = next(
                (
                    ne
                    for ne in neo_entities
                    if ne["name"].lower() == canonical.lower()
                    or ne["id"].lower() == canonical.lower()
                    or ne["id"].lower() == alias.lower()
                ),
                None,
            )
            if match_ent:
                ent = {
                    "id": match_ent["id"],
                    "name": match_ent["name"],
                    "type": match_ent["type"],
                    "score": 1.0,
                    "matched_text": q_lower[m.start() : m.end()],
                }
            else:
                ent = {
                    "id": canonical,
                    "name": canonical,
                    "type": "Alias",
                    "score": 1.0,
                    "matched_text": q_lower[m.start() : m.end()],
                }
            _add(m.start(), m.end(), ent)

    # 2. Direct graph entity names (word boundaries), skip spans already covered
    covered = set(span_candidates.keys())
    for ne in neo_entities:
        name = ne["name"]
        if not name or len(name) < 3:
            continue
        for m in _word_re(name).finditer(q_lower):
            if (m.start(), m.end()) in covered:
                continue
            _add(
                m.start(),
                m.end(),
                {
                    "id": ne["id"],
                    "name": name,
                    "type": ne["type"],
                    "score": 0.95,
                    "matched_text": q_lower[m.start() : m.end()],
                },
            )

    # Ambiguity: same matched span maps to >1 *distinct canonical* entity,
    # or two different Conditions matched with comparable scores.
    ambiguous = False
    candidates: List[Dict[str, Any]] = []
    for span, cands in span_candidates.items():
        canon = {_canonical_key(c["id"]) for c in cands}
        if len(canon) > 1:
            ambiguous = True
            candidates = cands
            break
    conditions = [e for e in matched if e["type"] in ("Condition", "Workflow")]
    if not ambiguous and len({_canonical_key(e["id"]) for e in conditions}) > 1 and len(matched) > 2:
        # Multiple distinct conditions mentioned: flag, keep all (router will
        # require evidence per condition rather than guessing one).
        ambiguous = True
        candidates = conditions

    # 3. Embedding fallback only if lexical found nothing.
    if not matched:
        emb = _embedding_candidates(question, neo_entities)
        if emb:
            matched = emb
            if len(emb) > 1 and emb[0]["score"] - emb[1]["score"] < 0.05:
                ambiguous = True
                candidates = emb

    # Prefer Condition over Workflow duplicate (already deduped); order by score
    matched.sort(key=lambda e: -e["score"])
    return EntityList(matched, ambiguous=ambiguous, candidates=candidates)


def workflow_filter_ids(entities: List[Dict[str, Any]]) -> List[str]:
    """Graph workflow ids for linked Condition/Workflow entities.

    Sub-topic conditions whose clinical content lives *inside* a parent
    workflow (CAP inside the ARI STW, per data/manifest.yaml) have no
    Workflow node of their own. Such conditions are mapped to the parent
    workflow whose parsed chunks actually contain the topic text, resolved
    by a case-insensitive title/tags match against parsed chunk text
    (data-driven, no hard-coded id pairs). If no parent matches, the
    condition yields no filter id and the router falls back to unfiltered
    retrieval instead of filtering to an empty set.
    """
    out = []
    wf_ids = {e["id"].lower() for e in fetch_neo4j_entities() if e["type"] == "Workflow"}
    rev: Dict[str, str] = {}
    for alias, canon in _ALIASES.items():
        rev.setdefault(canon.lower(), alias)
    for e in entities:
        eid = e["id"].lower()
        if eid in wf_ids:
            out.append(eid)
        elif eid in rev and rev[eid] in wf_ids:
            out.append(rev[eid])
        elif e["type"] in ("Condition", "Workflow", "Alias"):
            if eid in _ALIASES and _ALIASES[eid].lower() in wf_ids:
                out.append(_ALIASES[eid].lower())
            else:
                out.extend(_parent_workflows_for(e))
    return sorted(set(out))


def _parent_workflows_for(entity: Dict[str, Any]) -> List[str]:
    """G4/V12: prefer precomputed Workflow.parent_workflows (set at load);
    fall back to parsed-chunk scan only when graph has no precomputed value."""
    # Precomputed path: Workflow nodes carry parent_workflows/child_conditions.
    try:
        from src.graph.neo4j_client import Neo4jClient

        client = Neo4jClient(timeout=1.0)
        client.connect()
        rows = client.execute_read(
            "MATCH (w:Workflow) WHERE w.id=$wid RETURN w.parent_workflows AS p", {"wid": entity.get("id", "")}
        )
        if rows and rows[0].get("p"):
            return [str(x) for x in rows[0]["p"]]
        rows = client.execute_read(
            "MATCH (w:Workflow) WHERE $cid IN coalesce(w.child_conditions,[]) RETURN w.id AS id", {"cid": entity.get("id", "")}
        )
        if rows:
            return [str(r["id"]) for r in rows if r.get("id")]
    except Exception:
        pass
    try:
        name = str(entity.get("name", "")).lower().strip()
        matched_text = str(entity.get("matched_text", "")).lower().strip()
        terms = [t for t in (name, matched_text) if len(t) >= 3]
        if not terms:
            return []
        hits: Dict[str, int] = {}
        for pf in settings.parsed_dir.glob("*.json"):
            if pf.name == "triage_report.json":
                continue
            try:
                import json as _json

                data = _json.loads(pf.read_text(encoding="utf-8"))
            except Exception:
                continue
            for ch in data.get("chunks", []):
                wf = str(ch.get("workflow_id", "")).lower()
                if not wf:
                    continue
                text = str(ch.get("text", "")).lower()
                if any(t in text for t in terms):
                    hits[wf] = hits.get(wf, 0) + 1
        # Require the topic to be substantive in the parent (not a stray
        # mention): at least 2 chunks, and only the strongest parent wins.
        strong = {wf: n for wf, n in hits.items() if n >= 2}
        if not strong:
            return []
        return [max(strong, key=lambda k: strong[k])]
    except Exception as e:  # noqa: BLE001
        logger.debug(f"parent-workflow resolution skipped: {e}")
        return []
