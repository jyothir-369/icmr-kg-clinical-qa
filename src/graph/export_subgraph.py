"""Graph visualization export: self-contained HTML (no external CDN dependency
at view time beyond inline data) for the full graph + per-condition subgraphs."""

import argparse
import html
import json
from collections import defaultdict

from src.config import logger, settings
from src.graph.build_graph import build_graph


def _render(title, nodes, rels, path):
    njson = json.dumps(
        [
            {
                "id": f"{n['label']}:{n['key']}",
                "label": n["label"],
                "name": str(n["properties"].get("name") or n["properties"].get("chunk_id") or n["key"])[:60],
            }
            for n in nodes
        ]
    )
    ejson = json.dumps(
        [
            {
                "from": f"{r['source_label']}:{r['source_key']}",
                "to": f"{r['target_label']}:{r['target_key']}",
                "label": r["type"],
            }
            for r in rels
        ]
    )
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font-family:system-ui;margin:16px}}#graph{{border:1px solid #888;height:70vh}}</style></head>
<body><h1>{html.escape(title)}</h1><p>Nodes: {len(nodes)} · Relationships: {len(rels)}</p>
<div id="graph"></div><p>Data embedded below; layout is a simple radial placement.</p>
<script>const NODES={njson}; const EDGES={ejson};</script>
<script>(function(){{const el=document.getElementById('graph');const ns=document.createElementNS('http://www.w3.org/2000/svg','svg');ns.setAttribute('width','100vw');ns.setAttribute('height','100vh');const pos={{}};NODES.forEach((n,i)=>{{const a=2*Math.PI*i/Math.max(1,NODES.length);pos[n.id]=[50+38*Math.cos(a),50+38*Math.sin(a)]}});EDGES.forEach(e=>{{const a=pos[e.from],b=pos[e.to];if(!a||!b)return;const l=document.createElementNS('http://www.w3.org/2000/svg','line');l.setAttribute('x1',a[0]+'%');l.setAttribute('y1',a[1]+'%');l.setAttribute('x2',b[0]+'%');l.setAttribute('y2',b[1]+'%');l.setAttribute('stroke','#999');ns.appendChild(l)}});NODES.forEach(n=>{{const c=document.createElementNS('http://www.w3.org/2000/svg','circle');c.setAttribute('cx',pos[n.id][0]+'%');c.setAttribute('cy',pos[n.id][1]+'%');c.setAttribute('r','5');c.setAttribute('fill','#3366cc');const t=document.createElementNS('http://www.w3.org/2000/svg','title');t.textContent=n.label+': '+n.name;c.appendChild(t);ns.appendChild(c)}});el.appendChild(ns);}})();</script>
</body></html>"""
    path.write_text(doc, encoding="utf-8")
    return path


def export_all():
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    g = build_graph()
    out = _render(
        "ICMR KG — full graph", g["nodes"], g["relationships"], settings.reports_dir / "graph_visualization.html"
    )
    logger.info("Wrote %s", out)
    # Per-condition subgraphs: Condition + 2-hop neighbourhood
    adj = defaultdict(set)
    for r in g["relationships"]:
        adj[(r["source_label"], str(r["source_key"]))].add((r["target_label"], str(r["target_key"])))
        adj[(r["target_label"], str(r["target_key"]))].add((r["source_label"], str(r["source_key"])))
    node_by_key = {(n["label"], str(n["key"])): n for n in g["nodes"]}
    for n in g["nodes"]:
        if n["label"] != "Condition":
            continue
        keep = {(n["label"], str(n["key"]))}
        frontier = set(keep)
        for _ in range(2):
            nxt = set()
            for k in frontier:
                nxt |= adj.get(k, set())
            frontier = nxt - keep
            keep |= nxt
        sub_nodes = [node_by_key[k] for k in keep if k in node_by_key]
        sub_rels = [
            r
            for r in g["relationships"]
            if (r["source_label"], str(r["source_key"])) in keep and (r["target_label"], str(r["target_key"])) in keep
        ]
        _render(
            f"Subgraph: {n['properties'].get('name', n['key'])}",
            sub_nodes,
            sub_rels,
            settings.reports_dir / f"{n['key']}_subgraph.html",
        )
    print(f"Visualization: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default=None)
    export_all()


if __name__ == "__main__":
    main()
