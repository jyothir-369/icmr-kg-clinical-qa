import html as _html
import os

import requests
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="ICMR STW Clinical Q&A", page_icon="🏥", layout="wide")

st.title("🏥 ICMR Standard Treatment Workflows (STWs) Clinical Q&A")
st.markdown(
    "Evidence-based clinical decision support powered by Knowledge Graphs and GraphRAG over official ICMR guidelines."
)

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.sidebar.header("Example Clinical Questions")
examples = [
    "What is acute kidney injury?",
    "What are the risk factors for chronic kidney disease?",
    "How do you manage asthma exacerbation?",
    "What is the treatment for COPD?",
    "What is the management of type 2 diabetes mellitus?",
    "What is the weather in Delhi?",
]

selected_example = st.sidebar.selectbox("Choose an example:", ["Select..."] + examples)
question = st.text_input(
    "Ask a clinical question over ICMR STWs:", value=selected_example if selected_example != "Select..." else ""
)


def render_graph(nodes, edges):
    if not nodes:
        st.info("No graph nodes returned for this subgraph.")
        return
    import json

    njson = json.dumps(nodes)
    ejson = json.dumps(edges)
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<style>body{{font-family:system-ui;margin:0}}#g{{border:1px solid #888;height:420px}}</style></head>
<body><div id="g"></div>
<script>const N={njson},E={ejson};(function(){{const el=document.getElementById('g');
const ns=document.createElementNS('http://www.w3.org/2000/svg','svg');
ns.setAttribute('viewBox','0 0 100 100');ns.setAttribute('width','100%');ns.setAttribute('height','420');
const pos={{}};N.forEach((n,i)=>{{const a=2*Math.PI*i/Math.max(1,N.length);pos[n.id]=[50+38*Math.cos(a),50+38*Math.sin(a)]}});
E.forEach(e=>{{const a=pos[e.from],b=pos[e.to];if(!a||!b)return;const l=document.createElementNS('http://www.w3.org/2000/svg','line');
l.setAttribute('x1',a[0]);l.setAttribute('y1',a[1]);l.setAttribute('x2',b[0]);l.setAttribute('y2',b[1]);l.setAttribute('stroke','#999');ns.appendChild(l)}});
N.forEach(n=>{{const c=document.createElementNS('http://www.w3.org/2000/svg','circle');
c.setAttribute('cx',pos[n.id][0]);c.setAttribute('cy',pos[n.id][1]);c.setAttribute('r','1.6');c.setAttribute('fill','#3366cc');
const t=document.createElementNS('http://www.w3.org/2000/svg','title');t.textContent=n.label;ns.appendChild(c);
const tx=document.createElementNS('http://www.w3.org/2000/svg','text');
tx.setAttribute('x',pos[n.id][0]+2);tx.setAttribute('y',pos[n.id][1]);tx.setAttribute('font-size','2.2');
tx.textContent=String(n.label).slice(0,28);ns.appendChild(tx)}});el.appendChild(ns);}})();</script>
</body></html>"""
    components.html(doc, height=440)


if st.button("Submit Query", type="primary"):
    if not question or question == "Select...":
        st.warning("Please enter or select a question.")
    else:
        with st.spinner("Searching Knowledge Graph and generating grounded answer..."):
            try:
                resp = requests.post(f"{API_URL}/ask", json={"question": question}, timeout=60)
                if resp.status_code == 200:
                    data = resp.json()
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Intent", data["intent"])
                    col2.metric("Confidence", f"{data['confidence'] * 100:.0f}%")
                    col3.metric("Latency", f"{data['latency_ms']} ms")

                    if data.get("refused"):
                        st.warning("⚠️ Request refused or out of scope — no evidence-backed answer returned.")

                    verifier = data.get("verifier", {}) or {}
                    if verifier.get("passed"):
                        st.success(
                            "✅ Verifier Check Passed: All numbers, drugs, and citations are grounded in evidence."
                        )
                    else:
                        st.error(f"❌ Verifier Violations: {verifier.get('violations')}")

                    st.markdown("### Answer")
                    st.write(data["answer"])

                    with st.expander("📚 Citations & Source Evidence"):
                        for c in data.get("citations") or []:
                            st.markdown(
                                f"- **{_html.escape(str(c.get('citation_str') or c))}**"
                                + (
                                    f" — `{_html.escape(str(c.get('doc', '')))}` p.{_html.escape(str(c.get('page', '')))}"
                                    if isinstance(c, dict)
                                    else ""
                                )
                            )
                        if data.get("citations") and not data.get("evidence"):
                            st.info("Citations present; no evidence rows returned.")
                        for ev in data.get("evidence") or []:
                            if isinstance(ev, dict):
                                st.markdown(f"> {_html.escape(str(ev.get('quote', ''))[:500])}")
                                st.caption(
                                    f"{ev.get('workflow', '')} · {ev.get('doc', '')} p.{ev.get('page', '')} · {ev.get('chunk_id', '')}"
                                )
                            else:
                                st.write(ev)
                        if not data.get("evidence"):
                            st.info("No evidence rows returned by the API for this question.")

                    with st.expander("🔗 Linked Entities & Graph Path"):
                        st.json(data.get("entities") or [])
                        st.json(data.get("graph_path") or [])

                    with st.expander("🕸️ Evidence Subgraph"):
                        conds = [e for e in (data.get("entities") or []) if isinstance(e, dict)]
                        cond = conds[0].get("id") if conds else None
                        try:
                            params = {"condition": cond} if cond else {}
                            gr = requests.get(f"{API_URL}/graph/subgraph", params=params, timeout=15)
                            if gr.status_code == 200:
                                gdata = gr.json()
                                st.caption(
                                    f"Source: {gdata.get('source', '?')} · {len(gdata.get('nodes') or [])} nodes · {len(gdata.get('edges') or [])} edges"
                                )
                                render_graph(gdata.get("nodes") or [], gdata.get("edges") or [])
                            else:
                                st.warning(f"Subgraph request failed ({gr.status_code}).")
                        except Exception as ge:
                            st.warning(f"Could not load subgraph: {ge}")
                else:
                    try:
                        detail = resp.json().get("detail") or resp.text
                    except Exception:
                        detail = resp.text
                    st.error(f"API Error ({resp.status_code}): {detail}")
            except Exception as e:
                st.error(
                    f"Could not connect to FastAPI backend at {API_URL}. Make sure the backend is running. Error: {e}"
                )

st.markdown("---")
st.markdown(
    "*Medical Disclaimer: This guidance is advisory and based on ICMR Standard Treatment Workflows. The treating physician must make final clinical decisions.*"
)
