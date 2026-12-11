"""G5 W6: ablation flags change exactly the intended path (mocked)."""
from unittest.mock import patch
import src.retrieval.router as router
from src.eval.baselines import HybridPipeline

# --- router-level: graph expansion off must not call graph fns ---
def test_graph_expansion_off_skips_graph_calls():
    with patch.object(router, "workflow_filter_ids", return_value=[]), \
         patch.object(router, "query_by_intent", return_value=[]), \
         patch.object(router, "hybrid_vector_search", return_value=[
             {"quote": "vec fact", "page": 6, "doc": "nephrology",
              "workflow": "aki", "chunk_id": "c1", "fact_type": "definition"}]), \
         patch.object(router, "_graph_expand") as ge, \
         patch.object(router, "_graph_pathway") as gp, \
         patch.object(router, "link_entities", return_value=[]):
        pack_off = router.route_and_retrieve(
            "What is acute kidney injury?", use_graph_expansion=False)
        assert ge.call_count == 0 and gp.call_count == 0
        assert {f["quote"] for f in pack_off.facts} == {"vec fact"}

def test_graph_expansion_on_calls_graph_fns():
    with patch.object(router, "workflow_filter_ids", return_value=[]), \
         patch.object(router, "query_by_intent", return_value=[]), \
         patch.object(router, "hybrid_vector_search", return_value=[]), \
         patch.object(router, "_graph_expand", return_value=[
             {"quote": "graph fact", "page": 6, "doc": "nephrology",
              "workflow": "aki", "chunk_id": "c2", "fact_type": "graph_expand"}]) as ge, \
         patch.object(router, "_graph_pathway", return_value=([], [])), \
         patch.object(router, "link_entities",
                      return_value=[{"id": "acute_kidney_injury", "score": 0.9,
                                     "type": "Condition"}]):
        pack_on = router.route_and_retrieve(
            "What is acute kidney injury?", use_graph_expansion=True)
        assert ge.call_count == 1
        assert "graph fact" in {f["quote"] for f in pack_on.facts}

def test_text2cypher_off_never_calls_generator():
    with patch.object(router, "workflow_filter_ids", return_value=[]), \
         patch.object(router, "query_by_intent", return_value=[]), \
         patch.object(router, "hybrid_vector_search", return_value=[]), \
         patch.object(router, "_graph_expand", return_value=[]), \
         patch.object(router, "_graph_pathway", return_value=([], [])), \
         patch.object(router, "link_entities", return_value=[]), \
         patch.object(router, "text2cypher_enabled", return_value=True), \
         patch.object(router, "generate_and_execute_text2cypher") as gen:
        router.route_and_retrieve("obscure query xyzzy",
                                  use_text2cypher=False)
        assert gen.call_count == 0
        router.route_and_retrieve("obscure query xyzzy",
                                  use_text2cypher=True)
        assert gen.call_count == 1

def test_baseline_flags_propagate_to_answer():
    seen = {}
    class R:  # minimal AnswerResult stand-in
        answer = "A"; citations = []; evidence = []; refused = False
        verifier = {"passed": True}
        feature_flags = {"verify": False, "use_text2cypher": False,
                         "use_graph_expansion": True}
    def fake_answer(q, verify=True, use_text2cypher=True,
                    use_graph_expansion=True):
        seen.update(verify=verify, use_text2cypher=use_text2cypher,
                    use_graph_expansion=use_graph_expansion)
        return R()
    with patch("src.eval.baselines.answer", fake_answer):
        out = HybridPipeline(verify=False,
                             use_text2cypher=False).run("q?")
    assert seen == {"verify": False, "use_text2cypher": False,
                    "use_graph_expansion": True}
    assert out["feature_flags"]["verify"] is False

# __A2__
