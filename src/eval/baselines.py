"""Three-system comparison on a common interface (Phase F8).

Systems (identical questions, identical order):
- ``LLM_Only``    — LLM with no retrieval. When no live LLM is configured
  (``settings.llm_model`` empty, as in this environment where all provider
  keys are invalid/expired) this returns an explicit unavailable answer with
  ``llm_available=False`` rather than fabricating a response.
- ``Vector_Only`` — hybrid vector/fulltext search over Chunk nodes only,
  extractive composition (no KG templates, no graph expansion, no verifier).
- ``KG_Hybrid``   — full pipeline (``src.qa.answerer.answer``).

Ablation:
- ``KG_Hybrid_NoVerifier`` — identical to KG_Hybrid with ``verify=False``.

``tokens`` is a whitespace word-count proxy (prompt/context words + answer
words). It is NOT a billed-token count and no currency cost is derived from
it, because no live provider returned usage in this environment.
"""

import time
from typing import Any, Dict

from src.config import logger, settings
from src.llm import _resolve_key, _resolve_provider, complete_text
from src.qa.answerer import answer
from src.retrieval.vector import hybrid_vector_search


def _words(text: str) -> int:
    return len(str(text).split())


def llm_available() -> bool:
    """True only when a model id is configured and a key resolves."""
    if not settings.llm_model:
        return False
    return bool(_resolve_key(_resolve_provider()))


class LLMOnlyBaseline:
    def run(self, question: str) -> Dict[str, Any]:
        # G5/W6: placeholder must never be scored as a real baseline.
        start = time.time()
        available = llm_available()
        ans = "LLM unavailable (no live LLM configured)."
        if available:
            try:
                ans = complete_text(
                    "You are a medical assistant. Answer from general knowledge only.", question, temperature=0.0
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("LLM-only call failed: %s", e)
                ans = "LLM unavailable (provider error)."
                available = False
        return {
            "answer": ans,
            "citations": [],
            "contexts": [],
            "latency_ms": round((time.time() - start) * 1000, 2),
            "tokens": _words(question) + _words(ans),
            "llm_available": available,
        }


class VectorOnlyBaseline:
    """Vector/fulltext-only retrieval + extractive composition.

    Includes the same safety refusal behaviour as the hybrid for
    out-of-scope phrasing? No — deliberately not: this arm isolates
    retrieval-only answering. It refuses only when no chunk is retrieved.
    """

    def run(self, question: str) -> Dict[str, Any]:
        start = time.time()
        chunks = hybrid_vector_search(question, limit=3)
        citations = [{"doc": c.get("doc"), "workflow": c.get("workflow"), "page": c.get("page")} for c in chunks]
        contexts = [c.get("quote", "") for c in chunks]
        if not chunks:
            ans = "Not found in the provided ICMR STWs."
        else:
            ans = "Based on retrieved chunks:\n" + "\n".join(
                f"- {c.get('quote')} [{str(c.get('workflow', 'STW')).upper()}, p. {c.get('page', 1)}]" for c in chunks
            )
        return {
            "answer": ans,
            "citations": citations,
            "contexts": contexts,
            "latency_ms": round((time.time() - start) * 1000, 2),
            "tokens": sum(_words(c) for c in contexts) + _words(ans),
            "llm_available": False,
        }


class HybridPipeline:
    def __init__(self, verify: bool = True, use_text2cypher: bool = True,
                 use_graph_expansion: bool = True) -> None:
        self.verify = verify
        self.use_text2cypher = use_text2cypher
        self.use_graph_expansion = use_graph_expansion

    @property
    def feature_flags(self):
        return {"verify": self.verify, "use_text2cypher": self.use_text2cypher,
                "use_graph_expansion": self.use_graph_expansion}

    def run(self, question: str) -> Dict[str, Any]:
        start = time.time()
        res = answer(question, verify=self.verify,
                     use_text2cypher=self.use_text2cypher,
                     use_graph_expansion=self.use_graph_expansion)
        contexts = [e.get("quote", "") for e in res.evidence]
        return {
            "answer": res.answer,
            "citations": res.citations,
            "contexts": contexts,
            "latency_ms": round((time.time() - start) * 1000, 2),
            "tokens": sum(_words(c) for c in contexts) + _words(res.answer),
            "llm_available": llm_available(),
            "refused": bool(res.refused),
            "verifier": res.verifier,
            "feature_flags": getattr(res, "feature_flags", None) or self.feature_flags,
        }
