from __future__ import annotations

import threading

import structlog

logger = structlog.get_logger()

_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    """Cross-encoder reranker. Lazy-loads model on first use.

    Falls back to original ordering if sentence-transformers is not installed.
    """

    def __init__(self, model: str = _MODEL_NAME) -> None:
        self._model_name = model
        self._model = None
        self._available: bool | None = None

    def _get_model(self):
        if self._available is False:
            return None
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                logger.info("reranker_loading", model=self._model_name,
                            note="first use — may download ~80 MB")
                self._model = CrossEncoder(self._model_name)
                self._available = True
                logger.info("reranker_loaded", model=self._model_name)
            except ImportError:
                self._available = False
                logger.warning("reranker_unavailable", reason="sentence-transformers not installed")
        return self._model

    def warm(self) -> None:
        """Trigger model load in a background thread so the first query isn't slow."""
        threading.Thread(target=self._get_model, daemon=True).start()

    def rerank(self, query: str, results: list, top_k: int) -> list:
        if not results:
            return results
        model = self._get_model()
        if model is None:
            return results[:top_k]
        pairs = [(query, r.chunk.text) for r in results]
        scores = model.predict(pairs)
        ranked = sorted(zip(scores, results), key=lambda x: float(x[0]), reverse=True)
        reranked = [r for _, r in ranked[:top_k]]
        logger.info("reranker_done", candidates=len(results), returned=len(reranked))
        return reranked
