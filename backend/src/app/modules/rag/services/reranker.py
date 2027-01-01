"""Order chunks by reading the query and each chunk together."""

import asyncio
from threading import Lock
from typing import Any

from app.modules.rag.schemas.search import SearchHitData


class Reranker:
    """A local cross-encoder, downloaded and loaded on first use."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: Any = None
        self._lock = Lock()

    async def rank(self, query: str, hits: list[SearchHitData]) -> list[SearchHitData]:
        """Return the hits with the best match for the query first."""
        if len(hits) < 2:
            return hits
        scores = await asyncio.to_thread(self._score, query, hits)
        ranked = sorted(
            zip(scores, hits, strict=True), key=lambda pair: pair[0], reverse=True
        )
        return [hit for _, hit in ranked]

    def _score(self, query: str, hits: list[SearchHitData]) -> list[float]:
        with self._lock:
            if self._model is None:
                # Optional dependency, installed with the qdrant extra.
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._model = TextCrossEncoder(self._model_name)
        return list(self._model.rerank(query, [hit.content for hit in hits]))
