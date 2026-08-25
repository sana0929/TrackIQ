"""Hybrid retrieval: FAISS semantic search + BM25 keyword search."""

from __future__ import annotations

import time

from src.config import get_settings
from src.keyword_search import BM25Index
from src.models import RetrievedIncident
from src.vector_store import VectorStore


def min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    values = list(scores.values())
    low = min(values)
    high = max(values)
    if high - low < 1e-12:
        return {key: (1.0 if value > 0 else 0.0) for key, value in scores.items()}
    return {key: (value - low) / (high - low) for key, value in scores.items()}


class HybridRetriever:
    def __init__(
        self,
        vector_store: VectorStore,
        bm25: BM25Index,
        semantic_weight: float | None = None,
        keyword_weight: float | None = None,
        top_k: int | None = None,
    ) -> None:
        settings = get_settings()
        self.vector_store = vector_store
        self.bm25 = bm25
        self.semantic_weight = (
            semantic_weight if semantic_weight is not None else settings.semantic_weight
        )
        self.keyword_weight = (
            keyword_weight if keyword_weight is not None else settings.keyword_weight
        )
        self.top_k = top_k if top_k is not None else settings.retrieval_top_k

    def retrieve(
        self,
        query: str,
        query_vector,
        extra_k: int | None = None,
    ) -> tuple[list[RetrievedIncident], float]:
        """Return top hybrid candidates. extra_k pulls a wider pool for ranking."""
        start = time.perf_counter()
        pool = extra_k or max(self.top_k * 3, 10)
        semantic_hits = self.vector_store.search(query_vector, top_k=pool)
        keyword_hits = self.bm25.search(query, top_k=pool)

        semantic_raw = {incident_id: score for incident_id, score in semantic_hits}
        keyword_raw = {incident_id: score for incident_id, score in keyword_hits}
        semantic_norm = min_max_normalize(semantic_raw)
        keyword_norm = min_max_normalize(keyword_raw)

        merged = set(semantic_norm) | set(keyword_norm)
        ranked: list[RetrievedIncident] = []
        for incident_id in merged:
            semantic = semantic_norm.get(incident_id, 0.0)
            keyword = keyword_norm.get(incident_id, 0.0)
            hybrid = self.semantic_weight * semantic + self.keyword_weight * keyword
            ranked.append(
                RetrievedIncident(
                    incident_id=incident_id,
                    semantic_score=round(semantic, 4),
                    keyword_score=round(keyword, 4),
                    hybrid_score=round(hybrid, 4),
                )
            )
        ranked.sort(key=lambda item: item.hybrid_score, reverse=True)
        elapsed = (time.perf_counter() - start) * 1000
        return ranked[: self.top_k], elapsed
