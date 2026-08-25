"""Embedding pipeline using sentence-transformers."""

from __future__ import annotations

import logging
import time
from typing import Protocol

import numpy as np

from src.config import get_settings
from src.data_loader import searchable_text

logger = logging.getLogger(__name__)


class TextEncoder(Protocol):
    def encode(
        self,
        texts: list[str],
        normalize_embeddings: bool = True
    ) -> np.ndarray:
        ...


class EmbeddingModel:
    def __init__(
        self,
        encoder: TextEncoder | None = None,
        model_name: str | None = None
    ) -> None:
        self.model_name = model_name or get_settings().embedding_model_name
        self._encoder = encoder

    def load(self) -> TextEncoder:
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model %s", self.model_name)
            self._encoder = SentenceTransformer(self.model_name)

        return self._encoder

    def embed_texts(
        self,
        texts: list[str]
    ) -> tuple[np.ndarray, float]:

        start = time.perf_counter()

        if not texts:
            elapsed = (time.perf_counter() - start) * 1000
            return np.zeros((0, 384), dtype="float32"), elapsed

        vectors = self.load().encode(
            texts,
            normalize_embeddings=True
        )

        matrix = np.asarray(vectors, dtype="float32")

        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)

        elapsed = (time.perf_counter() - start) * 1000

        return matrix, elapsed

    def embed_query(
        self,
        query: str
    ) -> tuple[np.ndarray, float]:

        matrix, elapsed = self.embed_texts([query])

        return matrix[0], elapsed

    def embed_searchable(
        self,
        records: list
    ) -> tuple[np.ndarray, float]:

        texts = [
            searchable_text(record)
            for record in records
        ]

        return self.embed_texts(texts)


_embedding_model = EmbeddingModel()


def embed_texts(texts: list[str]):
    return _embedding_model.embed_texts(texts)
