"""FAISS vector store with local persistence."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import faiss
import numpy as np

from src.config import get_settings
from src.exceptions import MissingIndexError

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(
        self,
        index_path: Path | None = None,
        meta_path: Path | None = None,
    ) -> None:
        settings = get_settings()
        self.index_path = Path(index_path or settings.faiss_index_path)
        self.meta_path = Path(meta_path or settings.faiss_meta_path)
        self.index: faiss.Index | None = None
        self.ids: list[str] = []

    def exists(self) -> bool:
        return self.index_path.exists() and self.meta_path.exists()

    def build(self, vectors: np.ndarray, ids: list[str]) -> None:
        if len(ids) != len(vectors):
            raise ValueError("Vector count must match incident id count")
        matrix = np.asarray(vectors, dtype="float32")
        faiss.normalize_L2(matrix)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        self.index = index
        self.ids = list(ids)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_path))
        self.meta_path.write_text(json.dumps({"ids": self.ids}), encoding="utf-8")
        logger.info("Wrote FAISS index with %s vectors", len(ids))

    def load(self) -> None:
        if not self.exists():
            raise MissingIndexError(
                f"FAISS index not found at {self.index_path}. Run: python scripts/build_index.py"
            )
        self.index = faiss.read_index(str(self.index_path))
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.ids = list(meta["ids"])

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        if self.index is None:
            self.load()
        assert self.index is not None
        vector = np.asarray(query_vector, dtype="float32").reshape(1, -1)
        faiss.normalize_L2(vector)
        k = min(top_k, len(self.ids))
        if k == 0:
            return []
        scores, indices = self.index.search(vector, k)
        results: list[tuple[str, float]] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0:
                continue
            results.append((self.ids[int(idx)], float(score)))
        return results
