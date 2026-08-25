"""Okapi BM25 keyword retrieval implemented explicitly for interviewability."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class BM25Index:
    """Classic BM25 (k1=1.5, b=0.75) over historical incident text."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_ids: list[str] = []
        self.doc_len: list[int] = []
        self.avgdl = 0.0
        self.df: dict[str, int] = defaultdict(int)
        self.tf: list[Counter[str]] = []
        self.n_docs = 0

    def build(self, documents: dict[str, str]) -> None:
        self.doc_ids = []
        self.doc_len = []
        self.df = defaultdict(int)
        self.tf = []
        for doc_id, text in documents.items():
            tokens = tokenize(text)
            counts = Counter(tokens)
            self.doc_ids.append(doc_id)
            self.doc_len.append(len(tokens))
            self.tf.append(counts)
            for term in counts:
                self.df[term] += 1
        self.n_docs = len(self.doc_ids)
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0

    def _idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def score(self, query: str) -> dict[str, float]:
        query_terms = tokenize(query)
        scores = {doc_id: 0.0 for doc_id in self.doc_ids}
        if not query_terms or not self.n_docs:
            return scores
        for index, doc_id in enumerate(self.doc_ids):
            length = self.doc_len[index] or 1
            denom_norm = self.k1 * (1 - self.b + self.b * length / (self.avgdl or 1.0))
            total = 0.0
            counts = self.tf[index]
            for term in query_terms:
                freq = counts.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf(term)
                total += idf * (freq * (self.k1 + 1)) / (freq + denom_norm)
            scores[doc_id] = total
        return scores

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        scored = self.score(query)
        ordered = sorted(scored.items(), key=lambda item: item[1], reverse=True)
        return [(doc_id, score) for doc_id, score in ordered[:top_k] if score > 0]
