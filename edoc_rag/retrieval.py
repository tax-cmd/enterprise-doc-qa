"""Step 4-5：向量检索、IVF/IVFPQ 检索、余弦重排序与动态参数查询。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .embedding import HashEmbedder, TransformerEmbedder
from .indexing import FaissIndex


@dataclass
class SearchResult:
    id: str
    title: str
    abstract: str
    distance: float
    keywords: list[str] = field(default_factory=list)
    embedding: np.ndarray | None = None
    similarity_score: float | None = None

    def to_dict(self, include_embedding: bool = False) -> dict[str, Any]:
        data = {
            "id": self.id,
            "title": self.title,
            "abstract": self.abstract,
            "distance": float(self.distance),
            "keywords": self.keywords,
        }
        if self.similarity_score is not None:
            data["similarity_score"] = float(self.similarity_score)
        if include_embedding and self.embedding is not None:
            data["embedding"] = self.embedding.tolist()
        return data


class Retriever:
    """持有索引与文档库，提供 chapter11.py 中的各类检索函数。"""

    def __init__(
        self,
        index: FaissIndex,
        docstore: pd.DataFrame,
        embedder: TransformerEmbedder | HashEmbedder,
    ) -> None:
        self.index = index
        self.docstore = docstore
        self.embedder = embedder

    def _to_results(self, distances: np.ndarray, indices: np.ndarray) -> list[SearchResult]:
        results: list[SearchResult] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.docstore):
                continue
            row = self.docstore.iloc[int(idx)]
            embedding = row.get("embedding")
            results.append(
                SearchResult(
                    id=str(row["id"]),
                    title=str(row["title"]),
                    abstract=str(row["abstract"]),
                    distance=float(dist),
                    keywords=list(row.get("keywords", []) or []),
                    embedding=np.asarray(embedding) if embedding is not None else None,
                )
            )
        return results

    def search_similar_documents(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """平面索引检索（chapter11.py: search_similar_documents）。"""
        query_embedding = self.embedder.generate_embedding(query)
        distances, indices = self.index.search(query_embedding, top_k)
        return self._to_results(distances, indices)

    def search_documents(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """倒排索引检索（chapter11.py: search_medical_documents）。"""
        return self.search_similar_documents(query, top_k)

    def search_optimized_documents(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """IVFPQ 优化检索（chapter11.py: search_optimized_medical_documents）。"""
        return self.search_similar_documents(query, top_k)

    def dynamic_search_documents(
        self, query: str, top_k: int = 5, nprobe: int = 10
    ) -> list[SearchResult]:
        """动态调节 nprobe / top_k（chapter11.py: dynamic_search_medical_documents）。"""
        query_embedding = self.embedder.generate_embedding(query)
        distances, indices = self.index.search(query_embedding, top_k, nprobe=nprobe)
        return self._to_results(distances, indices)

    def rerank_results(
        self,
        query_embedding: np.ndarray,
        initial_results: list[SearchResult],
        sort: bool = True,
    ) -> list[SearchResult]:
        """按余弦相似度打分；sort=True 时重排序（chapter11.py: rerank_results）。"""
        query_vector = np.asarray(query_embedding, dtype="float64").reshape(1, -1)
        reranked: list[SearchResult] = []
        for result in initial_results:
            if result.embedding is None:
                result.similarity_score = -float(result.distance)
                reranked.append(result)
                continue
            doc_vector = np.asarray(result.embedding, dtype="float64").reshape(1, -1)
            result.similarity_score = float(cosine_similarity(query_vector, doc_vector)[0][0])
            reranked.append(result)
        if sort:
            reranked.sort(key=lambda item: item.similarity_score or 0.0, reverse=True)
        return reranked
