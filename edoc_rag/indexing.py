"""Step 4：FAISS 索引构建（Flat / IVF / IVFPQ）、增量更新与持久化。"""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np


class FaissIndex:
    """封装 chapter11.py 中的三种索引结构，并补充保存/加载与增量写入。"""

    def __init__(self, dim: int, config: dict | None = None) -> None:
        config = config or {}
        self.dim = dim
        self.index_type = config.get("type", "flat")
        self.nlist = int(config.get("nlist", 100))
        self.m = int(config.get("m", 8))
        self.n_bits = int(config.get("n_bits", 8))
        self.nprobe = int(config.get("nprobe", 10))
        self.index: faiss.Index | None = None
        self.id_to_index: dict[int, str] = {}

    def build(self, embeddings: np.ndarray, doc_ids: list[str] | None = None) -> "FaissIndex":
        vectors = np.ascontiguousarray(embeddings, dtype="float32")
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"向量维度应为 (n, {self.dim})，实际为 {vectors.shape}")

        if self.index_type == "flat":
            self.index = faiss.IndexFlatL2(self.dim)
        elif self.index_type == "ivf":
            quantizer = faiss.IndexFlatL2(self.dim)
            nlist = min(self.nlist, max(1, len(vectors) // 4))
            self.index = faiss.IndexIVFFlat(quantizer, self.dim, nlist, faiss.METRIC_L2)
            self.index.train(vectors)
            self.index.nprobe = self.nprobe
        elif self.index_type == "ivfpq":
            quantizer = faiss.IndexFlatL2(self.dim)
            nlist = min(self.nlist, max(1, len(vectors) // 4))
            m = self._valid_m(self.m)
            # PQ 每个子量化器需要至少 2^n_bits 条训练样本；小语料自动降低位数。
            n_bits = min(self.n_bits, max(1, int(np.log2(max(2, len(vectors))))))
            self.index = faiss.IndexIVFPQ(quantizer, self.dim, nlist, m, n_bits)
            self.index.train(vectors)
            self.index.nprobe = self.nprobe
        else:
            raise ValueError(f"未知索引类型: {self.index_type}")

        self.index.add(vectors)
        self._sync_id_map(doc_ids)
        return self

    def _valid_m(self, requested: int) -> int:
        """PQ 子向量数必须能整除向量维度。"""
        for candidate in range(min(requested, self.dim), 0, -1):
            if self.dim % candidate == 0:
                return candidate
        return 1

    def _sync_id_map(self, doc_ids: list[str] | None) -> None:
        if doc_ids is not None:
            self.id_to_index = dict(zip(range(len(doc_ids)), doc_ids))
        elif not self.id_to_index:
            self.id_to_index = {i: str(i) for i in range(self.ntotal)}

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal) if self.index is not None else 0

    def search(self, query_embedding: np.ndarray, top_k: int = 5, nprobe: int | None = None):
        """返回 (distances, indices)，indices 中 -1 表示结果不足。"""
        if self.index is None:
            raise RuntimeError("索引尚未构建，请先调用 build()")
        if nprobe is not None and hasattr(self.index, "nprobe"):
            self.index.nprobe = nprobe
        query = np.ascontiguousarray(query_embedding, dtype="float32")
        if query.ndim == 1:
            query = query.reshape(1, -1)
        k = min(top_k, self.ntotal)
        if k == 0:
            return np.empty((1, 0)), np.empty((1, 0), dtype="int64")
        return self.index.search(query, k)

    def add(self, embeddings: np.ndarray, doc_ids: list[str] | None = None) -> None:
        """增量写入向量（对应 update_knowledge_base），并更新 ID 映射。"""
        if self.index is None:
            raise RuntimeError("索引尚未构建，请先调用 build()")
        vectors = np.ascontiguousarray(embeddings, dtype="float32")
        start = self.ntotal
        self.index.add(vectors)
        if doc_ids:
            for offset, doc_id in enumerate(doc_ids):
                self.id_to_index[start + offset] = doc_id

    def save(self, index_path: str | Path, metadata_path: str | Path | None = None) -> None:
        if self.index is None:
            raise RuntimeError("索引尚未构建，无法保存")
        index_path = Path(index_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))
        meta_path = metadata_path or index_path.with_suffix(".json")
        with Path(meta_path).open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "dim": self.dim,
                    "index_type": self.index_type,
                    "nlist": self.nlist,
                    "m": self.m,
                    "n_bits": self.n_bits,
                    "nprobe": self.nprobe,
                    "id_to_index": {str(k): v for k, v in self.id_to_index.items()},
                },
                fh,
                ensure_ascii=False,
                indent=2,
            )

    @classmethod
    def load(cls, index_path: str | Path, metadata_path: str | Path | None = None) -> "FaissIndex":
        index_path = Path(index_path)
        meta_path = metadata_path or index_path.with_suffix(".json")
        with Path(meta_path).open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        instance = cls(meta["dim"], meta)
        instance.index = faiss.read_index(str(index_path))
        instance.id_to_index = {int(k): v for k, v in meta.get("id_to_index", {}).items()}
        return instance
