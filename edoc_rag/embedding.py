"""Step 3：文本向量化。

默认使用 Transformers 的 [CLS] 隐藏状态（与 chapter11.py 一致）；
模型不可用时自动降级为确定性哈希向量，保证项目离线可运行。
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np


class TransformerEmbedder:
    """使用 AutoTokenizer/AutoModel 生成句向量（CLS / mean pooling）。"""

    def __init__(
        self,
        model_name: str,
        max_length: int = 512,
        pooling: str = "cls",
        batch_size: int = 16,
        device: str = "cpu",
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        def load(local_only: bool):
            tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
            model = AutoModel.from_pretrained(model_name, local_files_only=local_only)
            return tokenizer, model

        try:
            self.tokenizer, self.model = load(True)
        except Exception:
            self.tokenizer, self.model = load(False)

        self.model.to(device)
        self.model.eval()
        self.torch = torch
        self.max_length = max_length
        self.pooling = pooling
        self.batch_size = batch_size
        self.device = device
        self.model_name = model_name
        with torch.no_grad():
            probe = self.tokenizer("向量维度探测", return_tensors="pt", truncation=True,
                                   max_length=max_length).to(device)
            self.dim = int(self.model(**probe).last_hidden_state.shape[-1])

    def generate_embedding(self, text: str) -> np.ndarray:
        """单条文本 -> 一维向量，对应 chapter11.py 的 generate_embedding。"""
        return self.generate_embeddings([text])[0]

    def generate_embeddings(self, texts: list[str]) -> np.ndarray:
        """批量生成向量，返回 float32 矩阵 (n, dim)。"""
        vectors: list[np.ndarray] = []
        with self.torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start:start + self.batch_size]
                inputs = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=self.max_length,
                ).to(self.device)
                hidden = self.model(**inputs).last_hidden_state
                if self.pooling == "mean":
                    mask = inputs["attention_mask"].unsqueeze(-1)
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                else:
                    pooled = hidden[:, 0, :]
                vectors.append(pooled.cpu().numpy().astype("float32"))
        return np.vstack(vectors) if vectors else np.zeros((0, self.dim), dtype="float32")


class HashEmbedder:
    """离线降级方案：字符 uni/bi-gram 哈希投影，确定性且无需下载模型。"""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.model_name = "hash-fallback"

    def generate_embedding(self, text: str) -> np.ndarray:
        return self._embed(text)

    def generate_embeddings(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        return np.vstack([self._embed(text) for text in texts])

    def _embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype="float32")
        tokens = re.findall(r"[\u4e00-\u9fff]|[a-zA-Z0-9]+", str(text).lower())
        grams = tokens + [f"{a}{b}" for a, b in zip(tokens, tokens[1:])]
        for gram in grams:
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            vector[value % self.dim] += 1.0 if value & 1 else -1.0
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector


def create_embedder(config: dict[str, Any]) -> TransformerEmbedder | HashEmbedder:
    """优先加载配置中的模型列表，全部失败时使用哈希嵌入。"""
    embedding_cfg = config.get("embedding", {})
    candidates = embedding_cfg.get("model_candidates") or [embedding_cfg.get("model_name")]
    kwargs = {
        "max_length": embedding_cfg.get("max_length", 512),
        "pooling": embedding_cfg.get("pooling", "cls"),
        "batch_size": embedding_cfg.get("batch_size", 16),
        "device": embedding_cfg.get("device", "cpu"),
    }

    for model_name in candidates:
        if not model_name:
            continue
        try:
            embedder = TransformerEmbedder(model_name, **kwargs)
            print(f"Embedding 模型加载成功: {model_name} (dim={embedder.dim})")
            return embedder
        except Exception as exc:
            print(f"Embedding 模型 {model_name} 不可用: {type(exc).__name__}: {exc}")

    print("所有 Embedding 模型不可用，使用离线哈希向量。")
    return HashEmbedder(embedding_cfg.get("hash_dim", 256))
