"""完整 RAG 系统装配：数据 → 嵌入 → 索引 → 检索 → 重排 → 生成 → 更新。"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import llm
from .config import PROJECT_ROOT, load_config, resolve_path
from .data_source import clean_data, fetch_enterprise_data, load_documents
from .embedding import HashEmbedder, TransformerEmbedder, create_embedder
from .generation import Generator, create_generator
from .indexing import FaissIndex
from .retrieval import Retriever, SearchResult


def format_threshold_summary(trace: dict[str, Any]) -> str:
    """把阈值过滤过程转成可读说明，供 CLI / API / 前端展示。"""
    before = trace.get("retrieved_before_filter", 0)
    after = trace.get("retrieved_after_filter", 0)
    blocked = trace.get("blocked_by_threshold", before - after)
    cutoff = trace.get("score_threshold")
    relative = trace.get("relative_threshold")

    if cutoff is None and relative is None:
        return (
            f"阈值说明：未启用阈值过滤（当前为哈希降级嵌入）；"
            f"召回 {before} 篇，最终保留 {after} 篇。"
        )

    lines = [
        f"阈值说明：原始召回 {before} 篇；"
        f"绝对阈值 {cutoff}，相对阈值 {relative}；"
        f"最高分 {trace.get('best_score')}，最终 cutoff {trace.get('effective_threshold')}。"
    ]
    candidates = trace.get("candidates") or []
    if candidates:
        score_text = "、".join(
            f"{item['id']}={item['score']:.4f}" for item in candidates
        )
        lines.append(f"各候选相似度：{score_text}。")
    kept_ids = ", ".join(item["id"] for item in candidates
                         if item["score"] >= (trace.get("effective_threshold") or 0.0)) or "无"
    lines.append(
        f"阈值拦截 {blocked} 篇，最终保留 {after} 篇（{kept_ids}）。"
    )
    return "\n".join(lines)


class EnterpriseRAGSystem:
    """按 chapter11.py 全流程实现的企业文档问答系统。"""

    def __init__(
        self,
        config_path: str | Path | None = None,
        embedder: TransformerEmbedder | HashEmbedder | None = None,
        generator: Generator | None = None,
    ) -> None:
        self.config = load_config(config_path)
        self.embedder = embedder or create_embedder(self.config)
        self.generator: Generator = generator or create_generator(self.config)
        self.docstore: pd.DataFrame = pd.DataFrame()
        self.index: FaissIndex | None = None
        self.retriever: Retriever | None = None
        self._stop_event = threading.Event()
        self._updater: threading.Thread | None = None

    @property
    def ready(self) -> bool:
        return self.index is not None and self.retriever is not None and not self.docstore.empty

    def bootstrap(self, raw_data: list[dict[str, Any]] | None = None) -> "EnterpriseRAGSystem":
        """加载/清洗文档、生成嵌入并构建 FAISS 索引。"""
        self.docstore = clean_data(raw_data) if raw_data is not None else load_documents(self.config)
        if self.docstore.empty:
            raise ValueError("没有可用于建立索引的文档，请检查数据源配置。")

        texts = (self.docstore["title"] + " " + self.docstore["abstract"]).tolist()
        embeddings = self.embedder.generate_embeddings(texts)
        self.docstore["embedding"] = list(embeddings)

        self.index = FaissIndex(int(embeddings.shape[1]), self.config["index"])
        self.index.build(embeddings, self.docstore["id"].tolist())
        self.retriever = Retriever(self.index, self.docstore, self.embedder)
        print(f"知识库构建完成：{self.index.ntotal} 篇文档，索引类型 {self.index.index_type}。")
        return self

    def _paths(self) -> tuple[Path, Path]:
        storage = self.config.get("storage", {})
        directory = resolve_path(storage.get("dir", "var"))
        return (
            directory / storage.get("index_file", "faiss.index"),
            directory / storage.get("docstore_file", "docstore.json"),
        )

    def save(self) -> None:
        if not self.ready:
            raise RuntimeError("系统尚未构建完成，无法保存。")
        index_path, docstore_path = self._paths()
        self.index.save(index_path)
        records = []
        for _, row in self.docstore.iterrows():
            record = {
                "id": str(row["id"]),
                "title": str(row["title"]),
                "abstract": str(row["abstract"]),
                "keywords": list(row.get("keywords", []) or []),
                "embedding": np.asarray(row["embedding"]).tolist(),
            }
            records.append(record)
        docstore_path.parent.mkdir(parents=True, exist_ok=True)
        with docstore_path.open("w", encoding="utf-8") as fh:
            json.dump(records, fh, ensure_ascii=False, indent=2)

    def load(self) -> "EnterpriseRAGSystem":
        """加载已持久化的索引与文档库，跳过重复构建。"""
        index_path, docstore_path = self._paths()
        if not index_path.exists() or not docstore_path.exists():
            raise FileNotFoundError("未找到已保存的索引，请先执行 bootstrap()。")
        self.index = FaissIndex.load(index_path)
        with docstore_path.open("r", encoding="utf-8") as fh:
            records = json.load(fh)
        for record in records:
            record["embedding"] = np.asarray(record["embedding"], dtype="float32")
        self.docstore = pd.DataFrame(records)
        self.retriever = Retriever(self.index, self.docstore, self.embedder)
        print(f"已加载知识库：{self.index.ntotal} 篇文档。")
        return self

    def ensure_ready(self) -> None:
        if not self.ready:
            index_path, docstore_path = self._paths()
            if index_path.exists() and docstore_path.exists():
                self.load()
            else:
                self.bootstrap()

    def _search_internal(
        self,
        query: str,
        top_k: int | None = None,
        nprobe: int | None = None,
        threshold: float | None = None,
        relative_threshold: float | None = None,
    ) -> tuple[list[SearchResult], dict[str, Any]]:
        """检索打分并按绝对/相对阈值过滤，返回结果与过程信息。"""
        self.ensure_ready()
        index_cfg = self.config["index"]
        retrieval_cfg = self.config.get("retrieval", {})
        k = top_k or index_cfg.get("top_k", 5)
        probe = nprobe if nprobe is not None else index_cfg.get("nprobe", 10)
        cutoff = threshold if threshold is not None else retrieval_cfg.get("score_threshold")
        relative = (
            relative_threshold if relative_threshold is not None
            else retrieval_cfg.get("relative_threshold")
        )
        # 哈希降级向量的分数不代表语义相似度；未显式指定阈值时不过滤，避免误杀。
        if isinstance(self.embedder, HashEmbedder) and threshold is None and relative_threshold is None:
            cutoff, relative = None, None

        results = self.retriever.dynamic_search_documents(query, top_k=k, nprobe=probe)
        before_filter = len(results)

        # cosine 分数才可与阈值比较；即使关闭重排序也补算分数但不打乱顺序。
        query_embedding = self.embedder.generate_embedding(query)
        results = self.retriever.rerank_results(
            query_embedding, results, sort=retrieval_cfg.get("use_rerank", True)
        )

        candidates = [
            {
                "id": item.id,
                "title": item.title,
                "score": round(float(item.similarity_score), 6),
            }
            for item in results if item.similarity_score is not None
        ]
        scores = [item["score"] for item in candidates]
        best_score = max(scores) if scores else 0.0
        effective_cutoff = 0.0
        if cutoff is not None:
            effective_cutoff = max(effective_cutoff, float(cutoff))
        if relative is not None:
            effective_cutoff = max(effective_cutoff, best_score * float(relative))
        if cutoff is not None or relative is not None:
            results = [item for item in results
                       if item.similarity_score is not None
                       and item.similarity_score >= effective_cutoff]

        trace = {
            "top_k": k,
            "nprobe": probe,
            "score_threshold": cutoff,
            "relative_threshold": relative,
            "best_score": round(best_score, 6),
            "effective_threshold": round(effective_cutoff, 6),
            "retrieved_before_filter": before_filter,
            "blocked_by_threshold": before_filter - len(results),
            "retrieved_after_filter": len(results),
            "candidates": candidates,
            "reranked": retrieval_cfg.get("use_rerank", True),
        }
        return results, trace

    def search(
        self,
        query: str,
        top_k: int | None = None,
        nprobe: int | None = None,
        threshold: float | None = None,
        relative_threshold: float | None = None,
    ) -> list[SearchResult]:
        """动态检索：可覆盖 top_k / nprobe / 绝对阈值 / 相对阈值。"""
        results, _ = self._search_internal(query, top_k, nprobe, threshold, relative_threshold)
        return results

    def answer(
        self,
        query: str,
        top_k: int | None = None,
        nprobe: int | None = None,
        optimized: bool = False,
        provider: str | None = None,
        threshold: float | None = None,
        relative_threshold: float | None = None,
    ) -> dict[str, Any]:
        """检索增强问答，provider / 阈值可临时覆盖配置。"""
        results, search_trace = self._search_internal(
            query, top_k, nprobe, threshold, relative_threshold
        )
        if optimized:
            answer = self.generator.generate_professional_response(query, results,
                                                                   provider=provider)
        else:
            answer = self.generator.generate_response(query, results, provider=provider)
        return {
            "query": query,
            "answer": answer,
            "sources": [result.to_dict() for result in results],
            "retrieval_summary": format_threshold_summary(search_trace),
            "trace": {
                "embedding_model": self.embedder.model_name,
                "embedding_dim": int(self.embedder.dim),
                "index_type": self.index.index_type if self.index else None,
                "index_total": self.index.ntotal if self.index else 0,
                **search_trace,
                "generator": getattr(self.generator, "model_name", "extractive"),
                "provider": llm.resolve_provider(self.config, provider),
            },
        }

    def answer_document_query(self, query: str) -> dict[str, Any]:
        """基础问答（chapter11.py: answer_medical_query）。"""
        return self.answer(query)

    def answer_query_with_optimization(self, query: str) -> dict[str, Any]:
        """优化提示词后的问答（chapter11.py: answer_medical_query_with_optimization）。"""
        return self.answer(query, optimized=True)

    def ping_llm(self, provider: str | None = None) -> dict[str, Any]:
        """测试当前选择的在线模型连通性。"""
        selected = llm.resolve_provider(self.config, provider)
        model = llm.model_name(self.config, selected)
        try:
            reply = llm.llm_invoke(
                "请仅回复 OK。", config=self.config, provider=selected,
                system="你是连通性测试助手。"
            )
        except Exception as exc:
            return {"ok": False, "provider": selected, "model": model, "error": str(exc)}
        return {
            "ok": bool(reply.strip()), "provider": selected, "model": model,
            "reply": reply.strip()[:100],
        }

    def judge(
        self,
        query: str,
        answer: str | dict[str, Any],
        sources: list[dict[str, Any]] | None = None,
        expected: str | None = None,
        provider: str | None = None,
    ) -> dict[str, Any]:
        """LLM-as-Judge：传入 answer() 的返回对象或答案字符串。"""
        if isinstance(answer, dict):
            sources = sources or answer.get("sources", [])
            answer = answer.get("answer", "")
        if sources is None:
            sources = [result.to_dict() for result in self.search(query)]
        try:
            return llm.llm_judge(query, answer, sources, expected=expected,
                                 config=self.config, provider=provider)
        except Exception as exc:
            return {"passed": False, "reason": f"评测调用失败: {exc}"}

    def refresh(self, api_url: str | None = None, raw_data: list[dict[str, Any]] | None = None) -> int:
        """单次增量更新知识库，返回本次新增文档数。"""
        self.ensure_ready()
        if raw_data is None:
            url = api_url or self.config["data"].get("api_url")
            raw_data = fetch_enterprise_data(url, self.config["data"].get("request_timeout", 15))
        if not raw_data:
            print("没有获取到新文档。")
            return 0

        incoming = clean_data(raw_data)
        existing_ids = set(self.docstore["id"].astype(str))
        incoming = incoming[~incoming["id"].isin(existing_ids)]
        if incoming.empty:
            print("新文档均已存在于知识库，无需更新。")
            return 0

        texts = (incoming["title"] + " " + incoming["abstract"]).tolist()
        embeddings = self.embedder.generate_embeddings(texts)
        self.index.add(embeddings, incoming["id"].tolist())
        incoming = incoming.copy()
        incoming["embedding"] = list(embeddings)
        self.docstore = pd.concat([self.docstore, incoming], ignore_index=True)
        self.save()
        print(f"知识库已更新，新增 {len(incoming)} 篇，当前共 {self.index.ntotal} 篇。")
        return len(incoming)

    def update_knowledge_base(self, api_url: str | None = None, interval: int | None = None) -> None:
        """阻塞式定时更新（chapter11.py: update_knowledge_base）。"""
        seconds = interval or self.config.get("update", {}).get("interval", 86400)
        while not self._stop_event.is_set():
            print("正在检查知识库更新...")
            self.refresh(api_url=api_url)
            self._stop_event.wait(seconds)

    def start_update_scheduler(self, api_url: str | None = None, interval: int | None = None) -> None:
        """在后台线程启动定时更新，避免阻塞问答服务。"""
        if self._updater and self._updater.is_alive():
            return
        self._stop_event.clear()
        self._updater = threading.Thread(
            target=self.update_knowledge_base,
            kwargs={"api_url": api_url, "interval": interval},
            daemon=True,
            name="knowledge-base-updater",
        )
        self._updater.start()

    def stop_update_scheduler(self) -> None:
        self._stop_event.set()
        if self._updater and self._updater.is_alive():
            self._updater.join(timeout=2)

    def status(self) -> dict[str, Any]:
        llm_info = llm.describe(self.config)
        active = llm_info["providers"][llm_info["provider"]]
        return {
            "ready": self.ready,
            "documents": len(self.docstore),
            "index_type": self.index.index_type if self.index else None,
            "index_total": self.index.ntotal if self.index else 0,
            "embedding_model": self.embedder.model_name,
            "embedding_dim": int(self.embedder.dim),
            "generator": getattr(self.generator, "model_name", "extractive"),
            "generation_backend": self.config.get("generation", {}).get("backend", "extractive"),
            "llm_provider": llm_info["provider"],
            "llm_model": llm_info["model"],
            "llm_configured": active["configured"],
            "llm_key": active["key"],
            "llm_providers": llm_info["providers"],
            "updater_running": bool(self._updater and self._updater.is_alive()),
            "project_root": str(PROJECT_ROOT),
        }
