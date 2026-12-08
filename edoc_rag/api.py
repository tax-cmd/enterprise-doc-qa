"""FastAPI 服务：HTTP 问答、检索、重建与增量更新。"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import PROJECT_ROOT
from .data_source import load_local_documents
from .system import EnterpriseRAGSystem

_SYSTEM: EnterpriseRAGSystem | None = None


def get_system() -> EnterpriseRAGSystem:
    global _SYSTEM
    if _SYSTEM is None:
        _SYSTEM = EnterpriseRAGSystem()
        _SYSTEM.ensure_ready()
    return _SYSTEM


class AskRequest(BaseModel):
    query: str
    top_k: int | None = None
    nprobe: int | None = None
    optimized: bool = False
    provider: str | None = Field(default=None, description="auto / hunyuan / qwen")
    threshold: float | None = Field(default=None, description="绝对相似度阈值，覆盖配置")
    relative_threshold: float | None = Field(default=None, description="相对最高分比例阈值")


class SearchRequest(BaseModel):
    query: str
    top_k: int | None = None
    nprobe: int | None = None
    threshold: float | None = Field(default=None, description="绝对相似度阈值，覆盖配置")
    relative_threshold: float | None = Field(default=None, description="相对最高分比例阈值")


class RebuildRequest(BaseModel):
    documents: list[dict] | None = None
    source: str | None = Field(default=None, description="sample / local / api")


class RefreshRequest(BaseModel):
    documents: list[dict] | None = None
    api_url: str | None = None


class JudgeRequest(BaseModel):
    query: str
    answer: str
    sources: list[dict] | None = None
    expected: str | None = None
    provider: str | None = Field(default=None, description="auto / hunyuan / qwen")


def create_app() -> FastAPI:
    app = FastAPI(title="企业文档问答系统", version="1.0.0")

    @app.get("/")
    def index():
        page = PROJECT_ROOT / "web" / "index.html"
        return FileResponse(page) if page.exists() else {"message": "API 已启动"}

    @app.get("/api/meta")
    def meta():
        return get_system().status()

    @app.post("/api/model/ping")
    def model_ping(provider: str | None = None):
        return get_system().ping_llm(provider)

    @app.post("/api/eval/judge")
    def judge(request: JudgeRequest):
        return get_system().judge(
            request.query, request.answer, request.sources, request.expected,
            request.provider,
        )

    @app.post("/api/ask")
    def ask(request: AskRequest):
        return get_system().answer(request.query, request.top_k, request.nprobe,
                                   request.optimized, request.provider, request.threshold,
                                   request.relative_threshold)

    @app.post("/api/search")
    def search(request: SearchRequest):
        results = get_system().search(request.query, request.top_k, request.nprobe,
                                      request.threshold, request.relative_threshold)
        return {"count": len(results), "results": [item.to_dict() for item in results]}

    @app.post("/api/rebuild")
    def rebuild(request: RebuildRequest):
        system = get_system()
        if request.source:
            system.config["data"]["source"] = request.source
        system.bootstrap(raw_data=request.documents).save()
        return system.status()

    @app.post("/api/refresh")
    def refresh(request: RefreshRequest):
        return {"added": get_system().refresh(api_url=request.api_url,
                                              raw_data=request.documents)}

    @app.post("/api/updater/start")
    def start_updater(interval: int = 86400):
        system = get_system()
        system.start_update_scheduler(interval=interval)
        return system.status()

    @app.post("/api/updater/stop")
    def stop_updater():
        system = get_system()
        system.stop_update_scheduler()
        return system.status()

    return app


app = create_app()
