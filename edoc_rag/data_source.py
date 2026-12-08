"""Step 1-2：数据源抓取、清洗与标准化。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .config import resolve_path


def fetch_enterprise_data(api_url: str, timeout: int = 15) -> list[dict[str, Any]] | None:
    """从企业文档 API 抓取原始数据（对应 chapter11.py 的 fetch_medical_data）。"""
    try:
        response = requests.get(api_url, timeout=timeout)
    except requests.RequestException as exc:
        print(f"抓取数据失败: {exc}")
        return None

    if response.status_code != 200:
        print(f"抓取数据失败，HTTP 状态码: {response.status_code}")
        return None

    payload = response.json()
    if isinstance(payload, dict):
        payload = payload.get("data", payload.get("documents", []))
    return payload if isinstance(payload, list) else None


def load_local_documents(path: str | Path) -> list[dict[str, Any]]:
    """加载本地 JSON 文档，便于无 API 环境构建知识库。"""
    file_path = resolve_path(path)
    with file_path.open("r", encoding="utf-8") as fh:
        documents = json.load(fh)
    if not isinstance(documents, list):
        raise ValueError(f"文档文件必须是 JSON 数组: {file_path}")
    return documents


def clean_text(text: Any) -> str:
    """去除首尾空白并把换行/多空格归一（中文场景保留大小写）。"""
    if text is None:
        return ""
    return " ".join(str(text).replace("\n", " ").split())


def clean_data(raw_data: list[dict[str, Any]] | None) -> pd.DataFrame:
    """清洗并标准化文档，返回包含 id/title/abstract/keywords 的 DataFrame。"""
    cleaned: list[dict[str, Any]] = []
    for item in raw_data or []:
        if not isinstance(item, dict):
            continue
        entry = {
            "id": str(item.get("id", "") or ""),
            "title": clean_text(item.get("title", "")),
            "abstract": clean_text(item.get("abstract", item.get("content", ""))),
            "keywords": item.get("keywords", []) or [],
        }
        if entry["title"] and entry["abstract"]:
            cleaned.append(entry)

    frame = pd.DataFrame(cleaned, columns=["id", "title", "abstract", "keywords"])
    if not frame.empty:
        missing_id = frame["id"].eq("")
        frame.loc[missing_id, "id"] = [f"DOC-{i:04d}" for i in range(missing_id.sum())]
        frame.drop_duplicates(subset=["id"], inplace=True)
        frame.reset_index(drop=True, inplace=True)
    return frame


def preprocess_documents(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """对原始文档字典做原地清洗（对应 chapter11.py 的 preprocess_documents）。"""
    for doc in documents:
        doc["title"] = clean_text(doc.get("title", ""))
        doc["abstract"] = clean_text(doc.get("abstract", doc.get("content", "")))
    return documents


def load_documents(config: dict[str, Any]) -> pd.DataFrame:
    """按照配置从 sample/local/api 三选一加载文档，失败时回退示例文档。"""
    data_cfg = config["data"]
    source = data_cfg.get("source", "sample")

    if source == "api":
        raw = fetch_enterprise_data(data_cfg["api_url"], data_cfg.get("request_timeout", 15))
        if raw:
            return clean_data(raw)
        print("API 无数据，回退到本地文档。")

    path = data_cfg.get("sample_file", "data/samples/enterprise_documents.json")
    if source == "local" and data_cfg.get("local_file"):
        path = data_cfg["local_file"]
    return clean_data(load_local_documents(path))
