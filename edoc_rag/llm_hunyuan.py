"""腾讯混元（TokenHub）LLM 接入：OpenAI 兼容客户端封装与 LLM-as-Judge。"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from .config import PROJECT_ROOT

class LLMError(RuntimeError):
    """混元服务不可用（鉴权、额度、网络等）。"""


DEFAULT_LLM_CONFIG: dict[str, Any] = {
    "base_url": "https://tokenhub.tencentmaas.com/v1",
    "model_name": "hy4",
    "api_key_env": "TENCENT_API_KEY",
    "temperature": 0.1,
    "timeout": 30,
    "system_prompt": (
        "你是一个专业的AI Agent评测裁判。请严格按照评测规则输出JSON格式结果，"
        "不要输出任何多余内容。"
    ),
}


def load_env() -> None:
    """加载项目根目录的 .env；未安装 python-dotenv 时使用轻量解析器。"""
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env", override=False)
    except ImportError:
        env_file = PROJECT_ROOT / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def llm_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    merged = dict(DEFAULT_LLM_CONFIG)
    merged.update((config or {}).get("llm", {}))
    return merged


def get_api_key(config: dict[str, Any] | None = None) -> str | None:
    load_env()
    cfg = llm_config(config)
    value = os.environ.get(cfg["api_key_env"], "").strip()
    return value or None


def masked_api_key(config: dict[str, Any] | None = None) -> str | None:
    key = get_api_key(config)
    if not key:
        return None
    return f"{key[:6]}***{key[-4:]}" if len(key) > 10 else "***"


def is_available(config: dict[str, Any] | None = None) -> bool:
    return get_api_key(config) is not None


def create_client(config: dict[str, Any] | None = None):
    """创建 OpenAI 兼容客户端，密钥只从环境变量或 .env 读取。"""
    key = get_api_key(config)
    if not key:
        raise RuntimeError(
            f"未配置混元 API Key，请设置环境变量 {llm_config(config)['api_key_env']} "
            "或在项目根目录 .env 中写入。"
        )
    from openai import OpenAI

    cfg = llm_config(config)
    return OpenAI(api_key=key, base_url=cfg["base_url"], timeout=cfg.get("timeout", 30))


def llm_invoke(
    prompt: str,
    config: dict[str, Any] | None = None,
    system: str | None = None,
    temperature: float | None = None,
) -> str:
    """调用腾讯混元大模型，返回首条回复文本。"""
    cfg = llm_config(config)
    client = create_client(config)
    try:
        response = client.chat.completions.create(
            model=cfg["model_name"],
            messages=[
                {
                    "role": "system",
                    "content": system or "你是一个专业的企业知识库问答助手，回答须简洁准确。",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=cfg.get("temperature", 0.1) if temperature is None else temperature,
        )
    except Exception as exc:
        raise LLMError(f"混元调用失败: {type(exc).__name__}: {exc}") from exc
    return response.choices[0].message.content or ""


def llm_judge(
    query: str,
    answer: str,
    sources: list[dict[str, Any]],
    expected: str | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """LLM-as-Judge：按相关度、忠实度、引用质量输出严格 JSON 评测结果。"""
    cfg = llm_config(config)
    context = "\n".join(
        f"[{source.get('id', '?')}] {source.get('title', '')}: {source.get('abstract', '')}"
        for source in sources
    ) or "（无检索文档）"
    criteria = (
        "请从 relevance（答案与问题的相关度）、faithfulness（答案是否忠于给定文档）、"
        "citation（引用是否合理）三个维度各打 0-10 分，并给出 passed（是否通过）和 reason。"
    )
    if expected:
        criteria += f"\n参考答案要点：{expected}。请对照要点判断是否覆盖。"
    prompt = (
        f"{criteria}\n\n问题：{query}\n\n检索文档：\n{context}\n\n"
        f"待评测答案：\n{answer}\n\n"
        '只输出 JSON，格式：{"relevance": 0, "faithfulness": 0, "citation": 0, '
        '"passed": true, "reason": "..."}'
    )
    raw = llm_invoke(
        prompt,
        config=config,
        system=cfg["system_prompt"],
        temperature=cfg.get("temperature", 0.1),
    )
    return _parse_judge_output(raw)


def _parse_judge_output(raw: str) -> dict[str, Any]:
    """兼容 ```json 代码块与纯 JSON 输出。"""
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        result = json.loads(text)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            result = json.loads(text[start:end + 1])
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass
    return {"passed": False, "reason": "裁判输出无法解析为 JSON", "raw": raw}


parse_judge_output = _parse_judge_output
