"""阿里云百炼 DashScope 通义千问（Qwen）接入。"""

from __future__ import annotations

import os
from typing import Any

from .llm_hunyuan import load_env

DEFAULT_QWEN_CONFIG: dict[str, Any] = {
    "model_name": "qwen-max",
    "api_key_env": "DASHSCOPE_API_KEY",
    "result_format": "message",
    "temperature": 0.1,
}


class QwenError(RuntimeError):
    """千问服务不可用（未配置密钥、依赖缺失、调用失败等）。"""


def qwen_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    merged = dict(DEFAULT_QWEN_CONFIG)
    merged.update((config or {}).get("llm", {}).get("qwen", {}) or {})
    return merged


def get_api_key(config: dict[str, Any] | None = None) -> str | None:
    load_env()
    value = os.environ.get(qwen_config(config)["api_key_env"], "").strip()
    return value or None


def masked_api_key(config: dict[str, Any] | None = None) -> str | None:
    key = get_api_key(config)
    if not key:
        return None
    return f"{key[:6]}***{key[-4:]}" if len(key) > 10 else "***"


def is_available(config: dict[str, Any] | None = None) -> bool:
    return get_api_key(config) is not None


def llm_invoke(
    prompt: str,
    config: dict[str, Any] | None = None,
    system: str | None = None,
    temperature: float | None = None,
) -> str:
    """调用 dashscope.Generation.call，返回回复文本。"""
    cfg = qwen_config(config)
    key = get_api_key(config)
    if not key:
        raise QwenError(
            f"未配置千问 API Key，请设置环境变量 {cfg['api_key_env']} "
            "或在项目根目录 .env 中写入。"
        )
    try:
        import dashscope
    except ImportError as exc:
        raise QwenError("未安装 dashscope，请执行 pip install dashscope") from exc

    dashscope.api_key = key
    messages = [
        {"role": "system", "content": system or "你是一个专业的企业知识库问答助手，回答须简洁准确。"},
        {"role": "user", "content": prompt},
    ]
    try:
        response = dashscope.Generation.call(
            model=cfg["model_name"],
            messages=messages,
            result_format=cfg.get("result_format", "message"),
            temperature=cfg.get("temperature", 0.1) if temperature is None else temperature,
        )
    except Exception as exc:
        raise QwenError(f"千问调用失败: {type(exc).__name__}: {exc}") from exc

    status = getattr(response, "status_code", 200)
    if status != 200:
        raise QwenError(
            f"千问调用失败: status_code={status}, message="
            f"{getattr(response, 'message', '')}"
        )
    try:
        return response.output.choices[0].message.content or ""
    except (AttributeError, IndexError, TypeError) as exc:
        raise QwenError(f"千问返回格式无法解析: {exc}") from exc
