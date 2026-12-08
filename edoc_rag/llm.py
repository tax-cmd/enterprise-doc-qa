"""统一 LLM 门面：在混元（TokenHub）与千问（DashScope）之间选择调用。"""

from __future__ import annotations

from typing import Any

from . import llm_hunyuan, llm_qwen

PROVIDERS = ("hunyuan", "qwen")


class LLMError(RuntimeError):
    """任一在线模型服务调用失败。"""


def resolve_provider(config: dict[str, Any] | None = None, provider: str | None = None) -> str:
    """auto：优先混元，其次千问；也可显式指定 hunyuan / qwen。"""
    requested = provider or (config or {}).get("llm", {}).get("provider", "auto")
    if requested == "auto":
        if llm_hunyuan.is_available(config):
            return "hunyuan"
        if llm_qwen.is_available(config):
            return "qwen"
        return "hunyuan"
    if requested not in PROVIDERS:
        raise ValueError(f"未知 LLM 提供商: {requested}，可选 {PROVIDERS}")
    return requested


def is_available(config: dict[str, Any] | None = None, provider: str | None = None) -> bool:
    selected = resolve_provider(config, provider)
    if selected == "hunyuan":
        return llm_hunyuan.is_available(config)
    return llm_qwen.is_available(config)


def any_available(config: dict[str, Any] | None = None) -> bool:
    return llm_hunyuan.is_available(config) or llm_qwen.is_available(config)


def model_name(config: dict[str, Any] | None = None, provider: str | None = None) -> str:
    selected = resolve_provider(config, provider)
    if selected == "hunyuan":
        return llm_hunyuan.llm_config(config)["model_name"]
    return llm_qwen.qwen_config(config)["model_name"]


def llm_invoke(
    prompt: str,
    config: dict[str, Any] | None = None,
    provider: str | None = None,
    system: str | None = None,
    temperature: float | None = None,
) -> str:
    """按 provider 分发到混元或千问，统一异常类型。"""
    selected = resolve_provider(config, provider)
    try:
        if selected == "hunyuan":
            return llm_hunyuan.llm_invoke(
                prompt, config=config, system=system, temperature=temperature
            )
        return llm_qwen.llm_invoke(
            prompt, config=config, system=system, temperature=temperature
        )
    except (llm_hunyuan.LLMError, llm_qwen.QwenError) as exc:
        raise LLMError(str(exc)) from exc


def build_judge_prompt(
    query: str,
    answer: str,
    sources: list[dict[str, Any]],
    expected: str | None = None,
) -> str:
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
    return (
        f"{criteria}\n\n问题：{query}\n\n检索文档：\n{context}\n\n"
        f"待评测答案：\n{answer}\n\n"
        '只输出 JSON，格式：{"relevance": 0, "faithfulness": 0, "citation": 0, '
        '"passed": true, "reason": "..."}'
    )


def llm_judge(
    query: str,
    answer: str,
    sources: list[dict[str, Any]],
    expected: str | None = None,
    config: dict[str, Any] | None = None,
    provider: str | None = None,
) -> dict[str, Any]:
    """任选混元或千问作为裁判，输出严格 JSON 评测结果。"""
    raw = llm_invoke(
        build_judge_prompt(query, answer, sources, expected),
        config=config,
        provider=provider,
        system=(config or {}).get("llm", {}).get("system_prompt"),
    )
    return llm_hunyuan.parse_judge_output(raw)


def describe(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """返回当前生效的模型与各提供商状态（密钥掩码）。"""
    selected = resolve_provider(config)

    def info(provider: str) -> dict[str, Any]:
        if provider == "hunyuan":
            cfg = llm_hunyuan.llm_config(config)
            key = llm_hunyuan.masked_api_key(config)
        else:
            cfg = llm_qwen.qwen_config(config)
            key = llm_qwen.masked_api_key(config)
        return {
            "model": cfg["model_name"],
            "configured": key is not None,
            "key": key,
        }

    return {
        "provider": selected,
        "model": model_name(config, selected),
        "providers": {provider: info(provider) for provider in PROVIDERS},
    }
