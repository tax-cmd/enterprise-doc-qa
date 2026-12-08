"""Step 6-7：答案生成。默认抽取式离线生成，可切换为 GPT-2 等生成模型。"""

from __future__ import annotations

from typing import Any

from . import llm
from .retrieval import SearchResult


def build_context(retrieved_docs: list[SearchResult]) -> str:
    """把检索到的文档拼接为上下文（对应 chapter11.py 的 context 构造）。"""
    return "\n".join(
        f"[{doc.id}] Title: {doc.title}. Abstract: {doc.abstract}" for doc in retrieved_docs
    )


class ExtractiveGenerator:
    """无需外部模型的抽取式生成器，保证开箱即用。"""

    def generate_response(self, query: str, retrieved_docs: list[SearchResult],
                          **kwargs: Any) -> str:
        if not retrieved_docs:
            return "未在知识库中找到与问题相关的内容，请补充资料或转人工处理。"

        lines = [f"根据知识库检索到 {len(retrieved_docs)} 份相关文档，回答如下："]
        for doc in retrieved_docs[:3]:
            summary = doc.abstract
            if len(summary) > 180:
                summary = summary[:180].rstrip("，。；、 ") + "……"
            lines.append(f"- 《{doc.title}》（{doc.id}）：{summary}")
        lines.append("如需执行具体操作，请以制度原文和主管部门意见为准。")
        return "\n".join(lines)

    def optimized_generate_response(self, query: str, retrieved_docs: list[SearchResult],
                                    **kwargs: Any) -> str:
        return self.generate_response(query, retrieved_docs, **kwargs)

    def generate_professional_response(
        self, query: str, retrieved_docs: list[SearchResult], **kwargs: Any
    ) -> str:
        return self.generate_response(query, retrieved_docs)


class TransformerGenerator:
    """GPT-2 / 兼容因果语言模型生成（chapter11.py 的 GPT2LMHeadModel 方案）。"""

    def __init__(self, config: dict[str, Any]) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name = config.get("model_name", "Qwen1.5-1.8B-Chat")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(model_name, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(model_name)

        self.torch = torch
        self.device = config.get("device", "cpu")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.to(self.device)
        self.model.eval()
        self.config = config
        self.model_name = model_name

    def _build_prompt(self, query: str, retrieved_docs: list[SearchResult]) -> str:
        template = self.config.get(
            "prompt",
            "Question: {query}\nContext: {context}\nAnswer:",
        )
        return template.format(query=query, context=build_context(retrieved_docs))

    def _generate(self, prompt: str, **overrides: Any) -> str:
        params = {
            "max_new_tokens": self.config.get("max_new_tokens", 200),
            "num_beams": self.config.get("num_beams", 5),
            "no_repeat_ngram_size": self.config.get("no_repeat_ngram_size", 2),
            "early_stopping": True,
        }
        params.update(overrides)
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=1024,
                                truncation=True).to(self.device)
        with self.torch.no_grad():
            outputs = self.model.generate(**inputs, **params)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def generate_response(self, query: str, retrieved_docs: list[SearchResult], **kwargs: Any) -> str:
        return self._generate(self._build_prompt(query, retrieved_docs), **kwargs)

    def optimized_generate_response(
        self, query: str, retrieved_docs: list[SearchResult], **kwargs: Any
    ) -> str:
        return self.generate_response(query, retrieved_docs, **kwargs)

    def generate_professional_response(
        self, query: str, retrieved_docs: list[SearchResult], **kwargs: Any
    ) -> str:
        return self.generate_response(query, retrieved_docs, **kwargs)


class APILLMGenerator:
    """通过统一 LLM 门面调用混元或千问生成答案；单次调用可覆盖 provider。"""

    def __init__(self, config: dict[str, Any], provider: str | None = None) -> None:
        self.config = config
        self.provider = provider or llm.resolve_provider(config)
        self.model_name = llm.model_name(config, self.provider)

    def _build_prompt(self, query: str, retrieved_docs: list[SearchResult], optimized: bool) -> str:
        key = "hunyuan_optimized_prompt" if optimized else "hunyuan_prompt"
        default = "问题：{query}\n企业文档：\n{context}\n请依据文档回答并标注来源。"
        template = self.config.get("generation", {}).get(key, default)
        return template.format(query=query, context=build_context(retrieved_docs))

    def _invoke(self, prompt: str, query: str, retrieved_docs: list[SearchResult],
                provider: str | None = None, **kwargs: Any) -> str:
        selected = provider or self.provider
        try:
            return llm.llm_invoke(
                prompt,
                config=self.config,
                provider=selected,
                system=self.config.get("generation", {}).get("hunyuan_system_prompt"),
                temperature=kwargs.get("temperature", 0.1),
            )
        except llm.LLMError as exc:
            print(f"{selected} 生成失败，回退抽取式生成: {exc}")
            return ExtractiveGenerator().generate_response(query, retrieved_docs)

    def generate_response(self, query: str, retrieved_docs: list[SearchResult], **kwargs: Any) -> str:
        prompt = self._build_prompt(query, retrieved_docs, optimized=False)
        return self._invoke(prompt, query, retrieved_docs, **kwargs)

    def optimized_generate_response(
        self, query: str, retrieved_docs: list[SearchResult], **kwargs: Any
    ) -> str:
        return self.generate_professional_response(query, retrieved_docs, **kwargs)

    def generate_professional_response(
        self, query: str, retrieved_docs: list[SearchResult], **kwargs: Any
    ) -> str:
        prompt = self._build_prompt(query, retrieved_docs, optimized=True)
        return self._invoke(prompt, query, retrieved_docs, **kwargs)


HunyuanGenerator = APILLMGenerator

Generator = ExtractiveGenerator | TransformerGenerator | APILLMGenerator


def create_generator(config: dict[str, Any]) -> Generator:
    """backend: auto / hunyuan / qwen / gpt2 / extractive。

    auto：按 llm.provider 选择在线模型（混元优先，其次千问），均未配置则抽取式；
    未显式设置 backend 时保留旧配置语义（enabled=true 使用 GPT-2）。
    """
    gen_cfg = config.get("generation", {})
    backend = gen_cfg.get("backend")
    if backend is None:
        backend = "gpt2" if gen_cfg.get("enabled", False) else "extractive"
    if backend == "auto":
        backend = llm.resolve_provider(config) if llm.any_available(config) else "extractive"

    if backend == "extractive":
        return ExtractiveGenerator()
    if backend in ("hunyuan", "qwen"):
        if not llm.is_available(config, backend):
            print(f"{backend} 未配置密钥，使用抽取式生成。")
            return ExtractiveGenerator()
        try:
            generator = APILLMGenerator(config, provider=backend)
            print(f"在线生成模型就绪: {backend}/{generator.model_name}")
            return generator
        except Exception as exc:
            print(f"{backend} 初始化失败，使用抽取式生成: {type(exc).__name__}: {exc}")
            return ExtractiveGenerator()
    if backend == "gpt2":
        try:
            generator = TransformerGenerator(gen_cfg)
            print(f"生成模型加载成功: {generator.model_name}")
            return generator
        except Exception as exc:
            print(f"生成模型不可用，使用抽取式生成: {type(exc).__name__}: {exc}")
            return ExtractiveGenerator()
    raise ValueError(f"未知的生成后端: {backend}")
