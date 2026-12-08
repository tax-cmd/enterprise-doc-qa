"""命令行入口：python -m edoc_rag.cli <command>。"""

from __future__ import annotations

import argparse
import json

from .config import PROJECT_ROOT, resolve_path
from .data_source import load_local_documents
from .system import EnterpriseRAGSystem


def add_provider_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--provider", choices=["auto", "hunyuan", "qwen"], default=None,
        help="选择在线模型：auto 按配置，hunyuan 混元，qwen 千问",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="企业文档问答系统（RAG）")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("build", help="构建/重建知识库索引").add_argument(
        "--source", choices=["sample", "local", "api"], default=None
    )
    ask = sub.add_parser("ask", help="提问并获得带引用的回答")
    ask.add_argument("query")
    ask.add_argument("--top-k", type=int, default=None)
    ask.add_argument("--nprobe", type=int, default=None)
    ask.add_argument("--optimized", action="store_true")
    ask.add_argument("--threshold", type=float, default=None,
                     help="绝对相似度阈值，覆盖 config 中 retrieval.score_threshold")
    ask.add_argument("--relative-threshold", type=float, default=None,
                     help="相对最高分的比例阈值，覆盖 retrieval.relative_threshold")
    add_provider_arg(ask)

    search = sub.add_parser("search", help="仅检索相似文档")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=None)
    search.add_argument("--nprobe", type=int, default=None)
    search.add_argument("--threshold", type=float, default=None,
                        help="绝对相似度阈值，覆盖 config 中 retrieval.score_threshold")
    search.add_argument("--relative-threshold", type=float, default=None,
                        help="相对最高分的比例阈值，覆盖 retrieval.relative_threshold")

    refresh = sub.add_parser("refresh", help="增量更新知识库")
    refresh.add_argument("--file", help="本地 JSON 文档文件（可选）")
    refresh.add_argument("--api-url")

    sub.add_parser("status", help="查看系统状态")
    sub.add_parser("demo", help="运行端到端演示")
    ping = sub.add_parser("ping", help="测试在线模型连通性")
    add_provider_arg(ping)

    judge = sub.add_parser("judge", help="LLM-as-Judge 评测回答质量")
    judge.add_argument("query")
    judge.add_argument("--answer", help="待评测答案；不传则先自动问答再评测")
    judge.add_argument("--expected", help="参考答案要点")
    add_provider_arg(judge)

    serve = sub.add_parser("serve", help="启动 HTTP API 服务")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    system = EnterpriseRAGSystem()

    if args.command == "build":
        if args.source:
            system.config["data"]["source"] = args.source
        system.bootstrap().save()
        print(json.dumps(system.status(), ensure_ascii=False, indent=2))

    elif args.command == "ask":
        result = system.answer(args.query, top_k=args.top_k, nprobe=args.nprobe,
                               optimized=args.optimized, provider=args.provider,
                               threshold=args.threshold,
                               relative_threshold=args.relative_threshold)
        print("\n" + result["answer"] + "\n")
        print(result.get("retrieval_summary", "") + "\n")
        for idx, source in enumerate(result["sources"], 1):
            print(f"[{idx}] {source['id']} {source['title']} (score={source.get('similarity_score')})")

    elif args.command == "search":
        results = system.search(args.query, top_k=args.top_k, nprobe=args.nprobe,
                                threshold=args.threshold,
                                relative_threshold=args.relative_threshold)
        for idx, source in enumerate(results, 1):
            print(f"[{idx}] {source.id} {source.title}")
            print(f"    {source.abstract[:160]}")

    elif args.command == "refresh":
        raw = load_local_documents(resolve_path(args.file)) if args.file else None
        system.refresh(api_url=args.api_url, raw_data=raw)

    elif args.command == "status":
        print(json.dumps(system.status(), ensure_ascii=False, indent=2))

    elif args.command == "demo":
        from scripts.demo import run_demo

        run_demo(system)

    elif args.command == "ping":
        print(json.dumps(system.ping_llm(args.provider), ensure_ascii=False, indent=2))

    elif args.command == "judge":
        if args.answer:
            result = system.judge(args.query, args.answer, expected=args.expected,
                                  provider=args.provider)
        else:
            answer_result = system.answer(args.query, provider=args.provider)
            print(f"待评测回答：\n{answer_result['answer']}\n")
            result = system.judge(args.query, answer_result, expected=args.expected,
                                  provider=args.provider)
        print(json.dumps(result, ensure_ascii=False, indent=2))

    elif args.command == "serve":
        import uvicorn

        uvicorn.run("edoc_rag.api:create_app", factory=True, host=args.host, port=args.port,
                    reload=False)


if __name__ == "__main__":
    main()
