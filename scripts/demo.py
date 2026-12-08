"""端到端演示：构建索引 → 检索 → 重排 → 回答 → 增量更新。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from edoc_rag.data_source import load_local_documents  # noqa: E402
from edoc_rag.system import EnterpriseRAGSystem  # noqa: E402

QUERIES = [
    "差旅住宿费标准是多少？",
    "机密数据可以发到个人邮箱吗？",
    "合同金额超过多少需要总经理审批？",
    "员工旷工多久可以解除劳动合同？",
]


def run_demo(system: EnterpriseRAGSystem | None = None) -> None:
    system = system or EnterpriseRAGSystem()
    system.bootstrap()

    for query in QUERIES:
        result = system.answer(query)
        print(f"\n问题：{query}")
        print(f"回答：{result['answer']}")
        for idx, source in enumerate(result["sources"][:3], 1):
            print(f"  引用[{idx}] {source['id']} {source['title']} "
                  f"score={source.get('similarity_score')}")

    new_doc = {
        "id": "FIN-003",
        "title": "报销单据电子化归档规定",
        "abstract": "自本年度起所有报销单据须通过电子档案系统归档，纸质原件由部门留存一年备查。电子档案与纸质原件具有同等效力。",
        "keywords": ["报销", "电子档案"],
    }
    system.refresh(raw_data=[new_doc])
    system.save()
    print("\n系统状态:", system.status())


if __name__ == "__main__":
    run_demo()
