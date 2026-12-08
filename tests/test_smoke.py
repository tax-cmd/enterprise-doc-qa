"""冒烟测试：离线哈希嵌入，无需下载模型即可验证全链路。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edoc_rag.embedding import HashEmbedder  # noqa: E402
from edoc_rag.generation import ExtractiveGenerator  # noqa: E402
from edoc_rag.system import EnterpriseRAGSystem  # noqa: E402
from edoc_rag.data_source import load_local_documents  # noqa: E402


class SmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.system = EnterpriseRAGSystem(
            embedder=HashEmbedder(64), generator=ExtractiveGenerator()
        )
        self.system.config["storage"]["dir"] = self.temp_dir.name
        documents = load_local_documents(ROOT / "data" / "samples" / "enterprise_documents.json")
        self.system.bootstrap(raw_data=documents)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_index_and_search(self) -> None:
        self.assertEqual(self.system.index.ntotal, 16)
        results = self.system.search("差旅住宿费标准是多少？", top_k=3)
        self.assertLessEqual(len(results), 3)
        self.assertTrue(all(result.id for result in results))
        self.assertTrue(all(result.similarity_score is not None for result in results))

    def test_all_index_types(self) -> None:
        documents = load_local_documents(ROOT / "data" / "samples" / "enterprise_documents.json")
        for index_type in ["flat", "ivf", "ivfpq"]:
            with self.subTest(index_type=index_type):
                system = EnterpriseRAGSystem(embedder=HashEmbedder(64))
                system.config["index"]["type"] = index_type
                system.config["storage"]["dir"] = self.temp_dir.name
                system.bootstrap(raw_data=documents)
                results = system.search("合同审批流程", top_k=2)
                self.assertGreater(len(results), 0)

    def test_answer_has_citations(self) -> None:
        result = self.system.answer("合同金额超过多少需要总经理审批？")
        self.assertIn("合同", result["answer"])
        self.assertGreater(len(result["sources"]), 0)
        self.assertIn("embedding_dim", result["trace"])

    def test_incremental_update_and_persistence(self) -> None:
        added = self.system.refresh(raw_data=[{
            "id": "TEST-001",
            "title": "测试文档",
            "abstract": "这是一份用于验证增量更新的企业文档。",
        }])
        self.assertEqual(added, 1)
        self.assertEqual(self.system.index.ntotal, 17)
        restored = EnterpriseRAGSystem(embedder=HashEmbedder(64))
        restored.config["storage"]["dir"] = self.temp_dir.name
        restored.load()
        self.assertEqual(restored.index.ntotal, 17)


if __name__ == "__main__":
    unittest.main()
