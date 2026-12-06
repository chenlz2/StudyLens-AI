"""
混合检索（bm25 / hybrid）单元测试

全部使用 Mock，不连接 Milvus、不调用真实 Embedding API。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.rag import hybrid_retriever as hr
from studylens.rag import hybrid_store as hs

COURSE_ID = "jsonloader_real_001"
QUESTION = "jq 的点号和中括号是什么意思？"


def make_hit(chunk_id=101, distance=0.5):
    """构造一条 Milvus 原始检索结果"""
    return {
        "id": chunk_id,
        "distance": distance,
        "entity": {
            "text": "课程片段",
            "course_id": COURSE_ID,
            "source": "JSONLoader.json",
            "start_time": 1.0,
            "end_time": 2.0,
        },
    }


class TestValidation(unittest.TestCase):
    """入参校验，全部发生在连接数据库 / 调用 Embedding 之前"""

    def test_invalid_question(self):
        for value in ["", "   ", None, 123]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    hr.retrieve_hybrid(value, COURSE_ID, mode="bm25")

    def test_invalid_course_id(self):
        for value in ["", "*", 'x" or 1 == 1', None]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    hr.retrieve_hybrid(QUESTION, value, mode="bm25")

    def test_invalid_top_k(self):
        for value in [0, -1, "5", None, True]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    hr.retrieve_hybrid(QUESTION, COURSE_ID, top_k=value, mode="bm25")

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            hr.retrieve_hybrid(QUESTION, COURSE_ID, mode="unknown")

    def test_dense_mode_rejected(self):
        """dense 必须走 retriever.retrieve，避免绕开基线"""
        with self.assertRaises(ValueError):
            hr.retrieve_hybrid(QUESTION, COURSE_ID, mode="dense")

    def test_invalid_candidates_and_rrf_k(self):
        for value in [0, -1, "10", None]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    hr.retrieve_hybrid(
                        QUESTION, COURSE_ID, mode="hybrid", candidates=value
                    )
                with self.assertRaises(ValueError):
                    hr.retrieve_hybrid(
                        QUESTION, COURSE_ID, mode="hybrid", rrf_k=value
                    )

    @patch("studylens.rag.hybrid_retriever.connect_milvus")
    @patch("studylens.rag.hybrid_retriever.embed_query")
    def test_validation_before_embedding(self, mock_embed, mock_connect):
        with self.assertRaises(ValueError):
            hr.retrieve_hybrid("", COURSE_ID, mode="hybrid")

        mock_embed.assert_not_called()
        mock_connect.assert_not_called()


class TestBm25Search(unittest.TestCase):
    """BM25 模式：不调用 Embedding，直接传原始文本"""

    @patch("studylens.rag.hybrid_retriever.connect_milvus")
    @patch("studylens.rag.hybrid_retriever.embed_query")
    def test_bm25_parameters_and_result(self, mock_embed, mock_connect):
        client = MagicMock()
        client.search.return_value = [[make_hit(distance=3.25)]]
        mock_connect.return_value = client

        results = hr.retrieve_hybrid(QUESTION, COURSE_ID, top_k=5, mode="bm25")

        # BM25 不需要 Embedding
        mock_embed.assert_not_called()

        kwargs = client.search.call_args.kwargs
        self.assertEqual(kwargs["collection_name"], hs.HYBRID_COLLECTION_NAME)
        self.assertEqual(kwargs["anns_field"], hs.SPARSE_FIELD_NAME)
        self.assertEqual(kwargs["search_params"], {"metric_type": "BM25"})
        self.assertEqual(kwargs["data"], [QUESTION])
        self.assertEqual(kwargs["limit"], 5)
        # 课程过滤必须保留
        self.assertEqual(kwargs["filter"], f'course_id == "{COURSE_ID}"')

        # 分数语义清晰
        self.assertEqual(results[0]["score_type"], "bm25")
        self.assertEqual(results[0]["score"], 3.25)
        self.assertEqual(results[0]["bm25_score"], 3.25)
        self.assertIsNone(results[0]["rrf_score"])
        self.assertIsNone(results[0]["dense_score"])

        client.close.assert_called_once()

    @patch("studylens.rag.hybrid_retriever.connect_milvus")
    @patch("studylens.rag.hybrid_retriever.embed_query")
    def test_empty_results(self, mock_embed, mock_connect):
        client = MagicMock()
        client.search.return_value = []
        mock_connect.return_value = client

        self.assertEqual(hr.retrieve_hybrid(QUESTION, COURSE_ID, mode="bm25"), [])


class TestHybridSearch(unittest.TestCase):
    """Hybrid 模式：两路候选 + RRFRanker"""

    @patch("studylens.rag.hybrid_retriever.connect_milvus")
    @patch("studylens.rag.hybrid_retriever.embed_query")
    def test_hybrid_requests_and_ranker(self, mock_embed, mock_connect):
        mock_embed.return_value = [0.0] * 1024

        client = MagicMock()
        client.hybrid_search.return_value = [[make_hit(distance=0.032)]]
        mock_connect.return_value = client

        results = hr.retrieve_hybrid(
            QUESTION, COURSE_ID,
            top_k=5, mode="hybrid", candidates=10, rrf_k=60,
        )

        mock_embed.assert_called_once_with(QUESTION)

        kwargs = client.hybrid_search.call_args.kwargs
        self.assertEqual(kwargs["collection_name"], hs.HYBRID_COLLECTION_NAME)
        self.assertEqual(kwargs["limit"], 5)

        reqs = kwargs["reqs"]
        self.assertEqual(len(reqs), 2)

        # 第一路：Dense 向量 + COSINE
        self.assertEqual(reqs[0]._anns_field, "vector")
        self.assertEqual(reqs[0]._param, {"metric_type": "COSINE"})
        self.assertEqual(reqs[0]._limit, 10)

        # 第二路：BM25 稀疏向量，查询是原始文本
        self.assertEqual(reqs[1]._anns_field, hs.SPARSE_FIELD_NAME)
        self.assertEqual(reqs[1]._param, {"metric_type": "BM25"})
        self.assertEqual(reqs[1]._limit, 10)
        self.assertEqual(reqs[1]._data, [QUESTION])

        # 两路都带课程过滤
        for req in reqs:
            self.assertEqual(req._expr, f'course_id == "{COURSE_ID}"')

        # RRF 参数
        self.assertEqual(kwargs["ranker"]._k, 60)

        # 结果分数语义：只有融合分，不冒充相似度
        self.assertEqual(results[0]["score_type"], "rrf")
        self.assertEqual(results[0]["rrf_score"], 0.032)
        self.assertIsNone(results[0]["dense_score"])
        self.assertIsNone(results[0]["bm25_score"])

        client.close.assert_called_once()

    @patch("studylens.rag.hybrid_retriever.connect_milvus")
    @patch("studylens.rag.hybrid_retriever.embed_query")
    def test_search_exception_still_closes_client(self, mock_embed, mock_connect):
        mock_embed.return_value = [0.0] * 1024

        client = MagicMock()
        client.hybrid_search.side_effect = RuntimeError("检索失败")
        mock_connect.return_value = client

        with self.assertRaises(RuntimeError):
            hr.retrieve_hybrid(QUESTION, COURSE_ID, mode="hybrid")

        client.close.assert_called_once()

    @patch("studylens.rag.hybrid_retriever.connect_milvus")
    @patch("studylens.rag.hybrid_retriever.embed_query")
    def test_embedding_exception_does_not_connect(self, mock_embed, mock_connect):
        mock_embed.side_effect = RuntimeError("Embedding 不可用")

        with self.assertRaises(RuntimeError):
            hr.retrieve_hybrid(QUESTION, COURSE_ID, mode="hybrid")

        mock_connect.assert_not_called()


class TestNormalizeHits(unittest.TestCase):
    """兼容平铺结构，保持与 retriever 一致的字段"""

    def test_flat_hit_supported(self):
        flat = {
            "id": 7,
            "distance": 1.5,
            "text": "平铺结果",
            "course_id": COURSE_ID,
            "source": "a.json",
            "start_time": 0.0,
            "end_time": 1.0,
        }

        records = hr._normalize_hits([[flat]], "bm25")

        self.assertEqual(records[0]["id"], 7)
        self.assertEqual(records[0]["text"], "平铺结果")

    def test_empty_input(self):
        self.assertEqual(hr._normalize_hits([], "hybrid"), [])
        self.assertEqual(hr._normalize_hits([[]], "hybrid"), [])


if __name__ == "__main__":
    unittest.main()
