"""
hybrid_rerank 流程测试

Mock Milvus 与 Rerank：不联网、不写库、不调用真实 API。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.rag import hybrid_retriever as hr

COURSE_ID = "jsonloader_real_001"
QUESTION = "JSONLoader 的四个参数是什么？"


def make_hit(chunk_id=101, distance=0.03):
    return {
        "id": chunk_id,
        "distance": distance,
        "entity": {
            "text": f"片段{chunk_id}",
            "course_id": COURSE_ID,
            "source": "a.json",
            "start_time": 1.0,
            "end_time": 2.0,
        },
    }


class TestHybridRerankFlow(unittest.TestCase):
    @patch("studylens.rag.hybrid_retriever.rerank_documents")
    @patch("studylens.rag.hybrid_retriever.connect_milvus")
    @patch("studylens.rag.hybrid_retriever.embed_query")
    def test_candidates_then_rerank(self, mock_embed, mock_connect, mock_rerank):
        mock_embed.return_value = [0.0] * 1024

        client = MagicMock()
        client.hybrid_search.return_value = [[make_hit(101), make_hit(102)]]
        mock_connect.return_value = client

        reranked = [{"id": 102, "rerank_score": 0.9}]
        mock_rerank.return_value = reranked

        stats = {}
        results = hr.retrieve_hybrid_rerank(
            QUESTION, COURSE_ID, top_k=5, candidates=10, rrf_k=60, stats=stats,
        )

        self.assertEqual(results, reranked)

        # 召回阶段取 candidates 条，而不是 top_k
        search_kwargs = client.hybrid_search.call_args.kwargs
        self.assertEqual(search_kwargs["limit"], 10)
        self.assertEqual(search_kwargs["ranker"]._k, 60)
        for req in search_kwargs["reqs"]:
            self.assertEqual(req._limit, 10)
            self.assertEqual(req._expr, f'course_id == "{COURSE_ID}"')

        # Rerank 拿到候选文档，返回 top_k，并带上课程过滤
        rerank_args = mock_rerank.call_args
        self.assertEqual(rerank_args.args[0], QUESTION)
        self.assertEqual(len(rerank_args.args[1]), 2)
        self.assertEqual(rerank_args.kwargs["top_n"], 5)
        self.assertEqual(rerank_args.kwargs["course_id"], COURSE_ID)

        # 耗时与调用次数回填
        self.assertEqual(stats["embedding_calls"], 1)
        self.assertEqual(stats["rerank_calls"], 1)
        self.assertIsInstance(stats["recall_ms"], float)
        self.assertIsInstance(stats["rerank_ms"], float)
        # RRF 候选主键用于评估候选召回率
        self.assertEqual(stats["candidate_ids"], ["101", "102"])
        client.close.assert_called_once()

    @patch("studylens.rag.hybrid_retriever.rerank_documents")
    @patch("studylens.rag.hybrid_retriever.connect_milvus")
    @patch("studylens.rag.hybrid_retriever.embed_query")
    def test_rerank_failure_propagates_and_closes(
        self, mock_embed, mock_connect, mock_rerank
    ):
        mock_embed.return_value = [0.0] * 1024

        client = MagicMock()
        client.hybrid_search.return_value = [[make_hit()]]
        mock_connect.return_value = client

        mock_rerank.side_effect = RuntimeError("rerank 失败")

        with self.assertRaises(RuntimeError):
            hr.retrieve_hybrid_rerank(QUESTION, COURSE_ID)

        client.close.assert_called_once()

    @patch("studylens.rag.hybrid_retriever.rerank_documents")
    @patch("studylens.rag.hybrid_retriever.connect_milvus")
    @patch("studylens.rag.hybrid_retriever.embed_query")
    def test_empty_candidates_still_goes_to_reranker(
        self, mock_embed, mock_connect, mock_rerank
    ):
        mock_embed.return_value = [0.0] * 1024

        client = MagicMock()
        client.hybrid_search.return_value = [[]]
        mock_connect.return_value = client
        mock_rerank.return_value = []

        results = hr.retrieve_hybrid_rerank(QUESTION, COURSE_ID)

        self.assertEqual(results, [])
        # 空候选由 Reranker 内部处理（直接返回 []，不发请求）
        self.assertEqual(mock_rerank.call_args.args[1], [])


class TestHybridRerankValidation(unittest.TestCase):
    def test_invalid_mode_not_accepted_by_retrieve_hybrid(self):
        with self.assertRaises(ValueError):
            hr.retrieve_hybrid(QUESTION, COURSE_ID, mode="hybrid_rerank")

    def test_invalid_top_k(self):
        for value in [0, -1, "5", None]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    hr.retrieve_hybrid_rerank(QUESTION, COURSE_ID, top_k=value)

    def test_invalid_candidates(self):
        with self.assertRaises(ValueError):
            hr.retrieve_hybrid_rerank(QUESTION, COURSE_ID, candidates=0)


if __name__ == "__main__":
    unittest.main()
