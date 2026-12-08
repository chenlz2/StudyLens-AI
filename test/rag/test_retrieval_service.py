"""
统一检索服务（RetrievalService）测试

全部 Mock 掉 retriever.retrieve：
不调用真实 Embedding / Rerank / Milvus。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.settings import settings
from studylens.rag.retrieval_service import RetrievalService

COURSE_ID = "c1"
QUESTION = "什么是文档加载器？"


def make_record(chunk_id=1, score=0.9, **overrides):
    record = {
        "id": chunk_id,
        "course_id": COURSE_ID,
        "text": "文档加载器提供统一接口",
        "score": score,
        "source": "loader.txt",
        "start_time": 0.5,
        "end_time": 6.0,
    }
    record.update(overrides)
    return record


class TestSearchDefaults(unittest.TestCase):
    """默认参数与配置委派"""

    @patch("studylens.rag.retrieval_service.retrieve")
    def test_default_mode_comes_from_config(self, mock_retrieve):
        mock_retrieve.return_value = []

        result = RetrievalService().search(QUESTION, COURSE_ID)

        kwargs = mock_retrieve.call_args.kwargs
        self.assertEqual(kwargs["mode"], settings.rag_retrieval_mode)
        self.assertEqual(kwargs["top_k"], 5)
        self.assertEqual(kwargs["candidates"], 10)
        self.assertEqual(kwargs["rrf_k"], 60)
        self.assertEqual(result.retrieval_mode, settings.rag_retrieval_mode)

    @patch("studylens.rag.retrieval_service.retrieve")
    def test_explicit_mode_and_top_k_forwarded(self, mock_retrieve):
        mock_retrieve.return_value = []

        result = RetrievalService().search(
            QUESTION, COURSE_ID, top_k=3, mode="hybrid_rerank"
        )

        kwargs = mock_retrieve.call_args.kwargs
        self.assertEqual(kwargs["mode"], "hybrid_rerank")
        self.assertEqual(kwargs["top_k"], 3)
        self.assertEqual(result.retrieval_mode, "hybrid_rerank")


class TestSearchEvidence(unittest.TestCase):
    """检索结果结构化"""

    @patch("studylens.rag.retrieval_service.retrieve")
    def test_records_become_ranked_evidence(self, mock_retrieve):
        mock_retrieve.return_value = [
            make_record(chunk_id=11, score=0.9),
            make_record(chunk_id=12, score=0.8, source="b.txt"),
        ]

        result = RetrievalService().search(QUESTION, COURSE_ID, mode="dense")

        self.assertEqual(len(result.evidence), 2)
        self.assertEqual([e.rank for e in result.evidence], [1, 2])
        self.assertEqual([e.chunk_id for e in result.evidence], ["11", "12"])
        self.assertEqual(result.evidence[0].recall_score, 0.9)
        self.assertEqual(result.evidence[0].retrieval_mode, "dense")
        self.assertEqual(result.evidence[1].source, "b.txt")

    @patch("studylens.rag.retrieval_service.retrieve")
    def test_rerank_score_preserved(self, mock_retrieve):
        mock_retrieve.return_value = [
            make_record(score=0.03, rerank_score=0.91),
        ]

        evidence = RetrievalService().search(
            QUESTION, COURSE_ID, mode="hybrid_rerank"
        ).evidence[0]

        self.assertEqual(evidence.recall_score, 0.03)
        self.assertEqual(evidence.rerank_score, 0.91)

    @patch("studylens.rag.retrieval_service.retrieve")
    def test_context_records_match_build_context_contract(self, mock_retrieve):
        mock_retrieve.return_value = [make_record()]

        records = RetrievalService().search(QUESTION, COURSE_ID).to_context_records()

        self.assertEqual(records[0]["source"], "loader.txt")
        self.assertEqual(records[0]["start_time"], 0.5)
        self.assertEqual(records[0]["end_time"], 6.0)


class TestSearchStats(unittest.TestCase):
    """耗时与调用次数回填"""

    @patch("studylens.rag.retrieval_service.retrieve")
    def test_stats_forwarded_to_result(self, mock_retrieve):
        def fake_retrieve(*args, **kwargs):
            stats = kwargs["stats"]
            stats.update({
                "embedding_calls": 1,
                "rerank_calls": 1,
                "recall_ms": 12.5,
                "rerank_ms": 7.5,
            })
            return [make_record()]

        mock_retrieve.side_effect = fake_retrieve

        result = RetrievalService().search(
            QUESTION, COURSE_ID, mode="hybrid_rerank"
        )

        self.assertEqual(result.embedding_calls, 1)
        self.assertEqual(result.rerank_calls, 1)
        self.assertEqual(result.recall_ms, 12.5)
        self.assertEqual(result.rerank_ms, 7.5)
        self.assertEqual(result.total_ms, 20.0)

    @patch("studylens.rag.retrieval_service.retrieve")
    def test_empty_result_is_empty_evidence(self, mock_retrieve):
        mock_retrieve.return_value = []

        result = RetrievalService().search(QUESTION, COURSE_ID)

        self.assertEqual(result.evidence, ())
        self.assertEqual(result.to_context_records(), [])

    @patch("studylens.rag.retrieval_service.retrieve")
    def test_value_error_propagates(self, mock_retrieve):
        mock_retrieve.side_effect = ValueError("用户问题不能为空")

        with self.assertRaises(ValueError):
            RetrievalService().search("", COURSE_ID)


if __name__ == "__main__":
    unittest.main()
