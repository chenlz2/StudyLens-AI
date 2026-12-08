"""
retriever.retrieve 三种模式的分发测试

验证：
- 默认仍是 dense，行为不变；
- bm25 / hybrid 委托给混合检索模块，并把参数原样传下去；
- 非法模式在调用任何外部服务前被拒绝。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.rag.multimodal_store import resolve_data_source
from studylens.rag.retriever import retrieve

COURSE_ID = "jsonloader_real_001"
QUESTION = "JSONLoader 依赖什么？"

ASR_TARGET = resolve_data_source("asr")


class TestModeDispatch(unittest.TestCase):
    @patch("studylens.rag.retriever.retrieve_hybrid")
    def test_bm25_delegates(self, mock_hybrid):
        mock_hybrid.return_value = []

        result = retrieve(QUESTION, COURSE_ID, top_k=3, mode="bm25")

        self.assertEqual(result, [])
        mock_hybrid.assert_called_once_with(
            QUESTION,
            COURSE_ID,
            top_k=3,
            mode="bm25",
            candidates=10,
            rrf_k=60,
            stats=None,
            target=ASR_TARGET,
            query_vector=None,
        )

    @patch("studylens.rag.retriever.retrieve_hybrid")
    def test_hybrid_delegates_with_custom_params(self, mock_hybrid):
        mock_hybrid.return_value = []

        retrieve(
            QUESTION, COURSE_ID,
            top_k=5, mode="hybrid", candidates=20, rrf_k=40,
        )

        mock_hybrid.assert_called_once_with(
            QUESTION,
            COURSE_ID,
            top_k=5,
            mode="hybrid",
            candidates=20,
            rrf_k=40,
            stats=None,
            target=ASR_TARGET,
            query_vector=None,
        )

    @patch("studylens.rag.retriever.retrieve_hybrid_rerank")
    def test_hybrid_rerank_delegates(self, mock_rerank):
        mock_rerank.return_value = []

        retrieve(
            QUESTION, COURSE_ID,
            top_k=5, mode="hybrid_rerank", candidates=20, rrf_k=30,
        )

        mock_rerank.assert_called_once_with(
            QUESTION,
            COURSE_ID,
            top_k=5,
            candidates=20,
            rrf_k=30,
            stats=None,
            target=ASR_TARGET,
            query_vector=None,
        )

    @patch("studylens.rag.retriever.retrieve_hybrid")
    def test_invalid_mode_rejected_before_any_call(self, mock_hybrid):
        with self.assertRaises(ValueError):
            retrieve(QUESTION, COURSE_ID, mode="unknown")

        mock_hybrid.assert_not_called()

    @patch("studylens.rag.retriever.retrieve_hybrid")
    @patch("studylens.rag.retriever.search_vectors")
    @patch("studylens.rag.retriever.embed_query")
    @patch("studylens.rag.retriever.connect_milvus")
    def test_default_mode_is_dense(
        self, mock_connect, mock_embed, mock_search, mock_hybrid
    ):
        mock_embed.return_value = [0.0] * 1024
        mock_search.return_value = []

        result = retrieve(QUESTION, COURSE_ID, top_k=5)

        self.assertEqual(result, [])
        # 默认模式不进入混合检索
        mock_hybrid.assert_not_called()
        # 仍然走原有 Dense 检索
        mock_search.assert_called_once()
        self.assertEqual(mock_search.call_args.kwargs["course_id"], COURSE_ID)
        self.assertEqual(mock_search.call_args.kwargs["limit"], 5)


if __name__ == "__main__":
    unittest.main()
