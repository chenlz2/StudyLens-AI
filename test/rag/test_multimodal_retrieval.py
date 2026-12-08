"""
数据来源选择与多模态检索兼容测试（P4.1）

全部 Mock：不调用 Embedding / Reranker，不连接 Milvus。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.rag.multimodal_store import (
    BASE_OUTPUT_FIELDS,
    STATUS_COURSE_NOT_INDEXED,
    STATUS_INDEX_UNAVAILABLE,
    STATUS_OK,
    MultimodalIndexUnavailable,
)
from studylens.rag.retrieval_service import RetrievalService
from studylens.rag.retriever import retrieve
from studylens.settings import settings

COURSE_ID = "jsonloader_real_001"
QUESTION = "JSONLoader 的四个参数是什么？"


def make_record(**overrides):
    record = {
        "id": "jsonloader_real_001:mm0019",
        "course_id": COURSE_ID,
        "text": "【画面内容】[画面 @445.00s] class JSoNLoader(BaseLoader)",
        "score": 0.91,
        "source": "JSONLoader.json",
        "start_time": 425.12,
        "end_time": 454.72,
        "modalities": "asr+ocr",
        "frame_ids": ["frame_0007"],
        "frame_timestamps": [445.0],
        "asr_segment_ids": ["seg_1"],
        "ocr_covered": True,
        "window_id": f"{COURSE_ID}:w0015",
    }
    record.update(overrides)
    return record


class TestAsrDefaultCompatibility(unittest.TestCase):
    """默认数据来源仍是 ASR，行为与之前一致"""

    @patch("studylens.rag.retriever.search_vectors")
    @patch("studylens.rag.retriever.embed_query")
    @patch("studylens.rag.retriever.connect_milvus")
    @patch("studylens.rag.retriever.multimodal_status")
    def test_default_uses_baseline_collection(
        self, mock_status, mock_connect, mock_embed, mock_search
    ):
        mock_embed.return_value = [0.0] * 1024
        mock_search.return_value = []

        retrieve(QUESTION, COURSE_ID, top_k=5)

        kwargs = mock_search.call_args.kwargs
        self.assertEqual(kwargs["collection_name"], settings.milvus_collection)
        self.assertEqual(tuple(kwargs["output_fields"]), BASE_OUTPUT_FIELDS)
        self.assertEqual(kwargs["limit"], 5)
        # 默认来源不需要做多模态可用性检查
        mock_status.assert_not_called()

    @patch("studylens.rag.retriever.retrieve_hybrid")
    def test_invalid_data_source_rejected_before_any_call(self, mock_hybrid):
        with self.assertRaises(ValueError):
            retrieve(QUESTION, COURSE_ID, mode="bm25", data_source="asr_ocr")

        mock_hybrid.assert_not_called()


class TestMultimodalSelection(unittest.TestCase):
    """显式选择多模态来源时的行为"""

    @patch("studylens.rag.retriever.multimodal_status", return_value=STATUS_INDEX_UNAVAILABLE)
    @patch("studylens.rag.retriever.embed_query")
    @patch("studylens.rag.retriever.connect_milvus")
    def test_missing_index_raises_before_embedding(
        self, mock_connect, mock_embed, mock_status
    ):
        with self.assertRaises(MultimodalIndexUnavailable):
            retrieve(QUESTION, COURSE_ID, data_source="multimodal")

        # 集合不可用时不做向量化，也不打开第二个连接
        mock_embed.assert_not_called()
        mock_connect.assert_not_called()

    @patch("studylens.rag.retriever.search_vectors")
    @patch("studylens.rag.retriever.embed_query")
    @patch("studylens.rag.retriever.connect_milvus")
    @patch("studylens.rag.retriever.multimodal_status", return_value=STATUS_OK)
    def test_dense_uses_multimodal_collection(
        self, mock_status, mock_connect, mock_embed, mock_search
    ):
        mock_embed.return_value = [0.0] * 1024
        mock_search.return_value = []

        retrieve(QUESTION, COURSE_ID, data_source="multimodal")

        kwargs = mock_search.call_args.kwargs
        self.assertEqual(kwargs["collection_name"], settings.milvus_multimodal_collection)
        self.assertIn("frame_ids", kwargs["output_fields"])

    @patch("studylens.rag.retriever.retrieve_hybrid_rerank")
    @patch("studylens.rag.retriever.multimodal_status", return_value=STATUS_OK)
    def test_hybrid_rerank_passes_multimodal_target(self, mock_status, mock_rerank):
        mock_rerank.return_value = []

        retrieve(
            QUESTION, COURSE_ID, mode="hybrid_rerank", data_source="multimodal"
        )

        kwargs = mock_rerank.call_args.kwargs
        self.assertEqual(kwargs["target"].data_source, "multimodal")
        self.assertEqual(
            kwargs["target"].hybrid_collection,
            settings.milvus_multimodal_collection,
        )

    @patch("studylens.rag.retriever.retrieve_hybrid")
    def test_hybrid_target_uses_asr_hybrid_collection_by_default(self, mock_hybrid):
        mock_hybrid.return_value = []

        retrieve(QUESTION, COURSE_ID, mode="hybrid")

        kwargs = mock_hybrid.call_args.kwargs
        self.assertEqual(kwargs["target"].data_source, "asr")
        self.assertEqual(
            kwargs["target"].hybrid_collection,
            settings.milvus_hybrid_collection,
        )


class TestRetrievalServiceDataSource(unittest.TestCase):
    """检索服务层：状态显式返回，不静默混用集合"""

    @patch("studylens.rag.retrieval_service.multimodal_status", return_value=STATUS_INDEX_UNAVAILABLE)
    @patch("studylens.rag.retrieval_service.retrieve")
    def test_index_unavailable_returns_status(self, mock_retrieve, mock_status):
        result = RetrievalService().search(
            QUESTION, COURSE_ID, data_source="multimodal"
        )

        self.assertEqual(result.status, STATUS_INDEX_UNAVAILABLE)
        self.assertEqual(result.data_source, "multimodal")
        self.assertEqual(result.evidence, ())
        mock_retrieve.assert_not_called()

    @patch("studylens.rag.retrieval_service.multimodal_status", return_value=STATUS_COURSE_NOT_INDEXED)
    @patch("studylens.rag.retrieval_service.retrieve")
    def test_course_not_indexed_returns_status(self, mock_retrieve, mock_status):
        result = RetrievalService().search(
            QUESTION, COURSE_ID, data_source="multimodal"
        )

        self.assertEqual(result.status, STATUS_COURSE_NOT_INDEXED)
        mock_retrieve.assert_not_called()

    @patch("studylens.rag.retrieval_service.retrieve")
    def test_default_source_is_asr(self, mock_retrieve):
        mock_retrieve.return_value = []

        result = RetrievalService().search(QUESTION, COURSE_ID)

        self.assertEqual(settings.rag_data_source, "asr")
        self.assertEqual(result.data_source, "asr")
        self.assertEqual(result.status, STATUS_OK)
        self.assertEqual(mock_retrieve.call_args.kwargs["data_source"], "asr")

    @patch("studylens.rag.retrieval_service.multimodal_status", return_value=STATUS_OK)
    @patch("studylens.rag.retrieval_service.retrieve")
    def test_query_vector_is_forwarded(self, mock_retrieve, mock_status):
        mock_retrieve.return_value = []
        vector = [0.1] * 1024

        RetrievalService().search(
            QUESTION, COURSE_ID, data_source="multimodal", query_vector=vector
        )

        self.assertEqual(mock_retrieve.call_args.kwargs["query_vector"], vector)

    @patch("studylens.rag.retrieval_service.multimodal_status", return_value=STATUS_OK)
    @patch("studylens.rag.retrieval_service.retrieve")
    def test_multimodal_evidence_keeps_source_metadata(self, mock_retrieve, mock_status):
        mock_retrieve.return_value = [make_record()]

        result = RetrievalService().search(
            QUESTION, COURSE_ID, data_source="multimodal"
        )

        evidence = result.evidence[0]
        self.assertEqual(evidence.modalities, ("asr", "ocr"))
        self.assertEqual(evidence.frame_ids, ("frame_0007",))
        self.assertEqual(evidence.frame_timestamps, (445.0,))
        self.assertTrue(evidence.ocr_covered)
        self.assertEqual(evidence.window_id, f"{COURSE_ID}:w0015")


if __name__ == "__main__":
    unittest.main()
