"""
V2 问答业务层测试：answer_with_citations

全部 Mock：
- 检索服务使用注入的假实现，不访问 Milvus / Embedding / Rerank；
- 生成模型用 RunnableLambda 模拟，不调用真实 LLM。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from studylens.evidence import Evidence
from studylens.rag import qa as qa_module
from studylens.rag.qa import (
    CITATION_STATUS_CITED,
    CITATION_STATUS_INSUFFICIENT,
    CITATION_STATUS_NO_CITATION,
    INSUFFICIENT_ANSWER,
    answer_with_citations,
)
from studylens.rag.retrieval_service import RetrievalResult

COURSE_ID = "c1"
QUESTION = "docx 和 pdf 的加载方式有什么区别？"


def make_evidence(chunk_id=1, source="a.txt", start=1.0, end=2.0, **overrides):
    record = {
        "id": chunk_id,
        "course_id": COURSE_ID,
        "text": f"片段{chunk_id}",
        "score": 0.8,
        "source": source,
        "start_time": start,
        "end_time": end,
    }
    record.update(overrides)
    return Evidence.from_record(record, mode="dense", rank=chunk_id)


class FakeService:
    """可注入的检索服务替身"""

    def __init__(self, result):
        self.result = result
        self.calls = []

    def search(self, question, course_id, **kwargs):
        self.calls.append((question, course_id, kwargs))
        return self.result


def make_result(evidence):
    return RetrievalResult(
        question=QUESTION,
        course_id=COURSE_ID,
        retrieval_mode="dense",
        evidence=tuple(evidence),
        recall_ms=10.0,
        rerank_ms=0.0,
        total_ms=10.0,
        embedding_calls=1,
        rerank_calls=0,
    )


class TestInsufficient(unittest.TestCase):
    """无候选证据"""

    @patch("studylens.rag.qa.get_chat_model")
    def test_empty_evidence_skips_model(self, mock_get_model):
        service = FakeService(make_result([]))

        result = answer_with_citations(
            QUESTION, COURSE_ID, service=service
        )

        self.assertEqual(result["answer"], INSUFFICIENT_ANSWER)
        self.assertTrue(result["insufficient"])
        self.assertEqual(result["citation_status"], CITATION_STATUS_INSUFFICIENT)
        self.assertEqual(result["evidence"], ())
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["retrieval_mode"], "dense")
        mock_get_model.assert_not_called()


class TestCitedAnswer(unittest.TestCase):
    """回答中带有有效编号"""

    @patch("studylens.rag.qa.get_chat_model")
    def test_valid_marker_becomes_citation(self, mock_get_model):
        mock_get_model.return_value = RunnableLambda(
            lambda _: AIMessage(content="区别在于 [资料2]，另外 [资料1] 也提到。")
        )
        service = FakeService(make_result([
            make_evidence(1),
            make_evidence(2, source="b.txt", start=3.0, end=4.0),
        ]))

        result = answer_with_citations(
            QUESTION, COURSE_ID, service=service, mode="dense"
        )

        self.assertEqual(result["citation_status"], CITATION_STATUS_CITED)
        self.assertFalse(result["insufficient"])
        self.assertEqual(len(result["evidence"]), 2)
        self.assertEqual([c.evidence_index for c in result["citations"]], [2, 1])
        self.assertEqual(result["citations"][0].source, "b.txt")

    @patch("studylens.rag.qa.get_chat_model")
    def test_context_contains_numbered_blocks(self, mock_get_model):
        captured = {}

        def fake_model(prompt_value):
            captured["text"] = prompt_value.to_string()
            return AIMessage(content="见 [资料1]")

        mock_get_model.return_value = RunnableLambda(fake_model)
        service = FakeService(make_result([make_evidence(1, source="a.txt")]))

        answer_with_citations(QUESTION, COURSE_ID, service=service)

        self.assertIn("[资料1]", captured["text"])
        self.assertIn("a.txt", captured["text"])
        self.assertIn(QUESTION, captured["text"])

    @patch("studylens.rag.qa.get_chat_model")
    def test_rerank_score_survives_to_evidence(self, mock_get_model):
        mock_get_model.return_value = RunnableLambda(
            lambda _: AIMessage(content="见 [资料1]")
        )
        evidence = Evidence.from_record(
            {
                "id": 1,
                "course_id": COURSE_ID,
                "text": "片段",
                "score": 0.031,
                "rerank_score": 0.88,
                "score_type": "rrf",
                "source": "a.txt",
                "start_time": 1.0,
                "end_time": 2.0,
            },
            mode="hybrid_rerank",
            rank=1,
        )
        service = FakeService(make_result([evidence]))

        result = answer_with_citations(
            QUESTION, COURSE_ID, service=service, mode="hybrid_rerank"
        )

        self.assertEqual(result["evidence"][0].recall_score, 0.031)
        self.assertEqual(result["evidence"][0].rerank_score, 0.88)
        self.assertEqual(result["evidence"][0].score_type, "rrf")


class TestNoCitation(unittest.TestCase):
    """有回答但未标注引用"""

    @patch("studylens.rag.qa.get_chat_model")
    def test_answer_without_marker(self, mock_get_model):
        mock_get_model.return_value = RunnableLambda(
            lambda _: AIMessage(content="两者都是文档加载器。")
        )
        service = FakeService(make_result([make_evidence(1)]))

        result = answer_with_citations(QUESTION, COURSE_ID, service=service)

        self.assertEqual(result["citations"], [])
        self.assertEqual(result["citation_status"], CITATION_STATUS_NO_CITATION)
        self.assertFalse(result["insufficient"])

    @patch("studylens.rag.qa.get_chat_model")
    def test_out_of_range_marker_is_not_citation(self, mock_get_model):
        mock_get_model.return_value = RunnableLambda(
            lambda _: AIMessage(content="见 [资料7]")
        )
        service = FakeService(make_result([make_evidence(1)]))

        result = answer_with_citations(QUESTION, COURSE_ID, service=service)

        self.assertEqual(result["citations"], [])
        self.assertEqual(result["citation_status"], CITATION_STATUS_NO_CITATION)


class TestDefaultService(unittest.TestCase):
    """未注入 service 时使用统一检索服务"""

    @patch("studylens.rag.qa.get_chat_model")
    def test_default_service_receives_arguments(self, mock_get_model):
        mock_get_model.return_value = RunnableLambda(
            lambda _: AIMessage(content="见 [资料1]")
        )
        fake = FakeService(make_result([make_evidence(1)]))

        with patch.object(qa_module, "RetrievalService", return_value=fake):
            answer_with_citations(
                QUESTION, COURSE_ID, top_k=4, mode="bm25"
            )

        _, _, kwargs = fake.calls[0]
        self.assertEqual(kwargs["top_k"], 4)
        self.assertEqual(kwargs["mode"], "bm25")


if __name__ == "__main__":
    unittest.main()
