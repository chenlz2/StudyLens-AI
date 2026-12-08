"""
QA 检索模式与分数字段测试

全部 Mock：不调用真实 Embedding / LLM，不访问 Milvus。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from studylens.settings import settings
from studylens.rag.qa import answer_question

COURSE_ID = "c1"
QUESTION = "什么是 JSONLoader？"


def make_record(**overrides):
    record = {
        "id": 100,
        "course_id": COURSE_ID,
        "text": "课程片段",
        "score": 0.8,
        "source": "a.json",
        "start_time": 0.0,
        "end_time": 1.0,
    }
    record.update(overrides)
    return record


def fake_model():
    return RunnableLambda(lambda _: AIMessage(content="回答"))


class TestQaRetrievalMode(unittest.TestCase):
    @patch("studylens.rag.qa.get_chat_model")
    @patch("studylens.rag.qa.retrieve")
    def test_default_mode_comes_from_config(self, mock_retrieve, mock_model):
        mock_retrieve.return_value = [make_record()]
        mock_model.return_value = fake_model()

        result = answer_question(QUESTION, COURSE_ID)

        self.assertEqual(
            mock_retrieve.call_args.kwargs["mode"],
            settings.rag_retrieval_mode,
        )
        self.assertEqual(result["retrieval_mode"], settings.rag_retrieval_mode)

    @patch("studylens.rag.qa.get_chat_model")
    @patch("studylens.rag.qa.retrieve")
    def test_explicit_mode_override(self, mock_retrieve, mock_model):
        mock_retrieve.return_value = [make_record()]
        mock_model.return_value = fake_model()

        result = answer_question(QUESTION, COURSE_ID, mode="hybrid")

        self.assertEqual(mock_retrieve.call_args.kwargs["mode"], "hybrid")
        self.assertEqual(result["retrieval_mode"], "hybrid")

    @patch("studylens.rag.qa.get_chat_model")
    @patch("studylens.rag.qa.retrieve")
    def test_empty_result_keeps_mode(self, mock_retrieve, mock_model):
        mock_retrieve.return_value = []

        result = answer_question(QUESTION, COURSE_ID, mode="bm25")

        self.assertEqual(result["retrieval_mode"], "bm25")
        mock_model.assert_not_called()


class TestScoreSemantics(unittest.TestCase):
    @patch("studylens.rag.qa.get_chat_model")
    @patch("studylens.rag.qa.retrieve")
    def test_rrf_score_type_preserved(self, mock_retrieve, mock_model):
        mock_retrieve.return_value = [
            make_record(score=0.032, score_type="rrf"),
        ]
        mock_model.return_value = fake_model()

        source = answer_question(QUESTION, COURSE_ID, mode="hybrid")["sources"][0]

        self.assertEqual(source["score_type"], "rrf")
        self.assertEqual(source["score"], 0.032)

    @patch("studylens.rag.qa.get_chat_model")
    @patch("studylens.rag.qa.retrieve")
    def test_bm25_score_type_preserved(self, mock_retrieve, mock_model):
        mock_retrieve.return_value = [
            make_record(score=3.2, score_type="bm25"),
        ]
        mock_model.return_value = fake_model()

        source = answer_question(QUESTION, COURSE_ID, mode="bm25")["sources"][0]

        self.assertEqual(source["score_type"], "bm25")
        self.assertEqual(source["score"], 3.2)

    @patch("studylens.rag.qa.get_chat_model")
    @patch("studylens.rag.qa.retrieve")
    def test_legacy_result_defaults_to_cosine(self, mock_retrieve, mock_model):
        # Dense 检索结果不带 score_type，默认按余弦相似度解释
        mock_retrieve.return_value = [make_record(score=0.66)]
        mock_model.return_value = fake_model()

        source = answer_question(QUESTION, COURSE_ID)["sources"][0]

        self.assertEqual(source["score_type"], "cosine")


if __name__ == "__main__":
    unittest.main()
