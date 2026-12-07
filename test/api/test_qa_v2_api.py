"""
V2 问答接口测试（/api/v2/qa/answer）

说明：
- answer_with_citations 全部 Mock，不调用 Embedding / LLM，不访问 Milvus；
- 仅验证 HTTP 层：默认参数、响应结构、证据与引用分离、异常映射。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fastapi.testclient import TestClient

from studylens.evidence import Citation, Evidence
from studylens.main import app
from studylens.rag.qa import INSUFFICIENT_ANSWER

COURSE_ID = "2_5202b3aed5"
QUESTION = "什么是文档加载器？"


def make_evidence(chunk_id=1, rank=1):
    return Evidence.from_record(
        {
            "id": chunk_id,
            "course_id": COURSE_ID,
            "text": "文档加载器提供统一接口。",
            "score": 0.91,
            "score_type": "cosine",
            "source": "2_5202b3aed5.txt",
            "start_time": 0.46,
            "end_time": 6.0,
        },
        mode="dense",
        rank=rank,
    )


def make_answer_payload():
    evidence = (make_evidence(1, 1), make_evidence(2, 2))
    return {
        "question": QUESTION,
        "answer": "根据 [资料1]，文档加载器用于把不同来源数据转为 Document。",
        "course_id": COURSE_ID,
        "retrieval_mode": "dense",
        "citation_status": "cited",
        "insufficient": False,
        "evidence": evidence,
        "citations": [Citation.from_evidence(evidence[0], 1)],
        "retrieval": {
            "recall_ms": 18.2,
            "rerank_ms": 0.0,
            "total_ms": 18.2,
            "embedding_calls": 1,
            "rerank_calls": 0,
        },
    }


class APITestBase(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)


class TestAnswerSuccess(APITestBase):
    """正常返回：候选证据与有效引用显式分离"""

    @patch("studylens.api.qa_v2.answer_with_citations")
    def test_evidence_and_citations_separated(self, mock_answer):
        mock_answer.return_value = make_answer_payload()

        response = self.client.post(
            "/api/v2/qa/answer",
            json={"question": QUESTION, "course_id": COURSE_ID, "top_k": 2},
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()

        self.assertEqual(body["retrieval_mode"], "dense")
        self.assertEqual(body["citation_status"], "cited")
        self.assertFalse(body["insufficient"])
        # 两条召回证据，但只有一条被引用
        self.assertEqual(len(body["evidence"]), 2)
        self.assertEqual(len(body["citations"]), 1)
        self.assertEqual(body["citations"][0]["evidence_index"], 1)
        # 证据字段完整保留
        self.assertEqual(body["evidence"][0]["chunk_id"], "1")
        self.assertEqual(body["evidence"][0]["start_time"], 0.46)
        self.assertEqual(body["evidence"][0]["recall_score"], 0.91)
        self.assertEqual(body["evidence"][0]["score_type"], "cosine")
        self.assertEqual(body["retrieval"]["embedding_calls"], 1)

        mock_answer.assert_called_once_with(
            QUESTION, COURSE_ID, top_k=2, mode=None
        )

    @patch("studylens.api.qa_v2.answer_with_citations")
    def test_mode_forwarded(self, mock_answer):
        mock_answer.return_value = make_answer_payload()

        response = self.client.post(
            "/api/v2/qa/answer",
            json={
                "question": QUESTION,
                "course_id": COURSE_ID,
                "mode": "hybrid_rerank",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(mock_answer.call_args.kwargs["mode"], "hybrid_rerank")


class TestAnswerInsufficient(APITestBase):
    """资料不足"""

    @patch("studylens.api.qa_v2.answer_with_citations")
    def test_insufficient_response(self, mock_answer):
        mock_answer.return_value = {
            "question": QUESTION,
            "answer": INSUFFICIENT_ANSWER,
            "course_id": COURSE_ID,
            "retrieval_mode": "dense",
            "citation_status": "insufficient",
            "insufficient": True,
            "evidence": (),
            "citations": [],
            "retrieval": {
                "recall_ms": 5.0,
                "rerank_ms": 0.0,
                "total_ms": 5.0,
                "embedding_calls": 1,
                "rerank_calls": 0,
            },
        }

        response = self.client.post(
            "/api/v2/qa/answer",
            json={"question": QUESTION, "course_id": COURSE_ID},
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["insufficient"])
        self.assertEqual(body["citation_status"], "insufficient")
        self.assertEqual(body["answer"], INSUFFICIENT_ANSWER)
        self.assertEqual(body["evidence"], [])
        self.assertEqual(body["citations"], [])


class TestAnswerValidation(APITestBase):
    """请求校验失败返回 422，不进入业务函数"""

    @patch("studylens.api.qa_v2.answer_with_citations")
    def test_invalid_mode_rejected(self, mock_answer):
        response = self.client.post(
            "/api/v2/qa/answer",
            json={
                "question": QUESTION,
                "course_id": COURSE_ID,
                "mode": "vector_only",
            },
        )

        self.assertEqual(response.status_code, 422)
        mock_answer.assert_not_called()

    @patch("studylens.api.qa_v2.answer_with_citations")
    def test_invalid_course_id_rejected(self, mock_answer):
        response = self.client.post(
            "/api/v2/qa/answer",
            json={"question": QUESTION, "course_id": 'x" or 1 == 1'},
        )

        self.assertEqual(response.status_code, 422)
        mock_answer.assert_not_called()

    @patch("studylens.api.qa_v2.answer_with_citations")
    def test_empty_question_rejected(self, mock_answer):
        response = self.client.post(
            "/api/v2/qa/answer",
            json={"question": "   ", "course_id": COURSE_ID},
        )

        self.assertEqual(response.status_code, 422)
        mock_answer.assert_not_called()


class TestAnswerErrors(APITestBase):
    """业务与系统异常映射"""

    @patch("studylens.api.qa_v2.answer_with_citations")
    def test_value_error_returns_400(self, mock_answer):
        mock_answer.side_effect = ValueError("课程 ID 非法")

        response = self.client.post(
            "/api/v2/qa/answer",
            json={"question": QUESTION, "course_id": COURSE_ID},
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "课程 ID 非法")

    @patch("studylens.api.qa_v2.answer_with_citations")
    def test_unexpected_error_returns_503_without_leak(self, mock_answer):
        mock_answer.side_effect = RuntimeError(
            "Incorrect API key sk-should-not-leak"
        )

        response = self.client.post(
            "/api/v2/qa/answer",
            json={"question": QUESTION, "course_id": COURSE_ID},
        )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json()["detail"],
            "问答服务暂时不可用，请稍后重试",
        )
        self.assertNotIn("sk-should-not-leak", response.text)
        self.assertNotIn("Traceback", response.text)


class TestV1Compatibility(APITestBase):
    """V1 接口与 V2 并存，默认检索模式仍为 dense"""

    def test_v1_route_still_registered(self):
        paths = set(app.openapi()["paths"])

        self.assertIn("/api/qa/ask", paths)
        self.assertIn("/api/v2/qa/answer", paths)


if __name__ == "__main__":
    unittest.main()
