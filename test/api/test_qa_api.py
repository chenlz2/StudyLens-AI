"""
FastAPI 问答接口测试

说明：
- answer_question 全部使用 Mock，不会调用 Embedding/LLM，也不会访问 Milvus。
- 仅验证 HTTP 层：参数校验、正常返回、空结果、异常映射与 CORS。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

# 把项目 src 目录加入模块搜索路径，保证直接运行也能导入 studylens
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fastapi.testclient import TestClient

from studylens.main import app
from studylens.rag.qa import INSUFFICIENT_ANSWER

# 真实课程 ID，仅用于构造请求参数（不会真的访问数据库）
COURSE_ID = "2_5202b3aed5"
QUESTION = "什么是文档加载器？"


class APITestBase(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)


class TestHealth(APITestBase):
    """健康检查"""

    def test_health_ok(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("version", body)


class TestAskSuccess(APITestBase):
    """正常问答流程"""

    @patch("studylens.api.qa.answer_question")
    def test_ask_success(self, mock_answer):
        mock_answer.return_value = {
            "question": QUESTION,
            "answer": "根据 [资料1]，文档加载器用于把不同来源数据转为 Document。",
            "course_id": COURSE_ID,
            "retrieval_mode": "dense",
            "sources": [
                {
                    "id": 1,
                    "text": "文档加载器提供统一接口。",
                    "score": 0.91,
                    "score_type": "cosine",
                    "rerank_score": 0.87,
                    "source": "2_5202b3aed5.txt",
                    "start_time": 0.46,
                    "end_time": 6.0,
                }
            ],
        }

        response = self.client.post(
            "/api/qa/ask",
            json={
                "question": QUESTION,
                "course_id": COURSE_ID,
                "top_k": 3,
            },
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["course_id"], COURSE_ID)
        self.assertEqual(body["question"], QUESTION)
        # retrieval_mode 必须被响应模型保留，不能被 Schema 过滤
        self.assertEqual(body["retrieval_mode"], "dense")
        self.assertEqual(len(body["sources"]), 1)
        self.assertEqual(body["sources"][0]["start_time"], 0.46)
        self.assertEqual(body["sources"][0]["end_time"], 6.0)
        # 内部新增字段必须能通过响应模型，不能被过滤掉
        self.assertEqual(body["sources"][0]["score_type"], "cosine")
        self.assertEqual(body["sources"][0]["rerank_score"], 0.87)

        # 业务函数收到正确的参数，top_k 以关键字传入
        mock_answer.assert_called_once_with(QUESTION, COURSE_ID, top_k=3)


class TestAskValidation(APITestBase):
    """参数校验失败返回 422，不进入业务函数"""

    @patch("studylens.api.qa.answer_question")
    def test_empty_question(self, mock_answer):
        response = self.client.post(
            "/api/qa/ask",
            json={"question": "   ", "course_id": COURSE_ID},
        )

        self.assertEqual(response.status_code, 422)
        mock_answer.assert_not_called()

    @patch("studylens.api.qa.answer_question")
    def test_invalid_course_id(self, mock_answer):
        response = self.client.post(
            "/api/qa/ask",
            json={"question": QUESTION, "course_id": 'x" or 1 == 1'},
        )

        self.assertEqual(response.status_code, 422)
        mock_answer.assert_not_called()

    @patch("studylens.api.qa.answer_question")
    def test_top_k_out_of_range(self, mock_answer):
        for top_k in [0, 21]:
            with self.subTest(top_k=top_k):
                response = self.client.post(
                    "/api/qa/ask",
                    json={
                        "question": QUESTION,
                        "course_id": COURSE_ID,
                        "top_k": top_k,
                    },
                )
                self.assertEqual(response.status_code, 422)

        mock_answer.assert_not_called()

    @patch("studylens.api.qa.answer_question")
    def test_missing_question(self, mock_answer):
        response = self.client.post(
            "/api/qa/ask",
            json={"course_id": COURSE_ID},
        )

        self.assertEqual(response.status_code, 422)
        mock_answer.assert_not_called()


class TestAskEmptyResult(APITestBase):
    """空检索结果直接返回资料不足"""

    @patch("studylens.api.qa.answer_question")
    def test_empty_retrieval(self, mock_answer):
        mock_answer.return_value = {
            "question": QUESTION,
            "answer": INSUFFICIENT_ANSWER,
            "course_id": COURSE_ID,
            "sources": [],
        }

        response = self.client.post(
            "/api/qa/ask",
            json={"question": QUESTION, "course_id": COURSE_ID},
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"], INSUFFICIENT_ANSWER)
        self.assertEqual(body["sources"], [])


class TestAskServiceError(APITestBase):
    """服务异常不泄露内部信息"""

    @patch("studylens.api.qa.answer_question")
    def test_service_exception_returns_503(self, mock_answer):
        mock_answer.side_effect = RuntimeError(
            "Incorrect API key sk-should-not-leak"
        )

        response = self.client.post(
            "/api/qa/ask",
            json={"question": QUESTION, "course_id": COURSE_ID},
        )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json()["detail"],
            "问答服务暂时不可用，请稍后重试",
        )

        # 不向客户端暴露密钥、异常原文或堆栈
        self.assertNotIn("sk-should-not-leak", response.text)
        self.assertNotIn("Traceback", response.text)
        self.assertNotIn("RuntimeError", response.text)

    @patch("studylens.api.qa.answer_question")
    def test_business_value_error_returns_400(self, mock_answer):
        mock_answer.side_effect = ValueError("课程 ID 非法")

        response = self.client.post(
            "/api/qa/ask",
            json={"question": QUESTION, "course_id": COURSE_ID},
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "课程 ID 非法")


class TestCORS(APITestBase):
    """开发环境 CORS"""

    def test_default_frontend_origin_allowed(self):
        response = self.client.get(
            "/health",
            headers={"Origin": "http://localhost:5173"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.headers.get("access-control-allow-origin"),
            "http://localhost:5173",
        )


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
