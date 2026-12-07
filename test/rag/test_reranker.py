"""
Reranker 模块单元测试

全部 Mock requests.post：不调用真实付费 API，不联网。
"""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import requests

from studylens.rag import reranker

COURSE_ID = "c1"


def make_document(chunk_id=1, text="课程文本", score=0.5, course_id=COURSE_ID):
    return {
        "id": chunk_id,
        "text": text,
        "score": score,
        "score_type": "rrf",
        "course_id": course_id,
        "source": "a.json",
        "start_time": 1.0,
        "end_time": 2.0,
    }


def make_response(results, status_code=200):
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = {
        "output": {"results": results},
        "usage": {"total_tokens": 100},
    }
    return response


class TestRerankSuccess(unittest.TestCase):
    @patch.dict(os.environ, {"DASHSCOPE_API_KEY": "sk-test-key"})
    @patch("studylens.rag.reranker.requests.post")
    def test_payload_and_result_mapping(self, mock_post):
        mock_post.return_value = make_response([
            {"index": 1, "relevance_score": 0.9},
            {"index": 0, "relevance_score": 0.2},
        ])

        documents = [
            make_document(1, "第一段", score=0.7),
            make_document(2, "第二段", score=0.6),
        ]

        results = reranker.rerank_documents(
            "什么是 JSONLoader？", documents, top_n=2, course_id=COURSE_ID,
        )

        # 请求体符合 DashScope 原生格式
        kwargs = mock_post.call_args.kwargs
        payload = kwargs["json"]
        self.assertEqual(payload["model"], reranker.MODEL_NAME)
        self.assertEqual(payload["input"]["query"], "什么是 JSONLoader？")
        self.assertEqual(payload["input"]["documents"], ["第一段", "第二段"])
        self.assertEqual(payload["parameters"]["top_n"], 2)
        self.assertFalse(payload["parameters"]["return_documents"])
        self.assertEqual(payload["parameters"]["instruct"], reranker.QA_INSTRUCT)
        # API Key 只放在请求头
        self.assertTrue(
            kwargs["headers"]["Authorization"].startswith("Bearer ")
        )

        # 按 rerank_score 降序，原始召回分数不被覆盖
        self.assertEqual([r["id"] for r in results], [2, 1])
        self.assertEqual(results[0]["rerank_score"], 0.9)
        self.assertEqual(results[0]["score"], 0.6)
        self.assertEqual(results[0]["recall_score"], 0.6)
        # 原有字段完整保留
        for key in ("text", "course_id", "source", "start_time", "end_time", "score_type"):
            self.assertIn(key, results[0])

    @patch.dict(os.environ, {"DASHSCOPE_API_KEY": "sk-test-key"})
    @patch("studylens.rag.reranker.requests.post")
    def test_top_n_truncates(self, mock_post):
        mock_post.return_value = make_response([
            {"index": 0, "relevance_score": 0.9},
            {"index": 1, "relevance_score": 0.8},
            {"index": 2, "relevance_score": 0.7},
        ])

        documents = [make_document(i, f"文本{i}") for i in range(3)]
        results = reranker.rerank_documents("q", documents, top_n=2)

        self.assertEqual(len(results), 2)


class TestRerankEdgeCases(unittest.TestCase):
    def test_empty_documents_returns_empty_without_request(self):
        with patch("studylens.rag.reranker.requests.post") as mock_post:
            self.assertEqual(reranker.rerank_documents("q", []), [])
        mock_post.assert_not_called()

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            reranker.rerank_documents("", [make_document()])
        with self.assertRaises(ValueError):
            reranker.rerank_documents("q", "not-a-list")
        for value in [0, -1, "5", None, True]:
            with self.subTest(top_n=value):
                with self.assertRaises(ValueError):
                    reranker.rerank_documents("q", [make_document()], top_n=value)

    def test_empty_text_rejected(self):
        with self.assertRaises(ValueError):
            reranker.rerank_documents("q", [make_document(text="  ")])

    @patch.dict(os.environ, {"DASHSCOPE_API_KEY": "sk-test-key"})
    @patch("studylens.rag.reranker.requests.post")
    def test_cross_course_filtered_out(self, mock_post):
        mock_post.return_value = make_response([
            {"index": 0, "relevance_score": 0.9},
        ])

        documents = [
            make_document(1, "本课程", course_id="c1"),
            make_document(2, "其他课程", course_id="c2"),
        ]

        results = reranker.rerank_documents("q", documents, top_n=5, course_id="c1")

        self.assertEqual([r["id"] for r in results], [1])
        # 只提交本课程文档
        sent = mock_post.call_args.kwargs["json"]["input"]["documents"]
        self.assertEqual(sent, ["本课程"])

    @patch.dict(os.environ, {"DASHSCOPE_API_KEY": "sk-test-key"})
    @patch("studylens.rag.reranker.requests.post")
    def test_invalid_and_duplicate_index_skipped(self, mock_post):
        mock_post.return_value = make_response([
            {"index": 99, "relevance_score": 0.99},   # 越界
            {"index": -1, "relevance_score": 0.98},   # 负数
            {"index": "1", "relevance_score": 0.97},  # 非整数
            {"index": 0, "relevance_score": 0.9},
            {"index": 0, "relevance_score": 0.5},     # 重复索引
            {"index": 1, "relevance_score": 0.4},
        ])

        documents = [make_document(1, "甲"), make_document(2, "乙")]
        results = reranker.rerank_documents("q", documents, top_n=5)

        self.assertEqual([r["id"] for r in results], [1, 2])
        self.assertEqual(len(results), 2)

    @patch.dict(os.environ, {"DASHSCOPE_API_KEY": "sk-test-key"})
    @patch("studylens.rag.reranker.requests.post")
    def test_all_indexes_invalid_raises(self, mock_post):
        mock_post.return_value = make_response([
            {"index": 99, "relevance_score": 0.9},
        ])

        with self.assertRaises(reranker.RerankError):
            reranker.rerank_documents("q", [make_document()])

    @patch.dict(os.environ, {"DASHSCOPE_API_KEY": "sk-test-key"})
    @patch("studylens.rag.reranker.requests.post")
    def test_empty_results_raises(self, mock_post):
        mock_post.return_value = make_response([])

        with self.assertRaises(reranker.RerankError):
            reranker.rerank_documents("q", [make_document()])


class TestRerankFailures(unittest.TestCase):
    @patch.dict(os.environ, {"DASHSCOPE_API_KEY": "sk-test-secret-key"})
    @patch("studylens.rag.reranker.requests.post")
    def test_timeout(self, mock_post):
        mock_post.side_effect = requests.Timeout()

        with self.assertRaises(reranker.RerankError) as ctx:
            reranker.rerank_documents("q", [make_document()], timeout=3)

        self.assertIn("超时", str(ctx.exception))

    @patch.dict(os.environ, {"DASHSCOPE_API_KEY": "sk-test-secret-key"})
    @patch("studylens.rag.reranker.requests.post")
    def test_http_error_hides_api_key(self, mock_post):
        response = MagicMock()
        response.status_code = 401
        response.json.return_value = {"code": "InvalidApiKey", "message": "Invalid API-key"}
        mock_post.return_value = response

        with self.assertRaises(reranker.RerankError) as ctx:
            reranker.rerank_documents("q", [make_document()])

        # 错误信息可以包含服务端 message，但不能泄露本地 Key
        self.assertNotIn("sk-test-secret-key", str(ctx.exception))

    @patch.dict(os.environ, {}, clear=True)
    def test_missing_api_key(self):
        with self.assertRaises(reranker.RerankError):
            reranker.rerank_documents("q", [make_document()])

    @patch.dict(os.environ, {"DASHSCOPE_API_KEY": "sk-test-key"})
    @patch("studylens.rag.reranker.requests.post")
    def test_malformed_response(self, mock_post):
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = {"unexpected": True}
        mock_post.return_value = response

        with self.assertRaises(reranker.RerankError):
            reranker.rerank_documents("q", [make_document()])


if __name__ == "__main__":
    unittest.main()
