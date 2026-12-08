"""
Agent API 测试（/api/v2/agent/run）

说明：
- run_agent_task 全部 Mock，不创建模型、不访问 Milvus / MySQL；
- 仅验证 HTTP 层：参数校验、响应结构、异常映射与路由注册。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fastapi.testclient import TestClient

from studylens.main import app
from studylens.rag.qa import INSUFFICIENT_ANSWER

COURSE_ID = "2_5202b3aed5"
TASK = "总结这节课里文档加载器的知识点"


def make_state():
    return {
        "task": TASK,
        "course_id": COURSE_ID,
        "mode": "dense",
        "intent": "summary",
        "plan": ["文档加载器的作用"],
        "queries": ["文档加载器的作用"],
        "evidence": [
            {
                "rank": 1,
                "chunk_id": "1",
                "course_id": COURSE_ID,
                "text": "文档加载器提供统一接口。",
                "source": "2_5202b3aed5.txt",
                "start_time": 0.46,
                "end_time": 6.0,
                "recall_score": 0.91,
                "rerank_score": None,
                "score_type": "cosine",
                "retrieval_mode": "dense",
            }
        ],
        "citations": [
            {
                "evidence_index": 1,
                "chunk_id": "1",
                "course_id": COURSE_ID,
                "source": "2_5202b3aed5.txt",
                "start_time": 0.46,
                "end_time": 6.0,
                "recall_score": 0.91,
                "rerank_score": None,
                "score_type": "cosine",
            }
        ],
        "citation_status": "cited",
        "verification": {
            "evidence_count": 1,
            "citable_indices": [1],
            "rejected": [],
            "coverage": 0.6,
            "sufficient": True,
            "reason": "evidence_ready",
            "citation_count": 1,
            "invalid_citations": [],
            "unsupported_claims": [],
        },
        "retries": 0,
        "tool_calls": 2,
        "tool_executions": 2,
        "tool_failures": 0,
        "tool_blocked": 0,
        "errors": [],
        "answer": "文档加载器提供统一接口 [资料1]。",
        "finished": True,
    }


def make_insufficient_state():
    return {
        "task": TASK,
        "course_id": COURSE_ID,
        "mode": "dense",
        "plan": [TASK],
        "queries": [TASK],
        "evidence": [],
        "citations": [],
        "citation_status": "insufficient",
        "verification": {
            "evidence_count": 0,
            "citable_indices": [],
            "coverage": 0.0,
            "sufficient": False,
            "reason": "no_citable_evidence",
        },
        "retries": 2,
        "tool_calls": 0,
        "errors": ["writer: 证据不足，明确返回资料不足"],
        "answer": INSUFFICIENT_ANSWER,
        "finished": True,
    }


class APITestBase(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)


class TestRunSuccess(APITestBase):
    """正常响应结构"""

    @patch("studylens.api.agent.run_agent_task")
    def test_success_response(self, mock_run):
        mock_run.return_value = ("thread-1", make_state())

        response = self.client.post(
            "/api/v2/agent/run",
            json={"task": TASK, "course_id": COURSE_ID},
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()

        self.assertEqual(body["thread_id"], "thread-1")
        self.assertEqual(body["retrieval_mode"], "dense")
        self.assertEqual(body["citation_status"], "cited")
        self.assertEqual(len(body["evidence"]), 1)
        self.assertEqual(body["evidence"][0]["chunk_id"], "1")
        self.assertEqual(body["citations"][0]["evidence_index"], 1)
        self.assertEqual(body["verification"]["citable_indices"], [1])
        self.assertEqual(body["tool_calls"], 2)
        self.assertEqual(body["tool_executions"], 2)
        self.assertEqual(body["tool_failures"], 0)
        self.assertEqual(body["tool_blocked"], 0)
        self.assertTrue(body["finished"])

        mock_run.assert_called_once_with(
            TASK, COURSE_ID, mode=None, thread_id=None
        )

    @patch("studylens.api.agent.run_agent_task")
    def test_insufficient_response(self, mock_run):
        mock_run.return_value = ("thread-2", make_insufficient_state())

        response = self.client.post(
            "/api/v2/agent/run",
            json={"task": TASK, "course_id": COURSE_ID},
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"], INSUFFICIENT_ANSWER)
        self.assertEqual(body["citation_status"], "insufficient")
        self.assertEqual(body["evidence"], [])
        self.assertEqual(body["citations"], [])
        self.assertEqual(body["retries"], 2)


class TestRunValidation(APITestBase):
    """请求校验失败返回 422，不进入业务函数"""

    @patch("studylens.api.agent.run_agent_task")
    def test_empty_task_rejected(self, mock_run):
        response = self.client.post(
            "/api/v2/agent/run",
            json={"task": "   ", "course_id": COURSE_ID},
        )

        self.assertEqual(response.status_code, 422)
        mock_run.assert_not_called()

    @patch("studylens.api.agent.run_agent_task")
    def test_invalid_course_id_rejected(self, mock_run):
        response = self.client.post(
            "/api/v2/agent/run",
            json={"task": TASK, "course_id": 'x" or 1 == 1'},
        )

        self.assertEqual(response.status_code, 422)
        mock_run.assert_not_called()

    @patch("studylens.api.agent.run_agent_task")
    def test_invalid_mode_rejected(self, mock_run):
        response = self.client.post(
            "/api/v2/agent/run",
            json={"task": TASK, "course_id": COURSE_ID, "mode": "unknown"},
        )

        self.assertEqual(response.status_code, 422)
        mock_run.assert_not_called()


class TestRunErrors(APITestBase):
    """异常映射"""

    @patch("studylens.api.agent.run_agent_task")
    def test_value_error_returns_400(self, mock_run):
        mock_run.side_effect = ValueError("课程 ID 非法")

        response = self.client.post(
            "/api/v2/agent/run",
            json={"task": TASK, "course_id": COURSE_ID},
        )

        self.assertEqual(response.status_code, 400)

    @patch("studylens.api.agent.run_agent_task")
    def test_unexpected_error_returns_503_without_leak(self, mock_run):
        mock_run.side_effect = RuntimeError("Incorrect API key sk-should-not-leak")

        response = self.client.post(
            "/api/v2/agent/run",
            json={"task": TASK, "course_id": COURSE_ID},
        )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json()["detail"],
            "Agent 服务暂时不可用，请稍后重试",
        )
        self.assertNotIn("sk-should-not-leak", response.text)
        self.assertNotIn("Traceback", response.text)


class TestDeepRoute(APITestBase):
    """/api/v2/agent/deep：DeepAgents 学习任务入口"""

    @staticmethod
    def make_result():
        return {
            "task": TASK,
            "course_id": COURSE_ID,
            "retrieval_mode": "hybrid_rerank",
            "data_source": "multimodal",
            "answer": "报告正文 [资料1]。",
            "status": "completed",
            "citation_status": "cited",
            "evidence": [{
                "rank": 1,
                "chunk_id": "1",
                "course_id": COURSE_ID,
                "text": "JSONLoader 用 jq_schema 指定路径。",
                "source": "jsonloader_real_001.json",
                "start_time": 410.0,
                "end_time": 435.0,
                "modalities": ["asr", "ocr"],
                "frame_ids": ["frame_0410"],
                "frame_timestamps": [410.0],
                "ocr_covered": True,
                "window_id": "w_0410_0435",
            }],
            "citations": [{
                "evidence_index": 1,
                "chunk_id": "1",
                "course_id": COURSE_ID,
                "source": "jsonloader_real_001.json",
                "start_time": 410.0,
                "end_time": 435.0,
                "modalities": ["asr", "ocr"],
                "frame_ids": ["frame_0410"],
                "frame_timestamps": [410.0],
                "ocr_covered": True,
                "window_id": "w_0410_0435",
            }],
            "invalid_citations": [],
            "todos": [{"content": "检索课程证据", "status": "completed"}],
            "budget": {
                "tool_calls": 2,
                "tool_blocked": 0,
                "main_tool_calls": 1,
                "main_tool_blocked": 0,
                "main_tool_limit": 4,
                "subagent_tool_calls": 1,
                "subagent_tool_blocked": 0,
                "subagent_tool_limit": 4,
                "evidence_reads": 1,
                "evidence_read_limit": 4,
                "task_delegation_limit": 1,
                "tool_executions": 2,
                "tool_failures": 0,
                "timeout_s": 180.0,
                "elapsed_ms": 1200.0,
                "model_call_limit_main": 6,
                "model_call_limit_subagent": 5,
            },
            "citable_indices": [1],
            "errors": [],
            "finished": True,
        }

    @patch("studylens.api.agent.run_deep_task")
    def test_success_response(self, mock_run):
        mock_run.return_value = self.make_result()

        response = self.client.post(
            "/api/v2/agent/deep",
            json={
                "task": TASK,
                "course_id": COURSE_ID,
                "mode": "hybrid_rerank",
                "data_source": "multimodal",
            },
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()

        self.assertEqual(body["data_source"], "multimodal")
        self.assertEqual(body["status"], "completed")
        self.assertEqual(body["evidence"][0]["frame_timestamps"], [410.0])
        self.assertEqual(body["evidence"][0]["modalities"], ["asr", "ocr"])
        self.assertEqual(body["citations"][0]["evidence_index"], 1)
        self.assertEqual(body["budget"]["main_tool_limit"], 4)
        self.assertEqual(body["budget"]["evidence_reads"], 1)
        self.assertEqual(body["todos"][0]["status"], "completed")

        mock_run.assert_called_once_with(
            TASK,
            COURSE_ID,
            mode="hybrid_rerank",
            data_source="multimodal",
        )

    @patch("studylens.api.agent.run_deep_task")
    def test_invalid_data_source_rejected(self, mock_run):
        response = self.client.post(
            "/api/v2/agent/deep",
            json={"task": TASK, "course_id": COURSE_ID, "data_source": "ocr_only"},
        )

        self.assertEqual(response.status_code, 422)
        mock_run.assert_not_called()

    @patch("studylens.api.agent.run_deep_task")
    def test_missing_dependency_returns_503(self, mock_run):
        from studylens.agent.deep_agent import DeepAgentsUnavailable

        mock_run.side_effect = DeepAgentsUnavailable("未安装 deepagents")

        response = self.client.post(
            "/api/v2/agent/deep",
            json={"task": TASK, "course_id": COURSE_ID},
        )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json()["detail"],
            "DeepAgents 运行环境未安装，暂不可用",
        )

    @patch("studylens.api.agent.run_deep_task")
    def test_unexpected_error_returns_503_without_leak(self, mock_run):
        mock_run.side_effect = RuntimeError("Incorrect API key sk-should-not-leak")

        response = self.client.post(
            "/api/v2/agent/deep",
            json={"task": TASK, "course_id": COURSE_ID},
        )

        self.assertEqual(response.status_code, 503)
        self.assertNotIn("sk-should-not-leak", response.text)


class TestRouteRegistration(APITestBase):
    """新旧接口并存"""

    def test_all_routes_registered(self):
        paths = set(app.openapi()["paths"])

        self.assertIn("/api/qa/ask", paths)
        self.assertIn("/api/v2/qa/answer", paths)
        self.assertIn("/api/v2/agent/run", paths)
        self.assertIn("/api/v2/agent/deep", paths)


if __name__ == "__main__":
    unittest.main()
