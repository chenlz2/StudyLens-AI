"""
MCP 工具目录与参数校验离线测试（不依赖 mcp SDK）

说明：
- 本文件验证的是「业务侧」能力：白名单、参数校验、课程绑定、只读限制；
- 真实协议测试（Server 注册、Client 发现与调用）在 test_mcp_protocol.py，
  需要安装 mcp / langchain-mcp-adapters，未安装时自动跳过。
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.evidence import Evidence
from studylens.mcp.catalog import (
    COURSE_TOOL_NAMES,
    COURSE_TOOL_SPECS,
    FORBIDDEN_TOOL_NAMES,
    ToolArgumentError,
    call_course_tool,
    validate_arguments,
)
from studylens.rag.retrieval_service import RetrievalResult

COURSE_ID = "jsonloader_real_001"


class FakeService:
    """Mock RetrievalService：返回固定课程证据，不访问 Milvus"""

    def __init__(self, evidence=None):
        self.evidence = list(evidence or [])
        self.calls = []

    def search(self, question, course_id, **kwargs):
        self.calls.append({
            "question": question,
            "course_id": course_id,
            "mode": kwargs.get("mode"),
            "data_source": kwargs.get("data_source"),
            "top_k": kwargs.get("top_k"),
        })
        return RetrievalResult(
            question=question,
            course_id=course_id,
            retrieval_mode=kwargs.get("mode") or "dense",
            data_source=kwargs.get("data_source") or "asr",
            evidence=tuple(self.evidence),
        )


def make_evidence(chunk_id=1):
    return Evidence.from_record(
        {
            "id": chunk_id,
            "course_id": COURSE_ID,
            "text": "JSONLoader 通过 jq_schema 指定要提取的 JSON 路径。",
            "score": 0.9,
            "source": "jsonloader_real_001.json",
            "start_time": 410.0,
            "end_time": 435.0,
        },
        mode="dense",
        rank=1,
    )


class TestToolWhitelist(unittest.TestCase):
    def test_only_read_only_course_tools(self):
        self.assertEqual(
            set(COURSE_TOOL_NAMES),
            {
                "search_course_material",
                "get_course_info",
                "list_courses",
                "locate_video",
            },
        )

    def test_no_high_privilege_tools(self):
        names = set(COURSE_TOOL_SPECS) | set(COURSE_TOOL_NAMES)
        self.assertFalse(names & FORBIDDEN_TOOL_NAMES)
        for name in names:
            self.assertNotIn("sql", name.lower())
            self.assertNotIn("shell", name.lower())

    def test_specs_declare_no_course_id(self):
        """客户端参数里不能出现 course_id，否则课程范围可被改写"""

        for spec in COURSE_TOOL_SPECS.values():
            self.assertNotIn("course_id", spec["arguments"])


class TestArgumentValidation(unittest.TestCase):
    def test_unknown_tool_rejected(self):
        with self.assertRaises(ToolArgumentError):
            validate_arguments("execute_sql", {})

    def test_course_id_injection_rejected(self):
        with self.assertRaises(ToolArgumentError) as ctx:
            validate_arguments("search_course_material", {
                "question": "jq_schema",
                "course_id": "other_course",
            })
        self.assertIn("课程范围由服务端固定", str(ctx.exception))

    def test_top_k_out_of_range_rejected(self):
        for value in (0, 99, "abc", True):
            with self.assertRaises(ToolArgumentError):
                validate_arguments("search_course_material", {
                    "question": "jq_schema",
                    "top_k": value,
                })

    def test_empty_question_rejected(self):
        with self.assertRaises(ToolArgumentError):
            validate_arguments("search_course_material", {"question": "   "})
        with self.assertRaises(ToolArgumentError):
            validate_arguments("search_course_material", {})

    def test_too_long_question_rejected(self):
        with self.assertRaises(ToolArgumentError):
            validate_arguments("search_course_material", {"question": "问" * 501})

    def test_top_k_cleaned_to_int(self):
        cleaned = validate_arguments("search_course_material", {
            "question": "jq_schema",
            "top_k": "3",
        })
        self.assertEqual(cleaned["top_k"], 3)


class TestToolCall(unittest.TestCase):
    def test_search_returns_course_evidence(self):
        service = FakeService([make_evidence(1)])

        payload = call_course_tool(
            "search_course_material",
            {"question": "jq_schema 是什么", "top_k": 3},
            course_id=COURSE_ID,
            service=service,
        )

        self.assertEqual(payload["tool"], "search_course_material")
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["course_id"], COURSE_ID)
        self.assertEqual(payload["evidence"][0]["start_time"], 410.0)
        # 课程 ID 由服务端绑定，客户端无法改写
        self.assertEqual(service.calls[0]["course_id"], COURSE_ID)
        self.assertEqual(service.calls[0]["top_k"], 3)

    def test_locate_video_returns_timestamps(self):
        service = FakeService([make_evidence(2)])

        payload = call_course_tool(
            "locate_video",
            {"question": "Loader 讲解"},
            course_id=COURSE_ID,
            service=service,
        )

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["locations"][0]["start_time"], 410.0)
        self.assertEqual(payload["locations"][0]["end_time"], 435.0)

    def test_tool_error_does_not_leak_traceback(self):
        class BrokenService:
            def search(self, *args, **kwargs):
                raise RuntimeError("milvus down")

        payload = call_course_tool(
            "search_course_material",
            {"question": "问题"},
            course_id=COURSE_ID,
            service=BrokenService(),
        )

        self.assertFalse(payload["ok"])
        self.assertIn("RuntimeError", payload["error"])
        self.assertNotIn("Traceback", payload["error"])

    def test_missing_course_binding_rejected(self):
        with self.assertRaises(ToolArgumentError):
            call_course_tool("search_course_material", {"question": "x"}, course_id=None)

    def test_invalid_argument_surfaces_as_error(self):
        with self.assertRaises(ToolArgumentError):
            call_course_tool(
                "search_course_material",
                {"question": "x", "course_id": "other"},
                course_id=COURSE_ID,
                service=FakeService(),
            )


if __name__ == "__main__":
    unittest.main()
