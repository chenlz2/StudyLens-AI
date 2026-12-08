"""
Agent 工具层测试

全部 Mock：
- 检索使用 FakeService，不访问 Milvus / Embedding；
- 课程元信息使用 SQLite 内存库，不连接真实 MySQL。
"""
import json
import sys
import unittest
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from studylens.agent.tools import (
    MAX_TOOL_TOP_K,
    build_course_tools,
    get_course_info,
    list_courses,
    locate_video,
    search_course_material,
)
from studylens.db.models import STATUS_COMPLETED, Course
from studylens.db.session import Base
from studylens.evidence import Evidence
from studylens.rag.retrieval_service import RetrievalResult

COURSE_ID = "c1"


def make_evidence(chunk_id=1, course_id=COURSE_ID):
    return Evidence.from_record(
        {
            "id": chunk_id,
            "course_id": course_id,
            "text": "JSONLoader 的用途是把 JSON 数据加载为 Document。",
            "score": 0.9,
            "source": "loader.json",
            "start_time": 1.5,
            "end_time": 6.0,
        },
        mode="dense",
        rank=chunk_id,
    )


class FakeService:
    """可观测的检索服务替身"""

    def __init__(self, evidence=None):
        self.evidence = list(evidence or [])
        self.calls = []

    def search(self, question, course_id, **kwargs):
        self.calls.append((question, course_id, kwargs))
        return RetrievalResult(
            question=question,
            course_id=course_id,
            retrieval_mode=kwargs.get("mode") or "dense",
            evidence=tuple(self.evidence),
        )


def make_session_factory():
    """SQLite 内存库，仅用于课程元信息查询"""

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)

    session = factory()
    session.add(Course(
        course_id=COURSE_ID,
        name="LangChain 入门",
        video_path="data/c1.mp4",
        video_duration=120.0,
        status=STATUS_COMPLETED,
        chunk_count=12,
    ))
    session.add(Course(
        course_id="c2",
        name="第二门课",
        video_path="data/c2.mp4",
        video_duration=60.0,
        status=STATUS_COMPLETED,
        chunk_count=4,
    ))
    session.commit()
    session.close()

    return factory


class TestToolCatalog(unittest.TestCase):
    """工具清单与参数契约"""

    def test_four_readonly_tools_registered(self):
        names = {item.name for item in build_course_tools(COURSE_ID)}

        self.assertEqual(
            names,
            {"search_course_material", "get_course_info", "list_courses", "locate_video"},
        )

    def test_tool_args_exclude_course_id(self):
        """课程范围由服务端绑定，模型无法通过参数改写"""

        tools = {item.name: item for item in build_course_tools(COURSE_ID)}

        self.assertNotIn("course_id", tools["search_course_material"].args)
        self.assertNotIn("course_id", tools["locate_video"].args)
        self.assertNotIn("course_id", tools["get_course_info"].args)

    def test_tool_descriptions_present(self):
        for item in build_course_tools(COURSE_ID):
            with self.subTest(tool=item.name):
                self.assertTrue(item.description)


class TestSearchTool(unittest.TestCase):
    """课程检索工具"""

    def test_search_returns_evidence_json(self):
        service = FakeService([make_evidence(1), make_evidence(2)])
        tools = {item.name: item for item in build_course_tools(COURSE_ID, service=service)}

        payload = json.loads(tools["search_course_material"].invoke({
            "question": "JSONLoader 是什么",
            "top_k": 2,
        }))

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["course_id"], COURSE_ID)
        self.assertEqual(len(payload["evidence"]), 2)
        self.assertEqual(payload["evidence"][0]["start_time"], 1.5)
        self.assertEqual(service.calls[0][1], COURSE_ID)

    def test_top_k_clamped_to_limit(self):
        service = FakeService()
        tools = {item.name: item for item in build_course_tools(COURSE_ID, service=service)}

        tools["search_course_material"].invoke({"question": "问题", "top_k": 50})

        self.assertEqual(service.calls[0][2]["top_k"], MAX_TOOL_TOP_K)

    def test_service_error_becomes_structured_error(self):
        class BrokenService:
            def search(self, *args, **kwargs):
                raise RuntimeError("milvus down")

        tools = {item.name: item for item in build_course_tools(COURSE_ID, service=BrokenService())}

        payload = json.loads(tools["search_course_material"].invoke({"question": "问题"}))

        self.assertFalse(payload["ok"])
        self.assertIn("milvus down", payload["error"])

    def test_plain_function_reusable_outside_langchain(self):
        """普通函数形态可被 MCP Server 直接封装"""

        payload = search_course_material(
            "JSONLoader 是什么",
            COURSE_ID,
            service=FakeService([make_evidence(1)]),
        )

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["evidence"][0]["chunk_id"], "1")


class TestLocateVideo(unittest.TestCase):
    """视频时间戳定位"""

    def test_locations_keep_timestamps(self):
        service = FakeService([make_evidence(1)])

        payload = locate_video("JSONLoader", COURSE_ID, service=service)

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["locations"][0]["source"], "loader.json")
        self.assertEqual(payload["locations"][0]["start_time"], 1.5)
        self.assertEqual(payload["locations"][0]["end_time"], 6.0)


class TestCourseMetaTools(unittest.TestCase):
    """课程元信息工具（SQLite 内存库）"""

    def setUp(self):
        self.factory = make_session_factory()

    def test_get_course_info(self):
        payload = get_course_info(COURSE_ID, session_factory=self.factory)

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["name"], "LangChain 入门")
        self.assertEqual(payload["chunk_count"], 12)
        # 不返回视频路径，避免泄露服务器目录结构
        self.assertNotIn("video_path", payload)

    def test_get_course_info_missing_course(self):
        with self.assertRaises(ValueError):
            get_course_info("missing", session_factory=self.factory)

    def test_tool_wraps_missing_course_as_error(self):
        tools = {
            item.name: item
            for item in build_course_tools("missing", session_factory=self.factory)
        }

        payload = json.loads(tools["get_course_info"].invoke({}))

        self.assertFalse(payload["ok"])
        self.assertIn("课程不存在", payload["error"])

    def test_list_courses(self):
        payload = list_courses(limit=5, session_factory=self.factory)

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["count"], 2)
        self.assertNotIn("video_path", payload["courses"][0])

    def test_list_courses_limit_clamped(self):
        payload = list_courses(limit=999, session_factory=self.factory)

        self.assertLessEqual(payload["count"], 20)


class TestEvidenceSerialization(unittest.TestCase):
    """工具输出与 Evidence 结构保持一致"""

    def test_evidence_fields_round_trip(self):
        evidence = make_evidence(1)

        payload = search_course_material(
            "问题",
            COURSE_ID,
            service=FakeService([evidence]),
        )

        self.assertEqual(payload["evidence"][0], asdict(evidence))


class TestToolModeAndEvents(unittest.TestCase):
    """工具必须绑定请求的检索模式，并在执行瞬间上报事件"""

    def test_mode_bound_into_search(self):
        service = FakeService([make_evidence(1)])
        tools = {
            item.name: item
            for item in build_course_tools(
                COURSE_ID, service=service, mode="hybrid_rerank"
            )
        }

        tools["search_course_material"].invoke({"question": "JSONLoader 是什么"})

        self.assertEqual(service.calls[0][2]["mode"], "hybrid_rerank")

    def test_start_and_success_events(self):
        events = []
        service = FakeService([make_evidence(1)])
        tools = {
            item.name: item
            for item in build_course_tools(
                COURSE_ID, service=service, on_event=events.append
            )
        }

        tools["search_course_material"].invoke({"question": "问题"})

        self.assertEqual([item["phase"] for item in events], ["start", "success"])
        self.assertEqual(events[0]["tool"], "search_course_material")

    def test_failure_event_on_exception(self):
        class BrokenService:
            def search(self, *args, **kwargs):
                raise RuntimeError("milvus down")

        events = []
        tools = {
            item.name: item
            for item in build_course_tools(
                COURSE_ID, service=BrokenService(), on_event=events.append
            )
        }

        payload = json.loads(
            tools["search_course_material"].invoke({"question": "问题"})
        )

        self.assertFalse(payload["ok"])
        self.assertEqual([item["phase"] for item in events], ["start", "failure"])


if __name__ == "__main__":
    unittest.main()
