"""
DeepAgents 复杂学习任务测试（P5 离线验收）

全部离线：
- deepagents 未安装，因此用假 create_deep_agent 记录组装参数并返回脚本化 Agent；
- 工具是真实的 build_course_tools + FakeService，不访问 Milvus / MySQL / 模型；
- 覆盖：正常任务、主/子智能体证据共享、参数绑定、来源选择、
  证据与引用可追踪、无证据、工具失败、预算耗尽、执行异常、依赖缺失。
"""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from langchain_core.messages import AIMessage

from studylens.agent.deep_agent import (
    DEEP_MAIN_TOOL_BUDGET,
    DEEP_MAX_MODEL_CALLS,
    DEEP_MAX_TASK_CALLS,
    DEEP_SUBAGENT_MAX_MODEL_CALLS,
    DEEP_SUBAGENT_TOOL_BUDGET,
    EVIDENCE_READ_MAX_CALLS,
    EXECUTION_FAILED_ANSWER,
    RESEARCH_SUBAGENT_NAME,
    BudgetGroup,
    DeepAgentsUnavailable,
    EvidenceCollector,
    ToolBudget,
    audit_citations,
    build_deep_agent,
    build_deep_tools,
    build_evidence_reader_tool,
    run_deep_task,
)
from studylens.evidence import Evidence
from studylens.rag.retrieval_service import RetrievalResult

COURSE_ID = "jsonloader_real_001"
TASK = "整理这节课的核心知识点、代码示例、面试题和视频时间戳"


def make_record(chunk_id=1, text="JSONLoader 用 jq_schema 指定要提取的 JSON 路径。"):
    return {
        "id": chunk_id,
        "course_id": COURSE_ID,
        "text": text,
        "score": 0.9,
        "score_type": "cosine",
        "source": "jsonloader_real_001.json",
        "start_time": 410.0,
        "end_time": 435.0,
        "modalities": "asr+ocr",
        "frame_ids": ["frame_0410"],
        "frame_timestamps": [410.0],
        "ocr_covered": True,
        "window_id": "w_0410_0435",
    }


def make_evidence(chunk_id=1, text="JSONLoader 用 jq_schema 指定要提取的 JSON 路径。", course_id=COURSE_ID):
    return Evidence.from_record(
        make_record(chunk_id=chunk_id, text=text),
        mode="dense",
        rank=1,
    )


class FakeService:
    """可观测检索服务替身，可模拟多模态索引不可用"""

    def __init__(self, evidence=None, status="ok", error=None):
        self.evidence = list(evidence or [])
        self.status = status
        self.error = error
        self.calls = []

    def search(self, question, course_id, **kwargs):
        self.calls.append((question, course_id, kwargs))
        if self.error:
            raise self.error
        return RetrievalResult(
            question=question,
            course_id=course_id,
            retrieval_mode=kwargs.get("mode") or "dense",
            data_source=kwargs.get("data_source") or "asr",
            status=self.status,
            evidence=tuple(self.evidence),
        )


class FakeAgent:
    """脚本化 Agent：调用真实工具后返回固定消息，替代 deepagents 的运行循环"""

    def __init__(self, tools, script, todos=None, error=None):
        self.tools = {item.name: item for item in tools}
        self.script = script
        self.todos = todos or []
        self.error = error
        self.calls = []

    def invoke(self, inputs, config=None):
        self.calls.append({"inputs": inputs, "config": config})
        if self.error:
            raise self.error
        messages = self.script(self.tools)
        return {"messages": messages, "todos": self.todos}

    def stream(self, inputs, config=None, stream_mode=None):
        # run_deep_task 用 stream 保留每一步状态快照，测试替身保持同样接口
        yield self.invoke(inputs, config=config)


def record_assembly():
    """假 create_deep_agent：记录组装参数并返回脚本化 Agent"""

    captured = {}

    def factory(**kwargs):
        captured.update(kwargs)
        return FakeAgent(
            kwargs["tools"],
            script=lambda tools: [AIMessage(content="占位报告")],
        )

    return factory, captured


def patch_factory(factory):
    """替换延迟导入，避免真实 deepagents 依赖"""

    return patch(
        "studylens.agent.deep_agent._import_create_deep_agent",
        return_value=factory,
    )


class TestAssembly(unittest.TestCase):
    """主 Agent 组装：只读工具 + 规划 + 预算 + 唯一 SubAgent"""

    def setUp(self):
        self.factory, self.captured = record_assembly()

    def test_tools_and_middleware(self):
        with patch_factory(self.factory):
            build_deep_agent(
                COURSE_ID,
                mode="hybrid_rerank",
                data_source="multimodal",
                service=FakeService([make_evidence(1)]),
                model=object(),
            )

        names = [item.name for item in self.captured["tools"]]
        self.assertEqual(
            names,
            [
                "search_course_material",
                "get_course_info",
                "list_courses",
                "locate_video",
                "read_collected_evidence",
            ],
        )

        middleware = self.captured["middleware"]
        self.assertEqual(
            [type(item).__name__ for item in middleware],
            [
                "TodoListMiddleware",
                "ToolCallLimitMiddleware",
                "ToolCallLimitMiddleware",
                "ModelCallLimitMiddleware",
            ],
        )
        # 第二条 ToolCallLimit 是任务委派限制，只允许一次 task
        self.assertEqual(middleware[1].tool_name, "task")
        self.assertEqual(middleware[1].run_limit, DEEP_MAX_TASK_CALLS)
        self.assertEqual(middleware[3].run_limit, DEEP_MAX_MODEL_CALLS)

    def test_single_subagent_with_own_budget(self):
        with patch_factory(self.factory):
            build_deep_agent(COURSE_ID, service=FakeService(), model=object())

        subagents = self.captured["subagents"]
        self.assertEqual(len(subagents), 1)
        # 用官方默认名覆盖内置 SubAgent，避免框架再自动补一个不受预算约束的子智能体
        self.assertEqual(subagents[0]["name"], RESEARCH_SUBAGENT_NAME)
        self.assertTrue(subagents[0]["description"])

        # SubAgent 不继承主 Agent 的 Middleware，预算必须显式挂载
        sub_middleware = {type(item).__name__: item for item in subagents[0]["middleware"]}
        self.assertIn("ToolCallLimitMiddleware", sub_middleware)
        self.assertIn("ModelCallLimitMiddleware", sub_middleware)
        self.assertEqual(
            sub_middleware["ToolCallLimitMiddleware"].run_limit,
            DEEP_SUBAGENT_TOOL_BUDGET,
        )
        self.assertEqual(
            sub_middleware["ModelCallLimitMiddleware"].run_limit,
            DEEP_SUBAGENT_MAX_MODEL_CALLS,
        )

    def test_subagent_has_own_tools_and_no_evidence_reader(self):
        """检索预算按角色拆分：主/子各自持有工具实例；证据读取只给主 Agent"""

        with patch_factory(self.factory):
            build_deep_agent(COURSE_ID, service=FakeService(), model=object())

        main_names = [item.name for item in self.captured["tools"]]
        sub_names = [item.name for item in self.captured["subagents"][0]["tools"]]
        self.assertIn("read_collected_evidence", main_names)
        self.assertNotIn("read_collected_evidence", sub_names)

        main_tools = {id(item) for item in self.captured["tools"]}
        sub_tools = {id(item) for item in self.captured["subagents"][0]["tools"]}
        self.assertFalse(main_tools & sub_tools)

    def test_model_not_created_when_injected(self):
        """注入模型时不读取 DEEPSEEK_API_KEY，保证离线可测"""

        with patch_factory(self.factory):
            with patch("studylens.rag.llm.get_chat_model") as mock_model:
                build_deep_agent(COURSE_ID, service=FakeService(), model=object())

        mock_model.assert_not_called()


class TestDependency(unittest.TestCase):
    """deepagents 未安装时必须给出明确错误，而不是静默降级"""

    def test_missing_package_raises(self):
        with patch.dict(sys.modules, {"deepagents": None}):
            with self.assertRaises(DeepAgentsUnavailable) as context:
                build_deep_agent(COURSE_ID, service=FakeService(), model=object())

        self.assertIn("deepagents", str(context.exception))


class TestToolBinding(unittest.TestCase):
    """course_id / mode / data_source 由服务端绑定，模型只能给问题"""

    def test_mode_and_data_source_bound(self):
        service = FakeService([make_evidence(1)])
        tools = {
            item.name: item
            for item in build_deep_tools(
                COURSE_ID,
                service=service,
                mode="hybrid_rerank",
                data_source="multimodal",
            )
        }

        payload = json.loads(tools["search_course_material"].invoke({
            "question": "jq_schema 是什么",
        }))

        self.assertEqual(service.calls[0], (
            "jq_schema 是什么",
            COURSE_ID,
            {"top_k": 5, "mode": "hybrid_rerank", "data_source": "multimodal"},
        ))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["data_source"], "multimodal")
        self.assertEqual(payload["status"], "ok")
        # 工具参数里没有 course_id，模型无法扩大访问范围
        self.assertNotIn("course_id", tools["search_course_material"].args)

    def test_multimodal_index_unavailable_is_reported(self):
        service = FakeService(status="index_unavailable")
        tools = {
            item.name: item
            for item in build_deep_tools(
                COURSE_ID,
                service=service,
                data_source="multimodal",
            )
        }

        payload = json.loads(tools["search_course_material"].invoke({"question": "问题"}))

        self.assertFalse(payload["ok"])
        self.assertEqual(payload["status"], "index_unavailable")
        self.assertIn("多模态索引", payload["error"])
        self.assertEqual(payload["evidence"], [])


class TestEvidenceLedger(unittest.TestCase):
    """证据账本：全局编号稳定、去重、可被引用审计核验"""

    def test_global_rank_across_calls(self):
        collector = EvidenceCollector()
        first = collector.register([
            {"chunk_id": "1", "text": "A"},
            {"chunk_id": "2", "text": "B"},
        ])
        second = collector.register([
            {"chunk_id": "2", "text": "B"},
            {"chunk_id": "3", "text": "C"},
        ])

        self.assertEqual([item["rank"] for item in first], [1, 2])
        self.assertEqual([item["rank"] for item in second], [2, 3])
        self.assertEqual(len(collector), 3)

    def test_audit_keeps_only_verifiable_citations(self):
        collector = EvidenceCollector()
        collector.register([
            {
                "chunk_id": "1",
                "course_id": COURSE_ID,
                "text": "JSONLoader 用 jq_schema 指定 JSON 路径。",
                "source": "jsonloader_real_001.json",
                "start_time": 410.0,
                "end_time": 435.0,
            },
            {
                "chunk_id": "2",
                "course_id": "other_course",
                "text": "其他课程内容",
                "source": "other.json",
                "start_time": 0.0,
                "end_time": 1.0,
            },
        ])

        answer = "JSONLoader 通过 jq_schema 指定路径 [资料1]；跨课程证据 [资料2]；越界 [资料9]。"
        citations, invalid, citable = audit_citations(
            answer,
            collector.items(),
            COURSE_ID,
        )

        self.assertEqual([item.evidence_index for item in citations], [1])
        self.assertEqual(citations[0].chunk_id, "1")
        self.assertEqual(citable, [1])
        self.assertEqual(sorted(invalid), [2, 9])


class TestRunTask(unittest.TestCase):
    """端到端（模拟框架循环）：工具调用 + 证据 + 引用 + 状态"""

    def run_with_script(self, script, service=None, **kwargs):
        factory, captured = record_assembly()

        def scripted_factory(**assembly):
            captured.update(assembly)
            return FakeAgent(assembly["tools"], script=script, todos=[
                {"content": "规划学习报告结构", "status": "completed"},
                {"content": "检索课程证据", "status": "completed"},
            ])

        with patch_factory(scripted_factory):
            result = run_deep_task(
                TASK,
                COURSE_ID,
                service=service or FakeService([make_evidence(1), make_evidence(2, "第二个知识点")]),
                model=object(),
                **kwargs,
            )

        return result, captured

    def test_normal_task(self):
        def script(tools):
            tools["search_course_material"].invoke({"question": "jq_schema"})
            tools["locate_video"].invoke({"question": "Loader 讲解"})
            return [
                AIMessage(content=""),
                AIMessage(content=(
                    "## 核心知识点\n"
                    "JSONLoader 通过 jq_schema 指定路径 [资料1]。\n"
                    "视频时间戳 410-435 秒 [资料2]。\n"
                    "```python\n# （模型补充，非课程原文）\n```\n"
                )),
            ]

        result, _ = self.run_with_script(script)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["citation_status"], "cited")
        self.assertEqual(result["data_source"], "asr")
        self.assertEqual(len(result["evidence"]), 2)
        self.assertEqual([item["evidence_index"] for item in result["citations"]], [1, 2])
        self.assertEqual(result["evidence"][0]["start_time"], 410.0)
        self.assertEqual(result["budget"]["tool_executions"], 2)
        self.assertEqual(result["budget"]["tool_failures"], 0)
        self.assertEqual(len(result["todos"]), 2)
        self.assertTrue(result["finished"])

    def test_main_and_subagent_share_evidence_with_separate_budgets(self):
        """证据账本共享，检索预算按角色拆分：子智能体用额度不影响主 Agent"""

        def script(tools):
            return [AIMessage(content="")]

        factory_result = {}

        def scripted_factory(**assembly):
            factory_result["assembly"] = assembly
            sub_tools = assembly["subagents"][0]["tools"]
            main_tools = {item.name: item for item in assembly["tools"]}
            # 子智能体检索一次
            sub_tools[0].invoke({"question": "子智能体检索"})
            # 主 Agent 仍可自行检索（额度独立，不会被子上智能体挤占）
            main_tools["search_course_material"].invoke({"question": "主 Agent 检索"})
            return FakeAgent(assembly["tools"], script=script)

        with patch_factory(scripted_factory):
            result = run_deep_task(
                TASK,
                COURSE_ID,
                service=FakeService([make_evidence(1)]),
                model=object(),
            )

        # 两边的证据都进入同一个账本
        self.assertEqual(len(result["evidence"]), 1)
        self.assertEqual(result["budget"]["tool_calls"], 2)
        self.assertEqual(result["budget"]["main_tool_calls"], 1)
        self.assertEqual(result["budget"]["subagent_tool_calls"], 1)
        self.assertEqual(result["budget"]["main_tool_limit"], DEEP_MAIN_TOOL_BUDGET)
        self.assertEqual(
            result["budget"]["subagent_tool_limit"],
            DEEP_SUBAGENT_TOOL_BUDGET,
        )

        sub_spec = factory_result["assembly"]["subagents"][0]
        self.assertEqual(sub_spec["name"], RESEARCH_SUBAGENT_NAME)

    def test_subagent_query_without_citation_is_partial(self):
        def script(tools):
            tools["search_course_material"].invoke({"question": "jq_schema"})
            return [AIMessage(content="课程提到了 jq_schema，但没有标注引用。")]

        result, _ = self.run_with_script(script)

        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["citation_status"], "no_citation")
        self.assertEqual(result["citations"], [])
        self.assertTrue(any("没有引用" in item for item in result["errors"]))

    def test_no_evidence_is_insufficient(self):
        def script(tools):
            return [AIMessage(content="资料不足，课程里没有相关内容。")]

        result, _ = self.run_with_script(script, service=FakeService([]))

        self.assertEqual(result["status"], "insufficient")
        self.assertEqual(result["citation_status"], "insufficient")
        self.assertEqual(result["evidence"], [])
        self.assertTrue(any("未检索到" in item for item in result["errors"]))

    def test_tool_failure_is_recorded(self):
        def script(tools):
            tools["search_course_material"].invoke({"question": "jq_schema"})
            return [AIMessage(content="资料不足。")]

        result, _ = self.run_with_script(
            script,
            service=FakeService(error=RuntimeError("milvus down")),
        )

        self.assertEqual(result["budget"]["tool_failures"], 1)
        self.assertEqual(result["status"], "insufficient")

    def test_budget_exhausted_blocks_tools(self):
        def script(tools):
            tools["search_course_material"].invoke({"question": "jq_schema"})
            return [AIMessage(content="预算不足。")]

        result, _ = self.run_with_script(script, timeout_s=0.0)

        self.assertEqual(result["status"], "budget_exhausted")
        self.assertEqual(result["budget"]["tool_calls"], 0)
        self.assertGreaterEqual(result["budget"]["tool_blocked"], 1)
        self.assertEqual(result["evidence"], [])

    def test_execution_error_is_failed(self):
        def broken_factory(**assembly):
            return FakeAgent(assembly["tools"], script=lambda tools: [], error=RuntimeError(
                "model timeout sk-should-not-leak"
            ))

        with patch_factory(broken_factory):
            result = run_deep_task(
                TASK,
                COURSE_ID,
                service=FakeService([make_evidence(1)]),
                model=object(),
            )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["answer"], EXECUTION_FAILED_ANSWER)
        self.assertNotIn("sk-should-not-leak", result["answer"])
        self.assertTrue(any("RuntimeError" in item for item in result["errors"]))

    def test_multimodal_unavailable_skips_model(self):
        factory, captured = record_assembly()

        with patch_factory(factory):
            with patch(
                "studylens.agent.deep_agent.multimodal_status",
                return_value="index_unavailable",
            ):
                result = run_deep_task(
                    TASK,
                    COURSE_ID,
                    data_source="multimodal",
                    service=FakeService(),
                    model=object(),
                )

        self.assertEqual(result["status"], "index_unavailable")
        self.assertEqual(result["data_source"], "multimodal")
        self.assertEqual(result["evidence"], [])
        self.assertTrue(any("多模态索引" in item for item in result["errors"]))
        # 未构建 Agent，也没有调用模型
        self.assertEqual(captured, {})

    def test_invalid_data_source_rejected(self):
        with self.assertRaises(ValueError):
            run_deep_task(TASK, COURSE_ID, data_source="ocr_only", model=object())


class TestEvidenceReader(unittest.TestCase):
    """只读取已收集证据：不检索、按课程过滤、独立限额"""

    def build(self, evidence, course_id=COURSE_ID):
        service = FakeService(evidence)
        collector = EvidenceCollector()
        tools = {
            item.name: item
            for item in build_deep_tools(course_id, service=service, collector=collector)
        }
        reader = build_evidence_reader_tool(course_id, collector, {"calls": 0})
        return service, tools, reader

    def test_reads_collected_evidence_without_new_retrieval(self):
        service, tools, reader = self.build([make_evidence(1), make_evidence(2, "第二段课程原文")])
        tools["search_course_material"].invoke({"question": "jq_schema"})
        calls_after_search = len(service.calls)

        payload = json.loads(reader.invoke({"top_n": 2}))

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["count"], 2)
        self.assertEqual([item["rank"] for item in payload["evidence"]], [1, 2])
        self.assertEqual(payload["evidence"][0]["source"], "jsonloader_real_001.json")
        self.assertEqual(payload["evidence"][0]["start_time"], 410.0)
        self.assertEqual(payload["evidence"][0]["end_time"], 435.0)
        # 读取证据不会触发任何新的检索请求
        self.assertEqual(len(service.calls), calls_after_search)

    def test_excludes_other_course_evidence(self):
        collector = EvidenceCollector()
        collector.register([{
            "chunk_id": "999",
            "course_id": "other_course",
            "text": "别的课程内容",
            "source": "other.json",
            "start_time": 0.0,
            "end_time": 1.0,
        }])
        reader = build_evidence_reader_tool(COURSE_ID, collector)

        payload = json.loads(reader.invoke({}))

        self.assertEqual(payload["count"], 0)
        self.assertEqual(payload["evidence"], [])

    def test_truncates_long_text(self):
        long_text = "代码" * 500
        service, tools, reader = self.build([make_evidence(1, long_text)])
        tools["search_course_material"].invoke({"question": "jq_schema"})

        payload = json.loads(reader.invoke({}))
        item = payload["evidence"][0]

        self.assertLessEqual(len(item["text"]), 240)
        self.assertTrue(item["truncated"])

    def test_has_independent_call_limit(self):
        service, tools, reader = self.build([make_evidence(1)])
        tools["search_course_material"].invoke({"question": "jq_schema"})

        for _ in range(EVIDENCE_READ_MAX_CALLS):
            self.assertTrue(json.loads(reader.invoke({}))["ok"])

        blocked = json.loads(reader.invoke({}))
        self.assertFalse(blocked["ok"])
        self.assertEqual(blocked["status"], "evidence_read_limit")
        # 读取次数上限不影响检索预算，也不会触发新检索
        self.assertEqual(len(service.calls), 1)

    def test_keyword_filter(self):
        service, tools, reader = self.build([
            make_evidence(1, "jq_schema 是提取路径参数"),
            make_evidence(2, "metadata 用来做筛选"),
        ])
        tools["search_course_material"].invoke({"question": "x"})

        payload = json.loads(reader.invoke({"keyword": "metadata"}))
        self.assertEqual(payload["count"], 1)
        self.assertEqual(payload["evidence"][0]["chunk_id"], "2")


class TestRunTaskEvidenceHandoff(unittest.TestCase):
    """P5.2 核心场景：子智能体预算耗尽后，主 Agent 仍能读取证据并引用"""

    def test_subagent_exhausted_main_reads_and_cites(self):
        def script(tools):
            return [AIMessage(content="")]

        def scripted_factory(**assembly):
            sub_tools = assembly["subagents"][0]["tools"]
            for _ in range(DEEP_SUBAGENT_TOOL_BUDGET + 1):
                sub_tools[0].invoke({"question": "子智能体检索"})

            reader = {item.name: item for item in assembly["tools"]}["read_collected_evidence"]
            evidence_payload = json.loads(reader.invoke({"top_n": 2}))

            return FakeAgent(
                assembly["tools"],
                script=lambda _: [
                    AIMessage(content=(
                        "## 核心知识点\n"
                        f"课程原文标记为 {evidence_payload['evidence'][0]['rank']} 号证据，"
                        "对应视频 410-435 秒 [资料1]。\n"
                        "（模型补充，非课程原文）补充说明。\n"
                    )),
                ],
            )

        with patch_factory(scripted_factory):
            result = run_deep_task(
                TASK,
                COURSE_ID,
                service=FakeService([make_evidence(1), make_evidence(2, "第二段")]),
                model=object(),
            )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["citation_status"], "cited")
        self.assertEqual([item["evidence_index"] for item in result["citations"]], [1])
        self.assertEqual(result["evidence"][0]["start_time"], 410.0)
        # 子智能体 4 次执行 + 1 次被拦截，主 Agent 没有重复检索
        self.assertEqual(result["budget"]["subagent_tool_calls"], DEEP_SUBAGENT_TOOL_BUDGET)
        self.assertGreaterEqual(result["budget"]["subagent_tool_blocked"], 1)
        self.assertEqual(result["budget"]["main_tool_calls"], 0)
        self.assertEqual(result["budget"]["evidence_reads"], 1)


class TestBudgetGroup(unittest.TestCase):
    """按角色拆分的预算互不挤占，但共享墙钟起点"""

    def test_roles_do_not_steal_each_other(self):
        budgets = BudgetGroup(main_limit=1, subagent_limit=1, timeout_s=60)

        self.assertIsNone(budgets.main.acquire())
        self.assertEqual(budgets.main.acquire(), "tool_budget_exhausted")
        # 主 Agent 额度用尽不影响子智能体
        self.assertIsNone(budgets.subagent.acquire())
        self.assertEqual(budgets.totals()["tool_calls"], 2)
        self.assertEqual(budgets.totals()["tool_blocked"], 1)

    def test_shared_timeout(self):
        budgets = BudgetGroup(timeout_s=0)
        self.assertEqual(budgets.main.acquire(), "execution_timeout")
        self.assertEqual(budgets.subagent.acquire(), "execution_timeout")


class TestStatusMapping(unittest.TestCase):
    """预算耗尽但已有产出时，状态必须是 partial 而不是 failed"""

    def test_truncated_with_evidence_is_partial(self):
        from studylens.agent.deep_agent import _derive_status

        budgets = BudgetGroup()
        self.assertEqual(
            _derive_status(False, True, [{"chunk_id": "1"}], [], [], budgets),
            "partial",
        )
        self.assertEqual(
            _derive_status(False, True, [], [], [], budgets),
            "insufficient",
        )
        self.assertEqual(
            _derive_status(True, True, [], [], [], budgets),
            "failed",
        )


class TestBudgetUnit(unittest.TestCase):
    """共享预算计数与超时拦截"""

    def test_tool_calls_stop_at_limit(self):
        budget = ToolBudget(max_tool_calls=2, timeout_s=60)

        self.assertIsNone(budget.acquire())
        self.assertIsNone(budget.acquire())
        self.assertEqual(budget.acquire(), "tool_budget_exhausted")
        self.assertEqual(budget.tool_calls, 2)
        self.assertEqual(budget.tool_blocked, 1)

    def test_timeout_blocks_before_execution(self):
        budget = ToolBudget(max_tool_calls=10, timeout_s=0)

        self.assertEqual(budget.acquire(), "execution_timeout")
        self.assertEqual(budget.tool_calls, 0)


if __name__ == "__main__":
    unittest.main()
