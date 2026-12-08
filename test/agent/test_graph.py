"""
LangGraph Agent 工作流测试

全部 Mock：
- planner / writer 注入函数替身；
- agent_factory 返回假 Agent，不调用 create_agent 与真实模型；
- 补充检索使用 FakeService，不访问 Milvus。
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from studylens.agent.graph import build_agent_graph, initial_state
from studylens.agent.nodes import EXECUTION_FAILED_ANSWER, verify_node
from studylens.agent.state import (
    AGENT_RECURSION_LIMIT,
    MAX_SUPPLEMENT_ROUNDS,
    MAX_TOOL_CALLS,
    TaskPlan,
    evidence_to_dict,
)
from studylens.evidence import Evidence
from studylens.rag.qa import INSUFFICIENT_ANSWER
from studylens.rag.retrieval_service import RetrievalResult

COURSE_ID = "c1"
TASK = "解释 JSONLoader 的用途"
PLAN_QUERIES = ["JSONLoader 的用途"]

EVIDENCE_TEXT = "JSONLoader 的用途是把 JSON 数据加载为 Document。"
SUPPORTED_ANSWER = "JSONLoader 的用途是把 JSON 数据加载为 Document [资料1]。"


def make_evidence(chunk_id=1, course_id=COURSE_ID, text=EVIDENCE_TEXT):
    return evidence_to_dict(Evidence.from_record(
        {
            "id": chunk_id,
            "course_id": course_id,
            "text": text,
            "score": 0.9,
            "score_type": "cosine",
            "source": "loader.json",
            "start_time": 1.5,
            "end_time": 6.0,
        },
        mode="dense",
        rank=chunk_id,
    ))


def tool_message(payload, tool_call_id="call-1"):
    return ToolMessage(
        content=json.dumps(payload, ensure_ascii=False),
        tool_call_id=tool_call_id,
    )


def tool_payload(evidence):
    return {"ok": True, "course_id": COURSE_ID, "evidence": list(evidence)}


class FakeAgent:
    """替代 create_agent：返回预置消息，可模拟异常"""

    def __init__(self, messages=None, error=None):
        self.messages = messages or []
        self.error = error
        self.calls = []

    def invoke(self, inputs, config=None):
        self.calls.append({"inputs": inputs, "config": config})
        if self.error:
            raise self.error
        return {"messages": self.messages}


class FakeService:
    def __init__(self, evidence=None, error=None):
        self.evidence = list(evidence or [])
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
            evidence=tuple(self.evidence),
        )


def planner(query=PLAN_QUERIES[0]):
    def fake_planner(task, course_id):
        return TaskPlan(intent="explain", queries=[query])

    return fake_planner


def writer(answer=SUPPORTED_ANSWER, calls=None):
    def fake_writer(task, evidence, verification):
        if calls is not None:
            calls.append({"task": task, "evidence": evidence})
        return answer

    return fake_writer


def build_graph(agent=None, service=None, planner_fn=None, writer_fn=None, checkpointer=None):
    return build_agent_graph(
        checkpointer=checkpointer,
        planner_fn=planner_fn or planner(),
        agent_factory=lambda course_id, mode=None, on_event=None: agent or FakeAgent(),
        writer_fn=writer_fn or writer(),
        service=service or FakeService(),
    )


def run(graph, task=TASK, mode=None, thread_id=None):
    config = {
        "configurable": {"thread_id": thread_id or "t-default"},
        "recursion_limit": 30,
    }
    return graph.invoke(initial_state(task, COURSE_ID, mode), config=config)


def graph_invoke(graph, state, thread_id="t-custom"):
    """按自定义状态执行，用于构造预算边界场景"""

    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 30,
    }
    return graph.invoke(state, config=config)


class TestGraphStructure(unittest.TestCase):
    """图结构：节点与条件边"""

    def test_nodes_registered(self):
        nodes = set(build_graph().get_graph().nodes)

        self.assertTrue({
            "planner",
            "executor",
            "verifier",
            "supplement",
            "writer",
            "audit",
        }.issubset(nodes))


class TestNormalFlow(unittest.TestCase):
    """场景 1：正常工具调用与回答生成"""

    def test_agent_calls_tool_and_answer_is_cited(self):
        agent = FakeAgent([
            tool_message(tool_payload([make_evidence(1)])),
            AIMessage(content="检索完成"),
        ])

        state = run(build_graph(agent=agent))

        self.assertEqual(state["answer"], SUPPORTED_ANSWER)
        self.assertEqual(state["citation_status"], "cited")
        self.assertEqual(len(state["citations"]), 1)
        self.assertEqual(state["citations"][0]["chunk_id"], "1")
        self.assertEqual(state["evidence"][0]["source"], "loader.json")
        self.assertEqual(state["tool_calls"], 1)
        self.assertEqual(state["retries"], 0)
        self.assertTrue(state["verification"]["sufficient"])
        self.assertTrue(state["finished"])
        # 工具执行次数受 create_agent recursion_limit 兜底约束
        self.assertEqual(
            agent.calls[0]["config"]["recursion_limit"],
            AGENT_RECURSION_LIMIT,
        )

    def test_plan_and_intent_propagated(self):
        agent = FakeAgent([tool_message(tool_payload([make_evidence(1)]))])

        state = run(build_graph(agent=agent))

        self.assertEqual(state["intent"], "explain")
        self.assertEqual(state["plan"], PLAN_QUERIES)


class TestSupplement(unittest.TestCase):
    """场景 2：证据不足触发补充检索"""

    def test_empty_tool_result_triggers_supplement(self):
        agent = FakeAgent([tool_message(tool_payload([]))])
        service = FakeService([make_evidence(1)])

        state = run(build_graph(agent=agent, service=service))

        self.assertEqual(state["retries"], 1)
        self.assertEqual(len(service.calls), 1)
        self.assertEqual(service.calls[0][0], "JSONLoader 的用途")
        self.assertEqual(state["queries"], ["JSONLoader 的用途"])
        self.assertEqual(state["citation_status"], "cited")
        self.assertEqual(len(state["evidence"]), 1)

    def test_supplement_searches_planned_questions_first(self):
        agent = FakeAgent([tool_message(tool_payload([]))])
        service = FakeService([])

        state = run(
            build_graph(
                agent=agent,
                service=service,
                planner_fn=planner("JSONLoader 的用途"),
            )
        )

        # 第一轮用规划问题，第二轮计划已执行完，回退到任务原文
        self.assertEqual(
            state["queries"],
            ["JSONLoader 的用途", "解释 JSONLoader 的用途"],
        )


class TestLoopBudget(unittest.TestCase):
    """场景 3：达到最大循环次数后安全退出"""

    def test_stops_after_max_supplement_rounds(self):
        agent = FakeAgent([tool_message(tool_payload([]))])
        service = FakeService([])
        writer_calls = []

        state = run(build_graph(
            agent=agent,
            service=service,
            writer_fn=writer(calls=writer_calls),
        ))

        self.assertEqual(state["retries"], MAX_SUPPLEMENT_ROUNDS)
        self.assertEqual(len(service.calls), MAX_SUPPLEMENT_ROUNDS)
        self.assertEqual(state["answer"], INSUFFICIENT_ANSWER)
        self.assertEqual(state["citation_status"], "insufficient")
        self.assertEqual(state["citations"], [])
        # 证据不足时不调用生成模型，避免编造答案
        self.assertEqual(writer_calls, [])

    def test_tool_call_budget_caps_counter(self):
        many = [
            tool_message(tool_payload([make_evidence(index)]), f"call-{index}")
            for index in range(1, 20)
        ]
        agent = FakeAgent(many)

        state = run(build_graph(agent=agent))

        self.assertEqual(state["tool_calls"], MAX_TOOL_CALLS)


class TestToolException(unittest.TestCase):
    """场景 4：工具执行异常"""

    def test_agent_exception_recorded_and_task_fails(self):
        agent = FakeAgent(error=RuntimeError("tool backend down"))

        state = run(build_graph(agent=agent, service=FakeService([])))

        self.assertTrue(
            any("executor: RuntimeError" in item for item in state["errors"])
        )
        # 执行异常不能被解释成资料不足
        self.assertEqual(state["answer"], EXECUTION_FAILED_ANSWER)
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["citation_status"], "failed")

    def test_tool_self_reported_error_recorded(self):
        agent = FakeAgent([
            tool_message({"ok": False, "error": "ValueError: 课程不存在"}),
        ])

        state = run(build_graph(agent=agent, service=FakeService([])))

        self.assertTrue(any("tool: ValueError" in item for item in state["errors"]))


class TestModelFormatError(unittest.TestCase):
    """场景 5：模型输出格式异常"""

    def test_planner_exception_falls_back_to_task(self):
        def broken_planner(task, course_id):
            raise ValueError("structured output invalid")

        agent = FakeAgent([tool_message(tool_payload([make_evidence(1)]))])

        state = run(build_graph(
            agent=agent,
            planner_fn=broken_planner,
        ))

        self.assertEqual(state["plan"], [TASK])
        self.assertTrue(any("planner: ValueError" in item for item in state["errors"]))
        self.assertEqual(state["citation_status"], "cited")

    def test_writer_exception_is_failed_not_insufficient(self):
        def broken_writer(task, evidence, verification):
            raise ValueError("model returned malformed json")

        agent = FakeAgent([tool_message(tool_payload([make_evidence(1)]))])

        state = run(build_graph(
            agent=agent,
            writer_fn=broken_writer,
        ))

        self.assertEqual(state["answer"], EXECUTION_FAILED_ANSWER)
        self.assertEqual(state["status"], "failed")
        self.assertTrue(any("writer: ValueError" in item for item in state["errors"]))

    def test_writer_non_string_output_is_rejected(self):
        agent = FakeAgent([tool_message(tool_payload([make_evidence(1)]))])

        state = run(build_graph(agent=agent, writer_fn=writer(None)))

        self.assertEqual(state["answer"], EXECUTION_FAILED_ANSWER)
        self.assertEqual(state["status"], "failed")
        self.assertTrue(
            any("格式异常" in item for item in state["errors"])
        )


class TestCitationAudit(unittest.TestCase):
    """场景 6：引用编号越界或证据不支持回答"""

    def test_out_of_range_marker_dropped(self):
        agent = FakeAgent([tool_message(tool_payload([make_evidence(1)]))])

        state = run(build_graph(agent=agent, writer_fn=writer("见 [资料9]")))

        self.assertEqual(state["citations"], [])
        self.assertEqual(state["citation_status"], "no_citation")
        self.assertEqual(state["verification"]["invalid_citations"], [9])

    def test_unsupported_claim_flagged(self):
        agent = FakeAgent([tool_message(tool_payload([make_evidence(1)]))])

        state = run(build_graph(
            agent=agent,
            writer_fn=writer("今天天气很好，适合出门散步 [资料1]。"),
        ))

        self.assertEqual(state["citation_status"], "cited")
        self.assertTrue(state["verification"]["unsupported_claims"])
        self.assertEqual(
            state["verification"]["unsupported_claims"][0]["evidence_index"],
            1,
        )

    def test_no_marker_means_no_citation(self):
        agent = FakeAgent([tool_message(tool_payload([make_evidence(1)]))])

        state = run(build_graph(agent=agent, writer_fn=writer("JSONLoader 用于加载 JSON。")))

        self.assertEqual(state["citations"], [])
        self.assertEqual(state["citation_status"], "no_citation")


class TestCourseScope(unittest.TestCase):
    """场景 7：课程范围约束"""

    def test_cross_course_evidence_rejected(self):
        agent = FakeAgent([
            tool_message(tool_payload([
                make_evidence(1),
                make_evidence(2, course_id="c2"),
            ])),
            AIMessage(content="完成"),
        ])

        state = run(build_graph(agent=agent))

        rejected = state["verification"]["rejected"]
        self.assertEqual(rejected, [{"rank": 2, "reason": "course_mismatch"}])
        self.assertEqual(state["verification"]["citable_indices"], [1])

    def test_citation_to_rejected_evidence_dropped(self):
        agent = FakeAgent([
            tool_message(tool_payload([
                make_evidence(1),
                make_evidence(2, course_id="c2"),
            ])),
        ])

        state = run(build_graph(agent=agent, writer_fn=writer("只有这条 [资料2]")))

        self.assertEqual(state["citations"], [])
        self.assertEqual(state["verification"]["invalid_citations"], [2])

    def test_agent_prompt_contains_course_scope(self):
        agent = FakeAgent([tool_message(tool_payload([make_evidence(1)]))])

        run(build_graph(agent=agent))

        prompt = agent.calls[0]["inputs"]["messages"][0][1]
        self.assertIn(COURSE_ID, prompt)


class TestSessionIsolation(unittest.TestCase):
    """场景 8：不同会话状态隔离（内存 Checkpointer）"""

    def test_two_threads_keep_separate_state(self):
        calls = []

        def per_task_writer(task, evidence, verification):
            calls.append(task)
            return f"{task} 的答案 [资料1]。"

        graph = build_graph(
            agent=FakeAgent([tool_message(tool_payload([make_evidence(1)]))]),
            writer_fn=per_task_writer,
            checkpointer=InMemorySaver(),
        )

        state_a = run(graph, task="任务A：解释 JSONLoader", thread_id="t1")
        state_b = run(graph, task="任务B：解释 JSON", thread_id="t2")

        self.assertNotEqual(state_a["answer"], state_b["answer"])

        snapshot_a = graph.get_state({"configurable": {"thread_id": "t1"}})
        snapshot_b = graph.get_state({"configurable": {"thread_id": "t2"}})

        self.assertEqual(snapshot_a.values["task"], "任务A：解释 JSONLoader")
        self.assertEqual(snapshot_b.values["task"], "任务B：解释 JSON")

    def test_rerun_same_thread_replaces_task(self):
        graph = build_graph(
            agent=FakeAgent([tool_message(tool_payload([make_evidence(1)]))]),
            checkpointer=InMemorySaver(),
        )

        run(graph, task="第一次任务", thread_id="t1")
        state = run(graph, task="第二次任务", thread_id="t1")

        self.assertEqual(state["task"], "第二次任务")


class TestModePropagation(unittest.TestCase):
    """检索模式透传与默认值"""

    def test_explicit_mode_used_by_supplement(self):
        agent = FakeAgent([tool_message(tool_payload([]))])
        service = FakeService([make_evidence(1)])

        run(build_graph(agent=agent, service=service), mode="hybrid")

        self.assertEqual(service.calls[0][2]["mode"], "hybrid")


class TestGraphBudgetLimits(unittest.TestCase):
    """Graph 层硬预算：并行调用统计、预算耗尽、补充检索总预算"""

    def test_parallel_tool_messages_counted(self):
        agent = FakeAgent([
            tool_message(tool_payload([make_evidence(1)]), "call-1"),
            tool_message(tool_payload([make_evidence(2)]), "call-2"),
            tool_message(tool_payload([make_evidence(3)]), "call-3"),
        ])

        state = run(build_graph(agent=agent))

        self.assertEqual(state["tool_calls"], 3)
        self.assertEqual(state["tool_executions"], 3)
        self.assertEqual(state["tool_blocked"], 0)

    def test_blocked_calls_not_counted_as_executed(self):
        """被 Middleware 拦截的调用只算请求，不算执行"""

        blocked = ToolMessage(
            content="Tool call limit exceeded. Do not make additional tool calls.",
            tool_call_id="call-2",
            status="error",
        )
        agent = FakeAgent([
            tool_message(tool_payload([make_evidence(1)]), "call-1"),
            blocked,
        ])

        state = run(build_graph(agent=agent))

        self.assertEqual(state["tool_calls"], 2)
        self.assertEqual(state["tool_executions"], 1)
        self.assertEqual(state["tool_blocked"], 1)
        self.assertEqual(state["tool_failures"], 0)

    def test_tool_business_failure_counted_separately(self):
        """工具执行但返回 ok=false 记为失败，不计入拦截"""

        failed = ToolMessage(
            content=json.dumps({"ok": False, "error": "ValueError: 课程不存在"}),
            tool_call_id="call-1",
        )
        agent = FakeAgent([failed])

        state = run(build_graph(agent=agent, service=FakeService([])))

        self.assertEqual(state["tool_calls"], 1)
        self.assertEqual(state["tool_executions"], 0)
        self.assertEqual(state["tool_failures"], 1)
        self.assertEqual(state["tool_blocked"], 0)

    def test_supplement_consumes_remaining_tool_budget(self):
        """补充检索必须占用全流程剩余工具预算"""

        agent = FakeAgent([])
        service = FakeService([])

        state = graph_invoke(
            build_graph(agent=agent, service=service),
            {
                **initial_state(TASK, COURSE_ID),
                "tool_calls": MAX_TOOL_CALLS - 1,
            },
        )

        # 剩余预算只够 1 次补充检索，第二轮被预算拦住
        self.assertEqual(state["retries"], 1)
        self.assertEqual(len(service.calls), 1)

    def test_exhausted_budget_skips_agent_invocation(self):
        agent = FakeAgent([tool_message(tool_payload([make_evidence(1)]))])
        graph = build_graph(agent=agent, service=FakeService([]))

        state = graph.invoke(
            {
                **initial_state(TASK, COURSE_ID),
                "tool_calls": MAX_TOOL_CALLS,
            },
            config={
                "configurable": {"thread_id": "t-budget"},
                "recursion_limit": 30,
            },
        )

        # 预算耗尽后不再调用 create_agent，也就不会触达检索服务
        self.assertEqual(agent.calls, [])
        self.assertTrue(any("预算" in item for item in state["errors"]))
        self.assertEqual(state["tool_calls"], MAX_TOOL_CALLS)
        self.assertEqual(state["answer"], INSUFFICIENT_ANSWER)

    def test_supplement_rounds_capped_by_total_budget(self):
        agent = FakeAgent([tool_message(tool_payload([]))])
        service = FakeService([])

        def planner_many(task, course_id):
            return TaskPlan(
                intent="explain",
                queries=[f"{task} 的第 {index} 个问题" for index in range(1, 6)],
            )

        state = run(build_graph(
            agent=agent,
            service=service,
            planner_fn=planner_many,
        ))

        # 计划有 5 个子问题，但补充检索总预算只允许 2 轮
        self.assertEqual(state["retries"], MAX_SUPPLEMENT_ROUNDS)
        self.assertEqual(len(service.calls), MAX_SUPPLEMENT_ROUNDS)


class TestExecutionStatus(unittest.TestCase):
    """执行异常、证据不足、部分完成、正常完成必须区分"""

    def test_executor_exception_is_not_insufficient(self):
        graph = build_graph(agent=FakeAgent(error=RuntimeError("boom")))

        state = run(graph)

        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["answer"], EXECUTION_FAILED_ANSWER)
        self.assertEqual(state["citation_status"], "failed")
        self.assertTrue(state["execution_failed"])
        self.assertNotEqual(state["answer"], INSUFFICIENT_ANSWER)

    def test_partial_when_execution_degraded_but_evidence_exists(self):
        graph = build_graph(agent=FakeAgent(error=RuntimeError("boom")))

        state = graph_invoke(graph, {
            **initial_state(TASK, COURSE_ID),
            "evidence": [make_evidence()],
        })

        # 有可用证据时仍生成答案，但整体标记为部分完成
        self.assertEqual(state["status"], "partial")
        self.assertNotEqual(state["answer"], EXECUTION_FAILED_ANSWER)
        self.assertNotEqual(state["answer"], INSUFFICIENT_ANSWER)

    def test_genuine_insufficient_evidence(self):
        state = run(build_graph(agent=FakeAgent([])))

        self.assertEqual(state["status"], "insufficient")
        self.assertEqual(state["answer"], INSUFFICIENT_ANSWER)
        self.assertFalse(state["execution_failed"])

    def test_completed_status(self):
        state = run(build_graph(agent=FakeAgent([
            tool_message(tool_payload([make_evidence(1)])),
        ])))

        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["citation_status"], "cited")


class TestToolEvents(unittest.TestCase):
    """工具事件必须在执行瞬间记录，不依赖 invoke 正常返回"""

    def test_events_kept_when_invoke_raises(self):
        def failing_factory(course_id, mode=None, on_event=None):
            class FailingAgent:
                def invoke(self, inputs, config=None):
                    on_event({"phase": "start", "tool": "search_course_material",
                              "payload": {"question": "q"}})
                    on_event({"phase": "success", "tool": "search_course_material",
                              "payload": {}})
                    raise RuntimeError("boom")

            return FailingAgent()

        graph = build_agent_graph(
            planner_fn=planner(),
            agent_factory=failing_factory,
            writer_fn=writer(),
            service=FakeService(),
        )

        state = run(graph)

        self.assertEqual(len(state["tool_events"]), 2)
        self.assertEqual(state["tool_executions"], 1)
        self.assertEqual(state["tool_calls"], 1)
        self.assertTrue(state["execution_failed"])
        self.assertEqual(state["status"], "failed")


class TestVerifierCoverage(unittest.TestCase):
    """覆盖率修复：通用词不参与、子问题独立计算、正反例都可解释"""

    def setUp(self):
        self.verifier = verify_node

    def verify(self, task, plan, evidence_text):
        return self.verifier({
            "task": task,
            "plan": plan,
            "queries": [],
            "course_id": COURSE_ID,
            "evidence": [make_evidence(text=evidence_text)],
        })["verification"]

    def test_relevant_evidence_is_sufficient(self):
        result = self.verify(
            "总结这节课中 JSONLoader 的使用步骤，并给出对应的视频时间段",
            ["JSONLoader 的使用步骤有哪些", "JSONLoader 的参数如何配置"],
            "JSONLoader 的用途是把 JSON 数据加载为 Document，主要参数是 jq_schema。",
        )

        self.assertTrue(result["sufficient"])

    def test_unrelated_evidence_is_insufficient(self):
        result = self.verify(
            "这节课有没有讲解 Kubernetes Pod 的调度策略？",
            ["课程内容是否包含 Kubernetes Pod 调度策略"],
            "JSONLoader 的用途是把 JSON 数据加载为 Document。",
        )

        self.assertFalse(result["sufficient"])

    def test_generic_words_do_not_create_false_positive(self):
        """只有「课程/内容/讲解」等套话命中时不能判定为有证据"""

        result = self.verify(
            "课程内容是否包含量子隧穿效应的讲解",
            ["课程是否讲解量子隧穿效应"],
            "这节课的内容讲解了一些资料的介绍。",
        )

        self.assertFalse(result["sufficient"])


if __name__ == "__main__":
    unittest.main()
