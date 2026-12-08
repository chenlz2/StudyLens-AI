"""
P5.1 DeepAgents 真实集成验证

两种模式：
    python scripts/verify_deepagents_integration.py offline   # 真实框架 + scripted model，零付费请求
    python scripts/verify_deepagents_integration.py run       # 一次性真实复杂学习任务（需授权）

设计原则：
- 集成验证必须走真正的 create_deep_agent，脚本化模型只替代「模型输出」这一层；
- 真实任务复用 P2.1 的 RequestBudget：在 HTTP 请求发出前拦截，重试同样计数；
- 结果写入 data/deepagent_runs（gitignored），不修改 MySQL / Milvus / 视频。
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import deepagents  # noqa: E402
from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402

from studylens.agent import deep_agent  # noqa: E402
from studylens.agent.deep_agent import (  # noqa: E402
    RESEARCH_SUBAGENT_NAME,
    build_deep_agent,
    run_deep_task,
)
from studylens.evidence import Evidence  # noqa: E402
from studylens.rag.retrieval_service import RetrievalResult  # noqa: E402

OUTPUT_DIR = PROJECT_ROOT / "data" / "deepagent_runs"
COURSE_ID = "jsonloader_real_001"


# ===== 模型替身 =====


class ScriptedChatModel(BaseChatModel):
    """按脚本返回消息的假模型：仍由真实 create_deep_agent / SubAgentMiddleware 驱动"""

    responses: list
    index: int = 0
    calls: list = []
    bound: list = []

    @property
    def _llm_type(self):
        return "scripted-deepagent-model"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        position = min(self.index, len(self.responses) - 1)
        self.index += 1
        self.calls.append(position)
        return ChatResult(
            generations=[ChatGeneration(message=self.responses[position])]
        )

    def bind_tools(self, tools, **kwargs):
        # 记录模型实际看到的工具列表（这是「真实暴露的工具」的唯一可信来源）
        self.bound.append([getattr(item, "name", str(item)) for item in tools])
        return self


class CountingChatModel(BaseChatModel):
    """
    真实模型的计数包装：只统计模型调用次数与 token 用量，不改变请求内容。

    deepagents 会把父 Agent 的 model 传给 SubAgent，因此要靠 SubAgent spec 单独注入
    带 label="subagent" 的包装实例，才能区分父子各自的调用次数。
    """

    inner: Any
    # 用 Any 而不是 dict：pydantic 校验 dict 字段时会重建对象，导致外部计数器收不到写入
    counter: Any
    label: str

    @property
    def _llm_type(self):
        return f"counting-{self.label}"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.counter[self.label] = self.counter.get(self.label, 0) + 1
        # 用 invoke 而不是 inner._generate：bind_tools 可能返回 RunnableBinding，没有 _generate
        message = self.inner.invoke(messages, stop=stop)
        usage = getattr(message, "usage_metadata", None)
        if usage:
            self.counter.setdefault("tokens", []).append({
                "agent": self.label,
                "input": usage.get("input_tokens"),
                "output": usage.get("output_tokens"),
                "total": usage.get("total_tokens"),
            })
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools, **kwargs):
        return CountingChatModel(
            inner=self.inner.bind_tools(tools, **kwargs),
            counter=self.counter,
            label=self.label,
        )


class FakeService:
    """离线检索替身：不访问 Milvus，只验证参数绑定与证据流"""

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


def make_evidence(chunk_id=1001):
    return Evidence.from_record(
        {
            "id": chunk_id,
            "course_id": COURSE_ID,
            "text": "JSONLoader 通过 jq_schema 指定要提取的 JSON 路径。",
            "score": 0.91,
            "score_type": "cosine",
            "source": "jsonloader_real_001.json",
            "start_time": 410.0,
            "end_time": 435.0,
            "modalities": "asr+ocr",
            "frame_ids": ["frame_0410"],
            "frame_timestamps": [410.0],
            "ocr_covered": True,
            "window_id": "w_0410_0435",
        },
        mode="hybrid_rerank",
        rank=1,
    )


# ===== offline：真实框架 + scripted model =====


def tool_names(tools):
    return [getattr(item, "name", str(item)) for item in tools]


def file_tool_payload(tool, value):
    """按工具真实参数名构造调用参数，避免猜测签名"""

    field_name = next(iter(tool.args))
    return {field_name: value}


def run_offline():
    checks = []

    def record(name, passed, detail=None):
        checks.append({"name": name, "pass": bool(passed), "detail": detail})

    service = FakeService([make_evidence()])
    scripted = ScriptedChatModel(responses=[
        # 主 Agent：委派子智能体
        AIMessage(content="", tool_calls=[{
            "name": "task",
            "args": {
                "description": "检索 JSONLoader 的 jq_schema 用法",
                "subagent_type": RESEARCH_SUBAGENT_NAME,
            },
            "id": "call-task-1",
        }]),
        # SubAgent：调用课程检索工具
        AIMessage(content="", tool_calls=[{
            "name": "search_course_material",
            "args": {"question": "jq_schema 是什么"},
            "id": "call-search-1",
        }]),
        # SubAgent：汇报证据（在预算内结束）
        AIMessage(content="证据 [资料1]：JSONLoader 用 jq_schema 指定路径，410-435 秒。"),
        # 主 Agent：读取已收集证据（不重新检索）
        AIMessage(content="", tool_calls=[{
            "name": "read_collected_evidence",
            "args": {"top_n": 2},
            "id": "call-read-1",
        }]),
        # 主 Agent：输出学习报告
        AIMessage(content=(
            "## 核心知识点\nJSONLoader 用 jq_schema 指定路径 [资料1]（410-435 秒）。\n"
            "```python\n# （模型补充，非课程原文）\n```\n"
        )),
    ])

    # 观察真实 create_deep_agent 装配出来的 SubAgentMiddleware
    import deepagents.graph as deepagents_graph

    captured = {}

    class RecordingSubAgentMiddleware(deepagents_graph.SubAgentMiddleware):
        def __init__(self, *args, **kwargs):
            captured["subagents"] = kwargs.get("subagents")
            captured["instance"] = self
            super().__init__(*args, **kwargs)

    original = deepagents_graph.SubAgentMiddleware
    deepagents_graph.SubAgentMiddleware = RecordingSubAgentMiddleware

    original_create_agent = deepagents_graph.create_agent

    def recording_create_agent(*args, **kwargs):
        captured["main_middleware"] = kwargs.get("middleware")
        return original_create_agent(*args, **kwargs)

    deepagents_graph.create_agent = recording_create_agent
    try:
        # 独立构建一次，仅用于确认返回的确实是真实框架的 CompiledStateGraph
        probe = build_deep_agent(
            COURSE_ID,
            mode="hybrid_rerank",
            data_source="asr",
            service=service,
            model=ScriptedChatModel(responses=[AIMessage(content="probe")]),
        )
        # 端到端任务必须由 run_deep_task 自己构建 Agent，
        # 否则工具会绑定到另一个 budget / collector，预算与证据都不是同一次执行
        result = run_deep_task(
            "整理 JSONLoader 的核心知识点、代码示例、5 道面试题与视频时间戳",
            COURSE_ID,
            mode="hybrid_rerank",
            data_source="asr",
            service=service,
            model=scripted,
        )
    finally:
        deepagents_graph.SubAgentMiddleware = original
        deepagents_graph.create_agent = original_create_agent

    record(
        "real_create_deep_agent",
        deepagents.__version__ == "0.7.46"
        and type(probe).__name__ == "CompiledStateGraph",
        {"deepagents": deepagents.__version__, "agent_type": type(probe).__name__},
    )

    subagents = captured.get("subagents") or []
    record(
        "single_subagent_named_general_purpose",
        [item.get("name") for item in subagents] == [RESEARCH_SUBAGENT_NAME],
        [item.get("name") for item in subagents],
    )
    sub_middleware = [
        type(item).__name__
        for item in (subagents[0].get("middleware") if subagents else [])
    ]
    record(
        "subagent_has_budget_middleware",
        "ToolCallLimitMiddleware" in sub_middleware
        and "ModelCallLimitMiddleware" in sub_middleware,
        sub_middleware,
    )

    task_tools = [
        item for item in getattr(captured.get("instance"), "tools", [])
        if getattr(item, "name", "") == "task"
    ]
    record(
        "task_tool_exposed_with_subagent_listing",
        bool(task_tools) and RESEARCH_SUBAGENT_NAME in (task_tools[0].description or ""),
        (task_tools[0].description or "")[:120] if task_tools else None,
    )

    record(
        "task_tool_triggered_subagent",
        # 5 条脚本响应全部被消费：委派 → 检索 → 子汇报 → 主读取证据 → 主成文
        scripted.index == 5 and result["budget"].get("subagent_tool_calls") == 1,
        {"scripted_model_calls": scripted.index, "budget": result["budget"]},
    )
    record(
        "subagent_evidence_shared_with_main",
        len(result["evidence"]) == 1 and result["citation_status"] == "cited",
        {
            "evidence": len(result["evidence"]),
            "citations": [item["evidence_index"] for item in result["citations"]],
        },
    )
    record(
        "role_split_tool_budget",
        result["budget"]["subagent_tool_calls"] == 1
        and result["budget"]["main_tool_calls"] == 0
        and result["budget"]["subagent_tool_limit"] == 4
        and result["budget"]["main_tool_limit"] == 4,
        result["budget"],
    )
    record(
        "task_delegation_limited",
        any(
            getattr(item, "tool_name", None) == "task" and getattr(item, "run_limit", None) == 1
            for item in (captured.get("main_middleware") or [])
        ),
        [
            {"name": type(item).__name__, "tool_name": getattr(item, "tool_name", None),
             "run_limit": getattr(item, "run_limit", None)}
            for item in (captured.get("main_middleware") or [])
        ],
    )
    record(
        "evidence_read_no_new_retrieval",
        result["budget"]["evidence_reads"] == 1 and len(service.calls) == 1,
        {"evidence_reads": result["budget"]["evidence_reads"], "service_calls": len(service.calls)},
    )
    record(
        "cross_course_evidence_filtered",
        _check_cross_course(captured),
        "跨课程证据被过滤",
    )
    record(
        "no_evidence_no_fabricated_citation",
        _check_no_fabrication(service),
        "无证据时不产生有效引用",
    )
    record(
        "course_mode_source_bound",
        bool(service.calls) and service.calls[0]["course_id"] == COURSE_ID
        and service.calls[0]["mode"] == "hybrid_rerank"
        and service.calls[0]["data_source"] == "asr",
        service.calls,
    )

    main_tools = scripted.bound[0] if scripted.bound else []
    sub_tools = scripted.bound[1] if len(scripted.bound) > 1 else []
    record(
        "main_tool_list",
        {
            "search_course_material", "locate_video", "get_course_info", "list_courses",
            "task", "write_todos", "read_collected_evidence",
        }.issubset(set(main_tools)),
        main_tools,
    )
    record(
        "subagent_tool_list_excludes_task",
        "search_course_material" in sub_tools
        and "task" not in sub_tools
        and "read_collected_evidence" not in sub_tools,
        sub_tools,
    )

    # StateBackend：读真实项目密钥路径应返回「文件不存在」，而不是磁盘内容
    record(
        "state_backend_memory_only",
        _check_state_backend(),
        "read_file('/.env') 未返回磁盘内容",
    )

    record(
        "langgraph_baseline_intact",
        _check_baseline(),
        "build_agent_graph 仍可编译",
    )

    payload = {
        "mode": "offline",
        "deepagents_version": deepagents.__version__,
        "checks": checks,
        "passed": all(item["pass"] for item in checks),
        "agent_result": {
            "status": result["status"],
            "citation_status": result["citation_status"],
            "evidence": result["evidence"],
            "citations": result["citations"],
            "budget": result["budget"],
            "answer": result["answer"],
        },
        "scripted_model_calls": scripted.index,
    }
    return payload


def _check_cross_course(captured):
    """证据读取只返回本课程证据，跨课程证据不会进入上下文"""

    from studylens.agent.deep_agent import (
        EvidenceCollector,
        build_evidence_reader_tool,
    )

    collector = EvidenceCollector()
    collector.register([
        {
            "chunk_id": "ours",
            "course_id": COURSE_ID,
            "text": "本课程原文",
            "source": "jsonloader_real_001.json",
            "start_time": 410.0,
            "end_time": 435.0,
        },
        {
            "chunk_id": "other",
            "course_id": "other_course",
            "text": "别的课程内容",
            "source": "other.json",
            "start_time": 0.0,
            "end_time": 1.0,
        },
    ])
    reader = build_evidence_reader_tool(COURSE_ID, collector)
    payload = json.loads(reader.invoke({}))
    del captured

    return payload["count"] == 1 and payload["evidence"][0]["chunk_id"] == "ours"


def _check_no_fabrication(service):
    """没有任何检索结果时，报告里的 [资料N] 不能变成有效引用"""

    scripted = ScriptedChatModel(responses=[
        AIMessage(content="课程讲了 jq_schema 的用法 [资料1]，时间戳 410 秒。"),
    ])
    empty_service = FakeService([])
    empty_service.calls = [] if not service else empty_service.calls

    result = run_deep_task(
        "整理 JSONLoader 知识点",
        COURSE_ID,
        mode="hybrid_rerank",
        data_source="asr",
        service=empty_service,
        model=scripted,
    )

    return (
        result["evidence"] == []
        and result["citations"] == []
        and result["citation_status"] == "insufficient"
    )


def _check_state_backend():
    """真实文件工具在 StateBackend 下只应看到内存状态，读不到项目文件或密钥"""

    from langchain_core.messages import HumanMessage

    scripted = ScriptedChatModel(responses=[
        AIMessage(content="", tool_calls=[{
            "name": "read_file",
            "args": {"file_path": "/.env"},
            "id": "call-read-1",
        }]),
        AIMessage(content="读取结束"),
    ])
    agent = build_deep_agent(
        COURSE_ID,
        service=FakeService([make_evidence()]),
        model=scripted,
    )
    state = agent.invoke(
        {"messages": [HumanMessage(content="读取配置文件")]},
        # deepagents 的每个 middleware 钩子都占一个超步，recursion_limit 需要留足
        config={"recursion_limit": 40},
    )

    contents = []
    for message in state.get("messages") or []:
        content = getattr(message, "content", "")
        if isinstance(content, str):
            contents.append(content)

    joined = "\n".join(contents)
    return "DEEPSEEK_API_KEY" not in joined and "MILVUS" not in joined


def _check_baseline():
    from studylens.agent.graph import build_agent_graph

    graph = build_agent_graph()
    nodes = set(graph.get_graph().nodes)
    return {"planner", "executor", "verifier", "supplement", "writer", "audit"}.issubset(nodes)


# ===== run：一次性真实任务（需授权）=====


REAL_TASK = (
    "请根据当前课程资料，整理 JSONLoader 的核心知识点、一个代码示例、"
    "5 道面试题及参考答案，并提供真实课程证据和视频时间戳。"
    "区分课程原文与模型补充内容。"
)


def run_real():
    from acceptance_agent_budget import RequestBudget, install

    from studylens.rag.llm import get_chat_model

    limits = {"llm": 16, "embedding": 8, "rerank": 8, "other": 0}
    budget = install(RequestBudget(limits))

    counter = {}
    real_model = get_chat_model()
    main_model = CountingChatModel(inner=real_model, counter=counter, label="main")

    # SubAgent 使用独立的计数包装，才能区分父子各自的模型调用次数
    original_subagent = deep_agent.build_research_subagent

    def patched_subagent(tools):
        spec = original_subagent(tools)
        spec["model"] = CountingChatModel(
            inner=real_model,
            counter=counter,
            label="subagent",
        )
        return spec

    deep_agent.build_research_subagent = patched_subagent

    started = time.perf_counter()
    error = None
    try:
        result = run_deep_task(
            REAL_TASK,
            COURSE_ID,
            mode="hybrid_rerank",
            data_source="asr",
            model=main_model,
        )
    except Exception as exc:  # 预算耗尽等异常：保留现场
        error = f"{type(exc).__name__}: {exc}"
        result = {
            "status": "failed",
            "answer": "",
            "evidence": [],
            "citations": [],
            "budget": {},
            "errors": [error],
        }
    finally:
        deep_agent.build_research_subagent = original_subagent
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)

    payload = {
        "mode": "real",
        "course_id": COURSE_ID,
        "data_source": "asr",
        "retrieval_mode": "hybrid_rerank",
        "task": REAL_TASK,
        "elapsed_ms": elapsed_ms,
        "budget": budget.snapshot(),
        "requests": budget.records,
        "model_calls": {key: value for key, value in counter.items() if key != "tokens"},
        "tokens": counter.get("tokens", []),
        "result": result,
        "error": error,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "p52_real_run.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "status": result.get("status"),
        "citation_status": result.get("citation_status"),
        "budget": budget.snapshot(),
        "model_calls": payload["model_calls"],
        "elapsed_ms": elapsed_ms,
        "evidence": len(result.get("evidence") or []),
        "citations": len(result.get("citations") or []),
        "output": str(out_path),
    }, ensure_ascii=False, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", default="offline", choices=["offline", "run"])
    args = parser.parse_args()

    if args.mode == "offline":
        payload = run_offline()
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = OUTPUT_DIR / "p51_offline.json"
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        for item in payload["checks"]:
            print(("PASS " if item["pass"] else "FAIL ") + item["name"])
            if not item["pass"]:
                print("     detail:", json.dumps(item["detail"], ensure_ascii=False)[:300])
        print(json.dumps({"passed": payload["passed"], "output": str(out_path)}, ensure_ascii=False))
        return 0 if payload["passed"] else 1

    return run_real()


if __name__ == "__main__":
    sys.exit(main())
