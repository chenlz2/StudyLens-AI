"""
LangGraph Agent 工作流组装

图结构：
    START → planner → executor → verifier ─┬→ supplement → verifier
                                           └→ writer → audit → END

edges 说明：
- planner → executor：先规划检索子问题，再交给 create_agent 执行工具；
- executor → verifier：执行结果统一进入证据验证；
- verifier → supplement：证据不足且预算未耗尽时做有限补充检索；
- verifier → writer：证据充足或预算耗尽（含重试上限、工具预算上限）；
- writer → audit：生成回答后做引用审计，只保留有效引用。

状态持久化使用 LangGraph 原生 Checkpointer；
第一版只使用 InMemorySaver（进程内），不具备跨进程持久化能力。
"""
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from studylens.agent.nodes import (
    audit_node,
    make_executor,
    make_planner,
    make_supplement,
    make_writer,
    route_after_verify,
    verify_node,
)
from studylens.agent.state import GRAPH_RECURSION_LIMIT, AgentState
from studylens.settings import settings

# 进程内单例：图与内存 Checkpointer 共享，便于会话隔离与状态查询
_COMPILED_GRAPH = None
_CHECKPOINTER = None


def build_agent_graph(
    checkpointer=None,
    planner_fn=None,
    agent_factory=None,
    writer_fn=None,
    service=None,
):
    """
    构建并编译 Agent 图。

    Args:
        checkpointer: LangGraph Checkpointer（默认不启用）
        planner_fn: 规划函数，默认调用模型结构化输出
        agent_factory: create_agent 工厂，默认构建 LangChain Agent
        writer_fn: 回答生成函数，默认调用模型
        service: 检索服务，默认 RetrievalService()
    """

    builder = StateGraph(AgentState)

    builder.add_node("planner", make_planner(planner_fn))
    builder.add_node("executor", make_executor(agent_factory))
    builder.add_node("verifier", verify_node)
    builder.add_node("supplement", make_supplement(service))
    builder.add_node("writer", make_writer(writer_fn))
    builder.add_node("audit", audit_node)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "executor")
    builder.add_edge("executor", "verifier")
    builder.add_conditional_edges(
        "verifier",
        route_after_verify,
        {"supplement": "supplement", "writer": "writer"},
    )
    builder.add_edge("supplement", "verifier")
    builder.add_edge("writer", "audit")
    builder.add_edge("audit", END)

    return builder.compile(checkpointer=checkpointer)


def get_agent_graph():
    """获取进程内单例图（带内存 Checkpointer），供 Agent API 复用"""

    global _COMPILED_GRAPH, _CHECKPOINTER

    if _COMPILED_GRAPH is None:
        _CHECKPOINTER = InMemorySaver()
        _COMPILED_GRAPH = build_agent_graph(checkpointer=_CHECKPOINTER)

    return _COMPILED_GRAPH


def initial_state(task, course_id, mode=None):
    """构造初始状态；未指定模式时使用配置中的检索模式（默认 dense）"""

    return {
        "task": task,
        "course_id": course_id,
        "mode": mode or settings.rag_retrieval_mode,
        "evidence": [],
        "queries": [],
        "errors": [],
        "retries": 0,
        "tool_calls": 0,
        "tool_executions": 0,
        "tool_failures": 0,
        "tool_blocked": 0,
        "tool_events": [],
        "execution_failed": False,
        "status": "running",
        "finished": False,
    }


def run_agent_task(task, course_id, mode=None, thread_id=None, graph=None):
    """
    执行一次 Agent 任务。

    Returns:
        (thread_id, final_state)
        thread_id 是 Checkpointer 的会话标识，相同 thread_id 会复用同一份会话状态。
    """

    compiled = graph or get_agent_graph()
    thread_id = thread_id or f"agent-{uuid4().hex}"

    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": GRAPH_RECURSION_LIMIT,
    }

    state = compiled.invoke(
        initial_state(task, course_id, mode),
        config=config,
    )

    return thread_id, state
