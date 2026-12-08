"""
Agent 核心框架（LangChain + LangGraph）

对外入口：
- build_agent_graph：构建可注入依赖的工作流（测试 / 自定义编排）
- run_agent_task：执行一次任务并返回会话标识与最终状态
- get_agent_graph：进程内单例图（带内存 Checkpointer）
"""
from studylens.agent.graph import (
    build_agent_graph,
    get_agent_graph,
    initial_state,
    run_agent_task,
)
from studylens.agent.state import AgentState, TaskPlan

__all__ = [
    "AgentState",
    "TaskPlan",
    "build_agent_graph",
    "get_agent_graph",
    "initial_state",
    "run_agent_task",
]
