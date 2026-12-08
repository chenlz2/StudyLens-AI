"""
Agent 预算控制测试（真实 create_agent + 原生 Middleware）

说明：
- 模型使用脚本化假模型，不调用任何付费 API；
- 工具是本地假工具，不访问 Milvus / MySQL；
- 验证重点是「工具调用限制在真正执行之前生效」，而不是事后统计。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool

from studylens.agent.state import AGENT_MODEL_CALL_LIMIT, MAX_TOOL_CALLS

EXECUTED = []


@tool("counted_tool")
def counted_tool(query: str) -> str:
    """记录真正被执行的工具调用"""

    EXECUTED.append(query)
    return '{"ok": true}'


class ScriptedToolModel(BaseChatModel):
    """按脚本返回消息的假模型，仍走真实 create_agent 与 Middleware"""

    responses: list
    index: int = 0

    @property
    def _llm_type(self):
        return "scripted-tool-model"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        position = min(self.index, len(self.responses) - 1)
        self.index += 1
        return ChatResult(
            generations=[ChatGeneration(message=self.responses[position])]
        )

    def bind_tools(self, tools, **kwargs):
        return self


def tool_calls(count, prefix="call"):
    return [
        {
            "name": "counted_tool",
            "args": {"query": f"{prefix}-{index}"},
            "id": f"{prefix}-{index}",
        }
        for index in range(1, count + 1)
    ]


def build_agent(model, middleware, tools=None):
    return create_agent(
        model=model,
        tools=tools or [counted_tool],
        system_prompt="test",
        middleware=middleware,
    )


class BudgetTestBase(unittest.TestCase):
    def setUp(self):
        EXECUTED.clear()


class TestToolCallLimit(BudgetTestBase):
    """工具调用限制必须在执行前生效"""

    def test_parallel_calls_blocked_before_execution(self):
        model = ScriptedToolModel(responses=[
            AIMessage(content="", tool_calls=tool_calls(3)),
            AIMessage(content="完成"),
        ])
        agent = build_agent(
            model,
            [ToolCallLimitMiddleware(run_limit=1, exit_behavior="continue")],
        )

        result = agent.invoke(
            {"messages": [("user", "检索三个问题")]},
            config={"recursion_limit": 10},
        )

        # 模型一次请求了 3 个并行工具调用，只有第 1 个真正执行
        self.assertEqual(EXECUTED, ["call-1"])

        tool_messages = [
            item for item in result["messages"] if isinstance(item, ToolMessage)
        ]
        self.assertEqual(len(tool_messages), 3)
        blocked = [
            item for item in tool_messages if item.status == "error"
        ]
        self.assertEqual(len(blocked), 2)

    def test_zero_budget_blocks_every_tool(self):
        model = ScriptedToolModel(responses=[
            AIMessage(content="", tool_calls=tool_calls(2)),
            AIMessage(content="完成"),
        ])
        agent = build_agent(
            model,
            [ToolCallLimitMiddleware(run_limit=0, exit_behavior="continue")],
        )

        agent.invoke(
            {"messages": [("user", "不要调用任何工具")]},
            config={"recursion_limit": 10},
        )

        self.assertEqual(EXECUTED, [])

    def test_budget_spans_multiple_model_turns(self):
        """跨多轮模型调用的累计预算，而不是单次请求预算"""

        model = ScriptedToolModel(responses=[
            AIMessage(content="", tool_calls=tool_calls(1, prefix="turn1")),
            AIMessage(content="", tool_calls=tool_calls(2, prefix="turn2")),
            AIMessage(content="完成"),
        ])
        agent = build_agent(
            model,
            [ToolCallLimitMiddleware(run_limit=2, exit_behavior="continue")],
        )

        agent.invoke(
            {"messages": [("user", "连续检索")]},
            config={"recursion_limit": 10},
        )

        self.assertEqual(EXECUTED, ["turn1-1", "turn2-1"])


class TestModelCallLimit(BudgetTestBase):
    """模型循环上限"""

    def test_model_calls_stop_at_limit(self):
        # 每次模型调用都继续请求工具，模拟停不下来的循环
        model = ScriptedToolModel(responses=[
            AIMessage(content="", tool_calls=tool_calls(1))
        ])
        agent = build_agent(
            model,
            [ModelCallLimitMiddleware(run_limit=2, exit_behavior="end")],
        )

        result = agent.invoke(
            {"messages": [("user", "无限循环")]},
            config={"recursion_limit": 20},
        )

        # 模型正好被调用 2 次，未达到 recursion_limit 就结束
        self.assertEqual(model.index, 2)
        self.assertTrue(result["messages"])


class TestFactoryBudgetWiring(BudgetTestBase):
    """默认执行器确实挂载了两个 Middleware"""

    def test_default_factory_installs_middleware(self):
        with patch("langchain.agents.create_agent") as mock_create:
            from studylens.agent.nodes import default_agent_factory

            with patch("studylens.rag.llm.get_chat_model"):
                default_agent_factory("c1")

        middleware = mock_create.call_args.kwargs["middleware"]
        names = [type(item).__name__ for item in middleware]
        self.assertEqual(
            names,
            ["ToolCallLimitMiddleware", "ModelCallLimitMiddleware"],
        )

        call_limit = middleware[0]
        self.assertEqual(call_limit.run_limit, MAX_TOOL_CALLS)
        self.assertEqual(call_limit.exit_behavior, "continue")

        model_limit = middleware[1]
        self.assertEqual(model_limit.run_limit, AGENT_MODEL_CALL_LIMIT)
        self.assertEqual(model_limit.exit_behavior, "end")


if __name__ == "__main__":
    unittest.main()
