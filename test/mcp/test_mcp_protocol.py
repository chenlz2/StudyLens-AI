"""
MCP 真实协议测试

协议层不 Mock：
- Server 使用真正的 FastMCP；
- Client 使用真正的 MultiServerMCPClient / MCP ClientSession；
- 只用 Mock RetrievalService 替换业务检索（不触碰 Milvus / Embedding / LLM）。

覆盖：
1. 工具注册（公开 API FastMCP.list_tools）；
2. stdio 子进程启动 + 真实握手 + 工具发现 + 正常关闭（不调用业务工具，避免真实检索）；
3. 内存传输真实协议调用 search_course_material，返回证据与时间戳；
4. 非法参数与 course_id 注入被拒绝；
5. 不暴露文件 / Shell / SQL / 写库工具；
6. 异常信息不泄露连接串或本地敏感路径。
"""
import asyncio
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

try:
    import mcp.server.fastmcp  # noqa: F401

    HAS_MCP = True
except Exception:  # noqa: BLE001
    HAS_MCP = False

try:
    import langchain_mcp_adapters.client  # noqa: F401

    HAS_ADAPTERS = True
except Exception:  # noqa: BLE001
    HAS_ADAPTERS = False

COURSE_ID = "jsonloader_real_001"
FORBIDDEN = ("sql", "shell", "write", "delete", "file", "python", "execute")


class FakeService:
    """Mock 业务检索：返回固定课程证据，不访问 Milvus / Embedding"""

    def __init__(self):
        self.calls = []

    def search(self, question, course_id, **kwargs):
        from studylens.evidence import Evidence
        from studylens.rag.retrieval_service import RetrievalResult

        self.calls.append(question)
        evidence = Evidence.from_record(
            {
                "id": 1,
                "course_id": course_id,
                "text": "JSONLoader 通过 jq_schema 指定要提取的 JSON 路径。",
                "score": 0.9,
                "source": "jsonloader_real_001.json",
                "start_time": 410.0,
                "end_time": 435.0,
            },
            mode="dense",
            rank=1,
        )
        return RetrievalResult(
            question=question,
            course_id=course_id,
            retrieval_mode=kwargs.get("mode") or "dense",
            evidence=(evidence,),
        )


class BrokenService:
    """模拟检索层异常，检查错误信息是否泄露敏感内容"""

    def search(self, *args, **kwargs):
        raise RuntimeError(
            "milvus 192.168.1.10:19530 auth failed, password=secret, "
            "file E:\\delect\\Studylens-AI\\.env"
        )


@unittest.skipUnless(HAS_MCP, "未安装 mcp")
class TestServerRegistration(unittest.TestCase):
    def test_list_tools_public_api(self):
        from studylens.mcp.catalog import COURSE_TOOL_NAMES
        from studylens.mcp.server import build_server

        server = build_server(COURSE_ID, service=FakeService())
        tools = asyncio.run(server.list_tools())

        self.assertEqual({item.name for item in tools}, set(COURSE_TOOL_NAMES))
        for item in tools:
            self.assertTrue(item.description)

    def test_no_high_privilege_tools(self):
        from studylens.mcp.server import build_server

        server = build_server(COURSE_ID, service=FakeService())
        tools = asyncio.run(server.list_tools())
        names = {item.name.lower() for item in tools}

        for word in FORBIDDEN:
            self.assertFalse(
                [name for name in names if word in name],
                f"工具列表出现高危能力关键字：{word}",
            )


@unittest.skipUnless(
    HAS_MCP and HAS_ADAPTERS,
    "未安装 langchain-mcp-adapters",
)
class TestStdioHandshake(unittest.TestCase):
    """真实 stdio 子进程：启动 → 握手 → 发现 4 个工具 → 正常关闭"""

    def test_discover_tools_over_stdio(self):
        from studylens.mcp.client import discover_tools

        tools = asyncio.run(discover_tools(COURSE_ID))
        names = {item["name"] for item in tools}

        self.assertEqual(
            names,
            {
                "search_course_material",
                "get_course_info",
                "list_courses",
                "locate_video",
            },
        )
        # 能完成握手说明 Server 的 stdout 没有被日志污染
        self.assertTrue(all(item["description"] for item in tools))


@unittest.skipUnless(HAS_MCP, "未安装 mcp")
class TestProtocolCall(unittest.TestCase):
    """内存传输的真实 MCP 协议调用（业务层为 Mock 检索）"""

    def _session(self, service):
        from mcp.shared.memory import create_connected_server_and_client_session

        from studylens.mcp.server import build_server

        server = build_server(COURSE_ID, service=service)
        return create_connected_server_and_client_session(server._mcp_server)

    def test_call_search_returns_evidence_with_timestamps(self):
        service = FakeService()

        async def scenario():
            async with self._session(service) as session:
                await session.initialize()
                return await session.call_tool(
                    "search_course_material",
                    {"question": "jq_schema 是什么", "top_k": 3},
                )

        result = asyncio.run(scenario())
        payload = json.loads(result.content[0].text)

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["course_id"], COURSE_ID)
        self.assertEqual(payload["evidence"][0]["start_time"], 410.0)
        self.assertEqual(payload["evidence"][0]["end_time"], 435.0)
        self.assertEqual(service.calls, ["jq_schema 是什么"])

    def test_course_id_injection_rejected_over_protocol(self):
        async def scenario():
            async with self._session(FakeService()) as session:
                await session.initialize()
                return await session.call_tool(
                    "search_course_material",
                    {"question": "x", "course_id": "other_course"},
                )

        result = asyncio.run(scenario())
        text = result.content[0].text
        payload = json.loads(text)

        # FastMCP 会按 schema 丢弃未知参数：注入的 course_id 不生效，
        # 课程范围始终是服务端绑定值；直接调用 catalog 时则显式报错（见 test_mcp_catalog）
        self.assertEqual(payload["course_id"], COURSE_ID)
        self.assertNotIn("other_course", text)

    def test_invalid_top_k_rejected_over_protocol(self):
        async def scenario():
            async with self._session(FakeService()) as session:
                await session.initialize()
                return await session.call_tool(
                    "search_course_material",
                    {"question": "x", "top_k": 99},
                )

        result = asyncio.run(scenario())
        self.assertIn("top_k", result.content[0].text)

    def test_error_does_not_leak_secrets(self):
        async def scenario():
            async with self._session(BrokenService()) as session:
                await session.initialize()
                return await session.call_tool(
                    "search_course_material",
                    {"question": "x"},
                )

        result = asyncio.run(scenario())
        text = result.content[0].text

        self.assertIn("RuntimeError", text)
        for secret in ("password=secret", "192.168.", ".env", "Studylens-AI"):
            self.assertNotIn(secret, text)


if __name__ == "__main__":
    unittest.main()
