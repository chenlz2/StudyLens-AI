"""
MCP Client 最小示例（langchain-mcp-adapters）

流程：启动本地 MCP Server（stdio 子进程）→ 获取工具列表 → 调用工具 → 打印结果。

运行（需要先安装 langchain-mcp-adapters）：
    python -m studylens.mcp.client --course-id jsonloader_real_001 --question "jq_schema 是什么"

注意：这只是独立示例，现有 RAG / LangGraph Agent 仍然直接调用业务函数，
不会为了「统一入口」把内部工具全部 MCP 化（多一层进程通信没有必要）。
"""
import argparse
import asyncio
import json
import os
import sys

from studylens.paths import PROJECT_ROOT


def server_config(course_id):
    """stdio 传输的客户端配置：由客户端拉起服务端子进程"""

    # 子进程需要能找到 studylens 包（仓库内以 src 布局运行，未强制 pip install -e）
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(PROJECT_ROOT / "src"), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)

    return {
        "studylens": {
            "command": sys.executable,
            "args": ["-m", "studylens.mcp.server", "--course-id", course_id],
            "transport": "stdio",
            "env": env,
        }
    }


async def discover_tools(course_id):
    """连接 Server 并返回工具列表（名称 + 描述）"""

    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ImportError as exc:
        raise RuntimeError(
            "未安装 langchain-mcp-adapters。"
            '安装方式（需先确认）：pip install "mcp" "langchain-mcp-adapters"'
        ) from exc

    client = MultiServerMCPClient(server_config(course_id))
    tools = await client.get_tools()
    return [{"name": item.name, "description": item.description} for item in tools]


async def call_tool(course_id, question):
    """发现工具 → 调用 search_course_material → 返回业务结果"""

    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ImportError as exc:
        raise RuntimeError(
            "未安装 langchain-mcp-adapters。"
            '安装方式（需先确认）：pip install "mcp" "langchain-mcp-adapters"'
        ) from exc

    client = MultiServerMCPClient(server_config(course_id))
    tools = await client.get_tools()
    search = next((item for item in tools if item.name == "search_course_material"), None)
    if search is None:
        return {"ok": False, "error": "Server 没有暴露 search_course_material"}

    raw = await search.ainvoke({"question": question})
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"ok": True, "content": raw}

    return raw


def main(argv=None):
    parser = argparse.ArgumentParser(description="StudyLens MCP Client 示例")
    parser.add_argument("--course-id", required=True)
    parser.add_argument("--question", default="jq_schema 是什么")
    args = parser.parse_args(argv)

    try:
        tools = asyncio.run(discover_tools(args.course_id))
        print(json.dumps({"tools": tools}, ensure_ascii=False, indent=2))
        result = asyncio.run(call_tool(args.course_id, args.question))
        print(json.dumps(result, ensure_ascii=False, indent=2)[:2000])
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
