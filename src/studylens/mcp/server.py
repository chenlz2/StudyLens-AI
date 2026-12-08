"""
MCP Server（stdio 本地传输）

只做协议适配：把 catalog 里的 4 个只读课程工具注册成 MCP 工具。
不暴露 SQL、文件、命令执行、数据库修改等能力；课程 ID 由启动参数固定。

运行（需要先安装 mcp）：
    python -m studylens.mcp.server --course-id jsonloader_real_001
"""
import argparse
import json
import sys

from studylens.mcp.catalog import (
    COURSE_TOOL_SPECS,
    ToolArgumentError,
    call_course_tool,
)


def _dumps(payload):
    return json.dumps(payload, ensure_ascii=False)


def build_server(course_id, service=None, session_factory=None):
    """
    构建 FastMCP Server。

    Raises:
        RuntimeError: 未安装官方 mcp SDK
    """

    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise RuntimeError(
            "未安装官方 MCP SDK，无法启动 MCP Server。"
            '安装方式（需先确认）：pip install "mcp" "langchain-mcp-adapters"'
        ) from exc

    server = FastMCP("studylens-course")

    def _call(tool_name, arguments):
        try:
            return _dumps(call_course_tool(
                tool_name,
                arguments,
                course_id=course_id,
                service=service,
                session_factory=session_factory,
            ))
        except ToolArgumentError as exc:
            # 参数错误作为结构化结果返回，不泄露内部堆栈
            return _dumps({"ok": False, "error": str(exc)})

    # 每个工具都写明确的类型签名：FastMCP 据此生成 JSON Schema，
    # 客户端传未知参数（例如 course_id）会在协议层直接被拒绝
    @server.tool(name="search_course_material", description=COURSE_TOOL_SPECS[
        "search_course_material"
    ]["description"])
    def search_course_material_tool(question: str, top_k: int = 5) -> str:
        return _call("search_course_material", {"question": question, "top_k": top_k})

    @server.tool(name="locate_video", description=COURSE_TOOL_SPECS[
        "locate_video"
    ]["description"])
    def locate_video_tool(question: str, top_k: int = 5) -> str:
        return _call("locate_video", {"question": question, "top_k": top_k})

    @server.tool(name="get_course_info", description=COURSE_TOOL_SPECS[
        "get_course_info"
    ]["description"])
    def get_course_info_tool() -> str:
        return _call("get_course_info", {})

    @server.tool(name="list_courses", description=COURSE_TOOL_SPECS[
        "list_courses"
    ]["description"])
    def list_courses_tool(limit: int = 10) -> str:
        return _call("list_courses", {"limit": limit})

    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description="StudyLens 课程资料 MCP Server（只读）")
    parser.add_argument("--course-id", required=True, help="服务端绑定的课程 ID")
    parser.add_argument(
        "--transport",
        default="stdio",
        choices=["stdio", "sse"],
        help="传输方式，默认 stdio（本地子进程）",
    )
    args = parser.parse_args(argv)

    try:
        server = build_server(args.course_id)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    server.run(transport=args.transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
