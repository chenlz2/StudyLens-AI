"""
MCP 工具目录与参数校验（不依赖 mcp SDK）

为什么单独一层：
- 没有安装 mcp 时，参数校验、课程绑定、只读限制仍然可以离线测试；
- Server 端只做协议转换，调用的是 studylens.agent.tools 里已有的业务函数，
  不复制任何检索 / 数据库 / 向量化实现；
- 课程 ID 由服务端启动参数固定，客户端无法通过参数改课程范围。
"""
import logging

from studylens.agent.tools import (
    MAX_COURSE_LIST,
    MAX_TOOL_TOP_K,
    get_course_info,
    list_courses,
    locate_video,
    search_course_material,
)

logger = logging.getLogger(__name__)

# 只读工具白名单：MCP Server 只注册这些名字
COURSE_TOOL_SPECS = {
    "search_course_material": {
        "description": "在当前课程资料中检索与问题最相关的课程片段，返回证据（含来源与起止时间）。",
        "arguments": {"question": "str", "top_k": "int"},
        "required": ["question"],
    },
    "locate_video": {
        "description": "定位课程视频中与问题相关的时间段，返回来源文件与起止秒数。",
        "arguments": {"question": "str", "top_k": "int"},
        "required": ["question"],
    },
    "get_course_info": {
        "description": "查询当前课程的元信息：名称、处理状态、片段数量、视频时长。",
        "arguments": {},
        "required": [],
    },
    "list_courses": {
        "description": "列出最近处理的课程，仅返回课程 ID、名称与状态等元信息。",
        "arguments": {"limit": "int"},
        "required": [],
    },
}

# 明确不暴露的高权限能力，供测试断言
FORBIDDEN_TOOL_NAMES = frozenset({
    "execute_sql", "run_shell", "read_file", "write_file", "delete_file",
    "update_database", "execute", "python",
})

# 白名单顺序列表（Server 注册顺序与此一致）
COURSE_TOOL_NAMES = tuple(COURSE_TOOL_SPECS)

MAX_QUESTION_CHARS = 500


class ToolArgumentError(ValueError):
    """MCP 工具参数非法"""


def _as_int(value, name, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ToolArgumentError(f"{name} 必须是整数")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ToolArgumentError(f"{name} 必须是整数") from exc

    if number < minimum or number > maximum:
        raise ToolArgumentError(f"{name} 必须在 {minimum}-{maximum} 之间")
    return number


def validate_arguments(tool_name, arguments):
    """
    校验客户端参数：多余参数（例如 course_id）直接拒绝，避免越权。

    Returns:
        dict：清洗后的参数
    """

    spec = COURSE_TOOL_SPECS.get(tool_name)
    if spec is None:
        raise ToolArgumentError(f"不支持的工具：{tool_name}")

    arguments = dict(arguments or {})
    unknown = set(arguments) - set(spec["arguments"])
    if unknown:
        raise ToolArgumentError(
            f"不支持的参数：{', '.join(sorted(unknown))}（课程范围由服务端固定）"
        )

    missing = [name for name in spec["required"] if not arguments.get(name)]
    if missing:
        raise ToolArgumentError(f"缺少必填参数：{', '.join(missing)}")

    cleaned = {}
    for name, value in arguments.items():
        if spec["arguments"][name] != "int":
            text = str(value).strip()
            if not text:
                raise ToolArgumentError(f"{name} 不能为空")
            if len(text) > MAX_QUESTION_CHARS:
                raise ToolArgumentError(f"{name} 超过 {MAX_QUESTION_CHARS} 字符")
            cleaned[name] = text
            continue

        if name == "top_k":
            cleaned[name] = _as_int(value, name, 1, MAX_TOOL_TOP_K)
        else:
            cleaned[name] = _as_int(value, name, 1, MAX_COURSE_LIST)

    return cleaned


def call_course_tool(
    tool_name,
    arguments=None,
    course_id=None,
    service=None,
    session_factory=None,
):
    """
    执行一个只读课程工具（MCP Server 的唯一入口）。

    Returns:
        dict：与现有业务函数一致的返回结构，另外带 tool 字段
    """

    if not course_id:
        raise ToolArgumentError("服务端未绑定课程，拒绝调用")

    cleaned = validate_arguments(tool_name, arguments)

    try:
        if tool_name == "search_course_material":
            payload = search_course_material(
                cleaned["question"],
                course_id,
                top_k=cleaned.get("top_k", 5),
                service=service,
            )
        elif tool_name == "locate_video":
            payload = locate_video(
                cleaned["question"],
                course_id,
                top_k=cleaned.get("top_k", 5),
                service=service,
            )
        elif tool_name == "get_course_info":
            payload = get_course_info(course_id, session_factory=session_factory)
        else:
            payload = list_courses(
                limit=cleaned.get("limit", 10),
                session_factory=session_factory,
            )
    except Exception as exc:
        # 真实异常（可能含连接串、密码、本地路径）只写服务端日志，不回传给客户端
        logger.exception("MCP 工具执行失败：%s", tool_name)
        return {
            "tool": tool_name,
            "ok": False,
            "error": f"{type(exc).__name__}: 内部错误，请查看服务端日志",
        }

    return {"tool": tool_name, **payload}
