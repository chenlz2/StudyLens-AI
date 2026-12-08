"""
Agent 工具层（只读）

设计原则：
- 业务实现是普通 Python 函数，可直接被 MCP Server / DeepAgents 复用；
- LangChain 工具只是薄包装，模型只能调用、不能改写课程范围；
- 课程范围由服务端在构建工具时绑定，工具参数里没有 course_id，
  因此模型无法通过参数扩大可访问的数据范围；
- 所有工具只读，不写数据库、不删除数据、不触发视频处理。
"""
import json

from langchain_core.tools import tool
from sqlalchemy import select

from studylens.agent.state import evidence_to_dict
from studylens.db.models import Course
from studylens.db.session import SessionLocal
from studylens.rag.multimodal_store import (
    STATUS_COURSE_NOT_INDEXED,
    STATUS_INDEX_UNAVAILABLE,
    STATUS_OK,
)
from studylens.rag.retrieval_service import RetrievalService

# 单个工具一次最多返回的证据条数，避免把整门课程塞进上下文
MAX_TOOL_TOP_K = 8

# 课程列表单次最多返回条数
MAX_COURSE_LIST = 20

# 检索不可用时的明确提示：不静默回退到 ASR 集合
STATUS_MESSAGES = {
    STATUS_INDEX_UNAVAILABLE: (
        "多模态索引不存在，无法使用 data_source=multimodal 检索；"
        "请改回 asr 或先建立多模态索引"
    ),
    STATUS_COURSE_NOT_INDEXED: "该课程还没有多模态索引，无法使用 data_source=multimodal 检索",
}


def _to_json(payload):
    """工具统一返回 JSON 字符串，便于模型阅读与后续解析"""

    return json.dumps(payload, ensure_ascii=False)


def search_course_material(
    question,
    course_id,
    top_k=5,
    mode=None,
    data_source=None,
    service=None,
):
    """
    在指定课程内检索课程片段（复用统一检索服务）。

    mode 与 data_source 是两个独立维度：
    - mode：dense / bm25 / hybrid / hybrid_rerank；
    - data_source：asr（默认）/ multimodal（ASR+OCR 集合）。

    多模态索引不可用时返回 ok=False + status，明确报告而不是静默回退。

    Returns:
        dict: ok、course_id、retrieval_mode、data_source、status、evidence
    """

    result = (service or RetrievalService()).search(
        question,
        course_id,
        top_k=top_k,
        mode=mode,
        data_source=data_source,
    )

    payload = {
        "ok": result.status == STATUS_OK,
        "course_id": result.course_id,
        "retrieval_mode": result.retrieval_mode,
        "data_source": result.data_source,
        "status": result.status,
        "evidence": [evidence_to_dict(item) for item in result.evidence],
    }

    if result.status != STATUS_OK:
        payload["error"] = STATUS_MESSAGES.get(
            result.status,
            f"检索不可用：{result.status}",
        )

    return payload


def locate_video(question, course_id, top_k=5, mode=None, data_source=None, service=None):
    """
    定位课程视频中与问题相关的时间段。

    Returns:
        dict: ok、course_id、locations（来源 + 起止时间 + 证据编号）
    """

    payload = search_course_material(
        question,
        course_id,
        top_k=top_k,
        mode=mode,
        data_source=data_source,
        service=service,
    )

    locations = [
        {
            "rank": item["rank"],
            "chunk_id": item["chunk_id"],
            "source": item["source"],
            "start_time": item["start_time"],
            "end_time": item["end_time"],
        }
        for item in payload["evidence"]
    ]

    result = {
        "ok": payload["ok"],
        "course_id": course_id,
        "retrieval_mode": payload["retrieval_mode"],
        "data_source": payload["data_source"],
        "status": payload["status"],
        "locations": locations,
        "evidence": payload["evidence"],
    }
    if "error" in payload:
        result["error"] = payload["error"]

    return result


def get_course_info(course_id, session_factory=None):
    """
    查询课程元信息（只读）。

    Raises:
        ValueError: 课程不存在
    """

    factory = session_factory or SessionLocal
    session = factory()
    try:
        course = session.scalar(
            select(Course).where(Course.course_id == course_id)
        )
        if course is None:
            raise ValueError(f"课程不存在：{course_id}")

        return {
            "ok": True,
            "course_id": course.course_id,
            "name": course.name,
            "status": course.status,
            "chunk_count": course.chunk_count,
            "video_duration": course.video_duration,
        }
    finally:
        session.close()


def list_courses(limit=10, session_factory=None):
    """
    查询课程列表（只读，只返回元信息，不含视频路径）。

    Returns:
        dict: ok、count、courses
    """

    safe_limit = max(1, min(int(limit), MAX_COURSE_LIST))
    factory = session_factory or SessionLocal
    session = factory()
    try:
        rows = session.scalars(
            select(Course)
            .order_by(Course.created_at.desc())
            .limit(safe_limit)
        ).all()

        return {
            "ok": True,
            "count": len(rows),
            "courses": [
                {
                    "course_id": row.course_id,
                    "name": row.name,
                    "status": row.status,
                    "chunk_count": row.chunk_count,
                }
                for row in rows
            ],
        }
    finally:
        session.close()


def _emit(on_event, phase, tool_name, payload=None):
    """
    在工具真正执行的时刻上报事件。

    事件直接写入 Executor 提供的列表，因此即使 agent.invoke 后续抛异常，
    已经发生的调用、成功、失败也不会丢失。
    """

    if on_event is None:
        return
    try:
        on_event({
            "phase": phase,
            "tool": tool_name,
            "payload": payload or {},
        })
    except Exception:
        # 观测失败不能影响业务工具本身
        pass


def _run_tool(
    tool_name,
    on_event,
    event_payload,
    func,
    *args,
    budget=None,
    collector=None,
    **kwargs,
):
    """
    执行工具并上报 start / blocked / success / failure 事件。

    - budget：在真正执行之前申请预算，超出上限或超时直接返回结构化错误，
      不会触达 RetrievalService / Milvus；
    - collector：把本次检索到的证据并入全流程统一编号，
      使多轮工具调用的证据编号稳定可引用（DeepAgents 主/子智能体共用）。
    """

    if budget is not None:
        reason = budget.acquire()
        if reason is not None:
            _emit(on_event, "blocked", tool_name, {"reason": reason})
            return _to_json({
                "ok": False,
                "status": reason,
                "error": f"工具调用被预算拦截：{reason}",
            })

    _emit(on_event, "start", tool_name, event_payload)
    try:
        payload = func(*args, **kwargs)
    except Exception as exc:
        _emit(on_event, "failure", tool_name, {
            "error": f"{type(exc).__name__}: {exc}",
        })
        return _to_json({
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        })

    if collector is not None and isinstance(payload, dict) and payload.get("evidence"):
        payload["evidence"] = collector.register(payload["evidence"])

    _emit(on_event, "success", tool_name, {})
    return _to_json(payload)


def build_course_tools(
    course_id,
    service=None,
    session_factory=None,
    mode=None,
    data_source=None,
    budget=None,
    collector=None,
    on_event=None,
):
    """
    为单个课程构建只读工具集。

    course_id、mode、data_source 在构建时固定，工具参数中不暴露：
    - 模型无法跨课程检索或扩大访问范围；
    - 内部检索与 supplement 使用同一个检索模式，避免 agent 内部悄悄退回 dense；
    - 数据来源（asr / multimodal）同样由服务端决定，模型不能自行切换。

    budget / collector 用于跨主 Agent 与 SubAgent 共享调用预算与证据账本。
    on_event 用于在执行瞬间记录工具事件，供预算统计与验收观测。
    """

    @tool("search_course_material")
    def search_tool(question: str, top_k: int = 5) -> str:
        """在指定课程的视频资料中检索与问题最相关的课程片段。

        Args:
            question: 检索问题，应具体描述要查的知识点
            top_k: 返回片段数量，1-8
        """

        return _run_tool(
            "search_course_material",
            on_event,
            {"question": question, "top_k": top_k},
            search_course_material,
            question,
            course_id,
            top_k=max(1, min(int(top_k), MAX_TOOL_TOP_K)),
            mode=mode,
            data_source=data_source,
            service=service,
            budget=budget,
            collector=collector,
        )

    @tool("get_course_info")
    def course_info_tool() -> str:
        """查询当前课程的元信息：名称、处理状态、片段数量、视频时长。"""

        return _run_tool(
            "get_course_info",
            on_event,
            {},
            get_course_info,
            course_id,
            session_factory=session_factory,
            budget=budget,
        )

    @tool("list_courses")
    def list_courses_tool(limit: int = 10) -> str:
        """列出最近处理的课程，仅返回课程 ID、名称与状态等元信息。

        Args:
            limit: 返回课程数量，1-20
        """

        return _run_tool(
            "list_courses",
            on_event,
            {"limit": limit},
            list_courses,
            limit=limit,
            session_factory=session_factory,
            budget=budget,
        )

    @tool("locate_video")
    def locate_tool(question: str, top_k: int = 5) -> str:
        """定位课程视频中与问题相关的时间段，返回来源文件与起止秒数。

        Args:
            question: 需要定位的知识点描述
            top_k: 返回时间段数量，1-8
        """

        return _run_tool(
            "locate_video",
            on_event,
            {"question": question, "top_k": top_k},
            locate_video,
            question,
            course_id,
            top_k=max(1, min(int(top_k), MAX_TOOL_TOP_K)),
            mode=mode,
            data_source=data_source,
            service=service,
            budget=budget,
            collector=collector,
        )

    return [search_tool, course_info_tool, list_courses_tool, locate_tool]
