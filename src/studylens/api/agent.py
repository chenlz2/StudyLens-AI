"""
Agent 学习任务 API

只做 HTTP 边界处理：
- 参数校验交给 AgentRunRequest；
- 业务编排、工具调用、证据验证、引用审计全部在 studylens.agent 中；
- 执行错误记录在响应的 errors 字段，只有基础设施异常才返回 503。

与 V1/V2 问答接口并存，不改变原有行为。
"""
import logging

from fastapi import APIRouter, HTTPException

from studylens.agent.deep_agent import DeepAgentsUnavailable, run_deep_task
from studylens.agent.graph import run_agent_task
from studylens.agent.skills import SkillError, apply_skill, list_skills, resolve_skill
from studylens.api.schemas import (
    AgentRunRequest,
    AgentRunResponse,
    DeepAgentRunRequest,
    DeepAgentRunResponse,
    SkillInfo,
)
from studylens.settings import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2/agent", tags=["agent"])


@router.get(
    "/skills",
    response_model=list[SkillInfo],
    summary="可加载的学习技能列表（course-summary / interview-preparation / quiz-generation）",
)
def get_skills():
    """列出 skills/ 目录下可用的学习技能"""

    return [SkillInfo(**item.as_dict()) for item in list_skills()]


@router.post(
    "/run",
    response_model=AgentRunResponse,
    summary="课程学习任务 Agent（规划 + 工具 + 证据验证）",
)
def run(request: AgentRunRequest):
    """
    执行一次复杂学习任务。

    使用普通 def 路由：Agent 执行是同步阻塞调用，
    FastAPI 会放到线程池，避免阻塞事件循环。

    指定 skill 时，会把该技能的步骤与证据约束拼到任务前面；
    不指定时行为与原来完全一致。
    """

    try:
        skill = resolve_skill(request.skill, request.task) if request.skill else None
    except SkillError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    task = apply_skill(skill, request.task) if skill is not None else request.task

    try:
        thread_id, state = run_agent_task(
            task,
            request.course_id,
            mode=request.mode,
            thread_id=request.thread_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        # 图构建、Checkpointer 等基础设施异常
        logger.exception("Agent 任务执行失败")
        raise HTTPException(
            status_code=503,
            detail="Agent 服务暂时不可用，请稍后重试",
        )

    return AgentRunResponse(
        thread_id=thread_id,
        task=request.task,
        course_id=state.get("course_id", request.course_id),
        retrieval_mode=state.get("mode") or settings.rag_retrieval_mode,
        answer=state.get("answer") or "",
        citation_status=state.get("citation_status") or "insufficient",
        status=state.get("status") or "completed",
        evidence=state.get("evidence") or [],
        citations=state.get("citations") or [],
        plan=state.get("plan") or [],
        queries=state.get("queries") or [],
        verification=state.get("verification") or {},
        retries=state.get("retries", 0),
        tool_calls=state.get("tool_calls", 0),
        tool_executions=state.get("tool_executions", 0),
        tool_failures=state.get("tool_failures", 0),
        tool_blocked=state.get("tool_blocked", 0),
        errors=state.get("errors") or [],
        finished=state.get("finished", False),
        skill=skill.name if skill is not None else None,
    )


@router.post(
    "/deep",
    response_model=DeepAgentRunResponse,
    summary="DeepAgents 复杂学习任务（实验性，规划 + 资料研究子智能体 + 证据审计）",
)
def run_deep(request: DeepAgentRunRequest):
    """
    执行一次 DeepAgents 复杂学习任务（实验性，未接入默认业务流程）。

    与 /run（LangGraph 基线）并存：
    - /run 保留原有规划-检索-验证-生成流程；
    - /deep 使用官方 create_deep_agent，由框架负责规划、子智能体调度与上下文管理；
    - /deep 两轮真实验收均未产出带引用的完整学习报告，仅作实验性能力保留。
    """

    try:
        result = run_deep_task(
            request.task,
            request.course_id,
            mode=request.mode,
            data_source=request.data_source,
        )
    except DeepAgentsUnavailable as exc:
        # 依赖缺失属于部署问题，单独提示，不与业务错误混在一起
        logger.warning("DeepAgents 依赖不可用：%s", exc)
        raise HTTPException(
            status_code=503,
            detail="DeepAgents 运行环境未安装，暂不可用",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        logger.exception("DeepAgents 任务执行失败")
        raise HTTPException(
            status_code=503,
            detail="DeepAgents 服务暂时不可用，请稍后重试",
        )

    return DeepAgentRunResponse(**result)
