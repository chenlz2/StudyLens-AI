"""
课程问答 API 路由（V1 与 V2 合并）

- V1 `/api/qa/ask`：返回 sources（候选参考资料），保持原有 URL 与响应格式；
- V2 `/api/v2/qa/answer`：返回 evidence（候选证据）与 citations（有效引用）。

两个入口共用同一套异常映射，业务逻辑分别复用 rag.qa 的两个函数，
避免此前两个文件各写一份 400/503 处理。
"""
import logging
from typing import Any, Callable

from fastapi import APIRouter, HTTPException

from studylens.api.schemas import (
    QAAnswerRequest,
    QAAnswerResponse,
    QARequest,
    QAResponse,
)
from studylens.rag.qa import answer_question, answer_with_citations

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/qa", tags=["qa"])
v2_router = APIRouter(prefix="/api/v2/qa", tags=["qa-v2"])


def _call(call: Callable[[], Any], log_message: str):
    """统一异常边界：业务参数 400，其他异常 503，且不泄露内部信息"""

    try:
        return call()
    except ValueError as exc:
        # 业务参数问题返回 400，提示不包含密钥或内部堆栈
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception:
        # 模型服务、数据库连接等异常统一返回 503
        logger.exception(log_message)
        raise HTTPException(
            status_code=503,
            detail="问答服务暂时不可用，请稍后重试",
        )


@router.post("/ask", response_model=QAResponse, summary="课程问答")
def ask(request: QARequest):
    """
    课程问答接口（V1）。

    使用普通 def 路由：answer_question 是同步阻塞调用，
    FastAPI 会把它放到线程池执行，避免阻塞异步事件循环。
    """

    return _call(
        lambda: answer_question(
            request.question,
            request.course_id,
            top_k=request.top_k,
        ),
        "V1 课程问答调用失败",
    )


@v2_router.post(
    "/answer",
    response_model=QAAnswerResponse,
    summary="课程问答（证据与引用）",
)
def answer(request: QAAnswerRequest):
    """
    带证据与引用的课程问答（V2）。

    请求可显式指定 mode（默认取配置项，当前为 dense）；
    响应区分候选证据与有效引用。
    """

    return _call(
        lambda: answer_with_citations(
            request.question,
            request.course_id,
            top_k=request.top_k,
            mode=request.mode,
        ),
        "V2 课程问答调用失败",
    )
