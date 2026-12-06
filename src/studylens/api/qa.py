"""
课程问答 API 路由

只做参数接收、异常边界处理与响应返回，
RAG 逻辑完全复用 studylens.rag.qa.answer_question。
"""
import logging

from fastapi import APIRouter, HTTPException

from studylens.api.schemas import QARequest, QAResponse
from studylens.rag.qa import answer_question

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/qa", tags=["qa"])


@router.post("/ask", response_model=QAResponse, summary="课程问答")
def ask(request: QARequest):
    """
    课程问答接口。

    使用普通 def 路由：answer_question 是同步阻塞调用，
    FastAPI 会把它放到线程池执行，避免阻塞异步事件循环。
    """

    try:
        return answer_question(
            request.question,
            request.course_id,
            top_k=request.top_k,
        )

    except ValueError as exc:
        # 业务参数问题，返回 400；这些提示不包含密钥或内部堆栈
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    except Exception:
        # 模型服务、数据库连接等异常统一返回 503，
        # 详细堆栈只写入服务端日志，不暴露给客户端
        logger.exception("课程问答调用失败")
        raise HTTPException(
            status_code=503,
            detail="问答服务暂时不可用，请稍后重试",
        )
