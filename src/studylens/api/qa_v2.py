"""
课程问答 V2 API

在 V1 基础上显式区分「检索候选证据」与「答案有效引用」，
业务逻辑全部复用 studylens.rag.qa.answer_with_citations。

与 V1 的差异：
- 请求可显式指定 mode（默认仍取配置项，当前为 dense）；
- 响应返回 evidence / citations / citation_status / retrieval，
  不再使用含义模糊的 sources。
"""
import logging

from fastapi import APIRouter, HTTPException

from studylens.api.schemas import QAAnswerRequest, QAAnswerResponse
from studylens.rag.qa import answer_with_citations

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2/qa", tags=["qa-v2"])


@router.post(
    "/answer",
    response_model=QAAnswerResponse,
    summary="课程问答（证据与引用）",
)
def answer(request: QAAnswerRequest):
    """
    带证据与引用的课程问答。

    与 V1 一样使用普通 def 路由：检索与生成都是同步阻塞调用，
    FastAPI 会放到线程池执行，避免阻塞事件循环。
    """

    try:
        return answer_with_citations(
            request.question,
            request.course_id,
            top_k=request.top_k,
            mode=request.mode,
        )

    except ValueError as exc:
        # 业务参数问题返回 400，提示不包含密钥或内部堆栈
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    except Exception:
        # 模型服务、数据库连接等异常统一返回 503
        logger.exception("V2 课程问答调用失败")
        raise HTTPException(
            status_code=503,
            detail="问答服务暂时不可用，请稍后重试",
        )
