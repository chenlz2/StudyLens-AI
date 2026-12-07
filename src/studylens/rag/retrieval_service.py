"""
统一检索服务（RetrievalService）

职责：
- 收敛「问题 + 课程 + 检索参数 → 结构化证据」这一入口；
- 不实现任何检索算法，四种模式全部委托给 rag.retriever.retrieve；
- 统一把结果转成 Evidence，并回填耗时与外部调用次数。

调用方：V2 问答接口，以及后续 LangGraph 节点、MCP Server / Tool。
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple

from studylens.config import RETRIEVAL_MODE
from studylens.evidence import Evidence
from studylens.rag.hybrid_retriever import DEFAULT_CANDIDATES, DEFAULT_RRF_K
from studylens.rag.retriever import retrieve


@dataclass
class RetrievalResult:
    """一次检索的完整结果：候选证据 + 可观测信息"""

    question: str
    course_id: str
    retrieval_mode: str
    evidence: Tuple[Evidence, ...] = field(default_factory=tuple)

    # 评估与排查用的耗时（毫秒）与外部 API 调用次数
    recall_ms: Optional[float] = None
    rerank_ms: Optional[float] = None
    total_ms: Optional[float] = None
    embedding_calls: int = 0
    rerank_calls: int = 0

    def to_context_records(self):
        """供 build_context 使用的纯 dict 上下文资料"""

        return [item.to_context_dict() for item in self.evidence]


class RetrievalService:
    """无状态检索服务，可直接复用或注入到其他框架节点"""

    def search(
        self,
        question,
        course_id,
        top_k=5,
        mode=None,
        candidates=DEFAULT_CANDIDATES,
        rrf_k=DEFAULT_RRF_K,
    ):
        """
        Args:
            mode: dense / bm25 / hybrid / hybrid_rerank；
                  为 None 时使用配置项 RETRIEVAL_MODE（默认 dense）。

        Returns:
            RetrievalResult，evidence 按检索顺序编号（rank 从 1 开始）。
        """

        active_mode = mode or RETRIEVAL_MODE
        stats = {}

        # 参数校验、向量化、限定课程检索、重排全部由 retriever 完成
        records = retrieve(
            question,
            course_id,
            top_k=top_k,
            mode=active_mode,
            candidates=candidates,
            rrf_k=rrf_k,
            stats=stats,
        )

        evidence = tuple(
            Evidence.from_record(record, mode=active_mode, rank=index)
            for index, record in enumerate(records, start=1)
        )

        recall_ms = stats.get("recall_ms")
        rerank_ms = stats.get("rerank_ms") or 0.0

        return RetrievalResult(
            question=question,
            course_id=course_id,
            retrieval_mode=active_mode,
            evidence=evidence,
            recall_ms=recall_ms,
            rerank_ms=rerank_ms,
            total_ms=(
                round(recall_ms + rerank_ms, 2)
                if recall_ms is not None
                else None
            ),
            embedding_calls=stats.get("embedding_calls", 0),
            rerank_calls=stats.get("rerank_calls", 0),
        )
