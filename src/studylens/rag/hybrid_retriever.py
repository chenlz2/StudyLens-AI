"""
混合检索：dense / bm25 / hybrid / hybrid_rerank

分工：
- dense：原有语义检索，走旧 Collection，与 baseline 保持一致（实际逻辑仍在 retriever.py）；
- bm25：Milvus 原生全文检索，只查新 Collection，不需要调用 Embedding；
- hybrid：Dense + BM25 各取若干候选，用 RRFRanker 融合后返回 Top-K；
- hybrid_rerank：RRF 融合后的 Top-N 候选再交给 Rerank 模型二次排序。

分数语义（不要混为一谈）：
- score_type=cosine → 余弦相似度（越大越相似，[-1, 1]）
- score_type=bm25   → BM25 关键词得分（越大越相关，无固定上界）
- score_type=rrf    → RRF 融合分（只表示排序融合结果，不是概率/准确率）
- rerank_score      → Rerank 模型给出的相对相关性（仅在本次请求内可比）
"""
from time import perf_counter

from pymilvus import AnnSearchRequest, RRFRanker

from studylens.rag.embedding import embed_query
from studylens.rag.hybrid_store import HYBRID_COLLECTION_NAME, SPARSE_FIELD_NAME
from studylens.rag.multimodal_store import DATA_SOURCE_ASR, resolve_data_source
from studylens.rag.reranker import rerank_documents
from studylens.rag.vector_store import (
    build_course_filter,
    connect_milvus,
    normalize_search_hits,
)

# 支持的检索模式
VALID_MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")

# 每一路检索的候选数量（融合前）
DEFAULT_CANDIDATES = 10

# RRF 平滑参数，官方默认 60
DEFAULT_RRF_K = 60

# 检索结果需要返回的字段
_OUTPUT_FIELDS = [
    "text",
    "course_id",
    "source",
    "start_time",
    "end_time",
]


def _is_positive_int(value):
    """判断是否是大于 0 的整数（排除 bool）"""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _validate(question, course_id, top_k, mode, candidates, rrf_k):
    """统一入参校验，全部在连接数据库之前完成。"""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("用户问题不能为空")

    # 复用统一的课程过滤构造器：空值、非法字符、通配符都会被拒绝
    build_course_filter(course_id)

    if not _is_positive_int(top_k):
        raise ValueError("top_k 必须是大于 0 的整数")

    if mode not in VALID_MODES:
        raise ValueError(f"不支持的检索模式：{mode!r}，可选 {VALID_MODES}")

    if not _is_positive_int(candidates):
        raise ValueError("candidates 必须是大于 0 的整数")

    if not _is_positive_int(rrf_k):
        raise ValueError("rrf_k 必须是大于 0 的整数")


def _normalize_hits(raw_results, mode):
    """
    按检索模式确定分数量纲，再交给 vector_store 的统一归一化函数。

    字段与 dense 保持兼容（id/text/score/course_id/source/start_time/end_time），
    另外补充分数类型字段，避免把不同量纲的分数混着解读。
    """
    if mode == "hybrid":
        score_type = "rrf"
    elif mode == "bm25":
        score_type = "bm25"
    else:
        score_type = "cosine"

    return normalize_search_hits(raw_results, score_type=score_type)


def _hybrid_search(
    client, dense_vector, question, expr, route_limit, limit, rrf_k=DEFAULT_RRF_K,
    collection_name=HYBRID_COLLECTION_NAME, output_fields=None,
):
    """
    执行 Dense + BM25 两路检索并做 RRF 融合（供 hybrid 与 hybrid_rerank 共用）。

    route_limit: 每一路检索的候选数量
    limit: hybrid_search 最终返回条数
    collection_name / output_fields: 参数化集合配置，多模态集合复用同一实现
    """
    requests = [
        AnnSearchRequest(
            data=[dense_vector],
            anns_field="vector",
            param={"metric_type": "COSINE"},
            limit=route_limit,
            expr=expr,
        ),
        AnnSearchRequest(
            data=[question],
            anns_field=SPARSE_FIELD_NAME,
            param={"metric_type": "BM25"},
            limit=route_limit,
            expr=expr,
        ),
    ]

    return client.hybrid_search(
        collection_name=collection_name,
        reqs=requests,
        ranker=RRFRanker(rrf_k),
        limit=limit,
        output_fields=list(output_fields or _OUTPUT_FIELDS),
    )


def retrieve_hybrid(
    question,
    course_id,
    top_k=5,
    mode="hybrid",
    candidates=DEFAULT_CANDIDATES,
    rrf_k=DEFAULT_RRF_K,
    stats=None,
    target=None,
    query_vector=None,
):
    """
    在指定课程内执行 bm25 或 hybrid 检索。

    Args:
        question: 用户问题
        course_id: 课程唯一标识，两路检索都会带上该过滤条件
        top_k: 最终返回条数
        mode: "bm25" 或 "hybrid"（dense / hybrid_rerank 请走 retriever.retrieve）
        candidates: 每一路检索的候选数量
        rrf_k: RRFRanker 的平滑参数，默认 60
        stats: 可选 dict，用于回填 API 调用次数与耗时（评估模块使用）
        target: 可选 RetrievalTarget，默认 ASR 数据来源（保持原行为）
        query_vector: 可选，已计算好的问题向量；评估时复用同一向量，避免重复 Embedding

    Returns:
        list[dict]：统一检索结果结构，带 score_type 区分分数含义
    """
    _validate(question, course_id, top_k, mode, candidates, rrf_k)

    if mode not in ("bm25", "hybrid"):
        raise ValueError(f"retrieve_hybrid 不处理 {mode!r} 模式")

    target = target or resolve_data_source(DATA_SOURCE_ASR)
    started = perf_counter()

    # 课程过滤表达式由统一函数生成，两路检索共用
    expr = build_course_filter(course_id)

    # hybrid 需要把问题转成 Dense 向量；bm25 不需要 Embedding
    dense_vector = None
    if mode == "hybrid":
        dense_vector = query_vector or embed_query(question)

    client = connect_milvus()
    try:
        if mode == "bm25":
            # 原生全文检索：直接传原始文本，Milvus 用同一个 analyzer 生成查询稀疏向量
            raw_results = client.search(
                collection_name=target.hybrid_collection,
                data=[question],
                anns_field=SPARSE_FIELD_NAME,
                search_params={"metric_type": "BM25"},
                limit=top_k,
                output_fields=list(target.output_fields),
                filter=expr,
            )
        else:
            raw_results = _hybrid_search(
                client, dense_vector, question, expr,
                route_limit=candidates, limit=top_k, rrf_k=rrf_k,
                collection_name=target.hybrid_collection,
                output_fields=target.output_fields,
            )

        results = _normalize_hits(raw_results, mode)

    finally:
        client.close()

    if stats is not None:
        stats["embedding_calls"] = 1 if mode == "hybrid" else 0
        stats["rerank_calls"] = 0
        stats["recall_ms"] = round((perf_counter() - started) * 1000, 2)
        stats["rerank_ms"] = 0.0

    return results


def retrieve_hybrid_rerank(
    question,
    course_id,
    top_k=5,
    candidates=DEFAULT_CANDIDATES,
    rrf_k=DEFAULT_RRF_K,
    stats=None,
    target=None,
    query_vector=None,
):
    """
    hybrid_rerank：Dense + BM25 → RRF 融合取 candidates 条 → Rerank → top_k。

    Args:
        candidates: RRF 融合后送入 Rerank 的候选数量（可配置）
        top_k: Rerank 之后最终返回条数（可配置）
        stats: 可选 dict，回填 embedding_calls / rerank_calls / recall_ms / rerank_ms
        target: 可选 RetrievalTarget，默认 ASR 数据来源（保持原行为）
        query_vector: 可选，已计算好的问题向量；评估时复用同一向量
    """
    _validate(question, course_id, top_k, "hybrid_rerank", candidates, rrf_k)

    target = target or resolve_data_source(DATA_SOURCE_ASR)

    expr = build_course_filter(course_id)
    started = perf_counter()

    # ① 问题向量化（本流程唯一一次 Embedding；传入已缓存的向量则不再调用）
    dense_vector = query_vector or embed_query(question)

    # ② 两路检索 + RRF，先拿 candidates 条候选
    client = connect_milvus()
    try:
        raw_results = _hybrid_search(
            client, dense_vector, question, expr,
            route_limit=candidates, limit=candidates, rrf_k=rrf_k,
            collection_name=target.hybrid_collection,
            output_fields=target.output_fields,
        )
        candidate_docs = _normalize_hits(raw_results, "hybrid")
    finally:
        client.close()

    recall_ms = round((perf_counter() - started) * 1000, 2)

    # ③ Rerank 二次排序，只保留 top_k；course_id 用于防止跨课程混入
    rerank_started = perf_counter()
    reranked = rerank_documents(
        question,
        candidate_docs,
        top_n=top_k,
        course_id=course_id,
    )
    rerank_ms = round((perf_counter() - rerank_started) * 1000, 2)

    if stats is not None:
        stats["embedding_calls"] = 1
        stats["rerank_calls"] = 1
        stats["recall_ms"] = recall_ms
        stats["rerank_ms"] = rerank_ms
        # 记录 RRF 候选主键，评估时用于区分“候选召回不足”与“排序不佳”
        stats["candidate_ids"] = [
            str(doc.get("id")) for doc in candidate_docs
            if doc.get("id") is not None
        ]

    return reranked
