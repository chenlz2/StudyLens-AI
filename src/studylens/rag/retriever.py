"""
课程检索（Retriever）模块

只负责“问题 → 向量 → 限定课程检索 → 统一结果结构”，
不生成 LLM 回答。

支持四种检索模式：
- dense：原有语义检索（默认，行为与之前完全一致）；
- bm25：Milvus 原生 BM25 关键词检索；
- hybrid：Dense + BM25 + RRFRanker 融合检索；
- hybrid_rerank：RRF 候选再交给 Rerank 模型二次排序。
默认模式仍是 dense，混合/重排模式待验收通过后再切换。
"""
from time import perf_counter

from studylens.rag.embedding import embed_query, search_vectors
from studylens.rag.hybrid_retriever import (
    DEFAULT_CANDIDATES,
    DEFAULT_RRF_K,
    VALID_MODES,
    retrieve_hybrid,
    retrieve_hybrid_rerank,
)
from studylens.rag.vector_store import build_course_filter, connect_milvus


def retrieve(
    question,
    course_id,
    top_k=5,
    mode="dense",
    candidates=DEFAULT_CANDIDATES,
    rrf_k=DEFAULT_RRF_K,
    stats=None,
):
    """
    在指定课程内检索与问题最相关的课程片段。

    Args:
        question: 用户问题
        course_id: 课程唯一标识，只在该课程范围内检索
        top_k: 返回的最相关结果数量
        mode: 检索模式，dense / bm25 / hybrid / hybrid_rerank，默认 dense
        candidates: hybrid 与 hybrid_rerank 模式下每一路的候选数量
        rrf_k: hybrid 与 hybrid_rerank 模式下 RRF 的平滑参数，默认 60
        stats: 可选 dict，回填耗时与 API 调用次数（评估模块使用）

    Returns:
        list[dict]，每条包含：
            id、text、score、course_id、source、start_time、end_time
        bm25 / hybrid 模式额外带 score_type、dense_score、bm25_score、rrf_score
    """

    # ① 校验用户问题
    if not isinstance(question, str) or not question.strip():
        raise ValueError("用户问题不能为空")

    # ② 复用统一的课程 ID 校验规则：空值、非法字符、通配符都会被拒绝
    build_course_filter(course_id)

    # ③ 校验 top_k
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k 必须是大于 0 的整数")

    # ④ 校验检索模式
    if mode not in VALID_MODES:
        raise ValueError(f"不支持的检索模式：{mode!r}，可选 {VALID_MODES}")

    # ⑤ 非 dense 模式交给混合检索模块，dense 保持原有逻辑不变
    if mode == "hybrid_rerank":
        # RRF 候选 → Rerank 二次排序；stats 用于评估模块记录耗时与调用次数
        return retrieve_hybrid_rerank(
            question,
            course_id,
            top_k=top_k,
            candidates=candidates,
            rrf_k=rrf_k,
            stats=stats,
        )

    if mode != "dense":
        return retrieve_hybrid(
            question,
            course_id,
            top_k=top_k,
            mode=mode,
            candidates=candidates,
            rrf_k=rrf_k,
            stats=stats,
        )

    # ⑥ 调用已有函数，把问题转换为向量
    started = perf_counter()
    query_vector = embed_query(question)

    # ⑦ 连接 Milvus，并确保无论如何都关闭连接
    client = connect_milvus()
    try:
        # ⑧ 复用已有向量搜索，限定指定课程
        raw_results = search_vectors(
            client,
            query_vector,
            limit=top_k,
            course_id=course_id,
        )

        # ⑨ 整理 Milvus 原始结果
        results = _normalize_results(raw_results)

    finally:
        client.close()

    # ⑩ 回填评估所需的耗时与 API 调用信息
    if stats is not None:
        stats["embedding_calls"] = 1
        stats["rerank_calls"] = 0
        stats["recall_ms"] = round((perf_counter() - started) * 1000, 2)
        stats["rerank_ms"] = 0.0

    return results


def _normalize_results(raw_results):
    """
    把 Milvus 的原始检索结果整理成统一列表结构。

    Milvus 返回形如 [[{id, distance, entity:{...}}, ...]]，
    这里兼容部分版本直接平铺字段的情况。
    """

    if not raw_results:
        return []

    # MilvusClient.search 返回二维列表，第一维对应查询向量
    hits = raw_results[0] if raw_results else []

    records = []
    for hit in hits:
        # entity 不存在时退化为从 hit 本身取字段
        entity = hit.get("entity") or hit

        records.append({
            "id": hit.get("id", entity.get("id")),
            "text": entity.get("text"),
            "score": hit.get("distance"),
            "course_id": entity.get("course_id"),
            "source": entity.get("source"),
            "start_time": entity.get("start_time"),
            "end_time": entity.get("end_time"),
        })

    return records
