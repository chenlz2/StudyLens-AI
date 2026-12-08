"""
课程检索（Retriever）模块

只负责“问题 → 向量 → 限定课程检索 → 统一结果结构”，
不生成 LLM 回答。

支持四种检索模式：
- dense：原有语义检索（默认，行为与之前完全一致）；
- bm25：Milvus 原生 BM25 关键词检索；
- hybrid：Dense + BM25 + RRFRanker 融合检索；
- hybrid_rerank：RRF 候选再交给 Rerank 模型二次排序。

数据来源（data_source）与检索模式是两个独立维度：
- asr：现有 ASR 集合（默认，行为不变）；
- multimodal：ASR + OCR 独立集合，索引不存在时明确报错，不静默回落。
"""
from time import perf_counter

from studylens.rag.embedding import embed_query
from studylens.rag.hybrid_retriever import (
    DEFAULT_CANDIDATES,
    DEFAULT_RRF_K,
    VALID_MODES,
    retrieve_hybrid,
    retrieve_hybrid_rerank,
)
from studylens.rag.multimodal_store import (
    DATA_SOURCE_ASR,
    DATA_SOURCE_MULTIMODAL,
    STATUS_OK,
    MultimodalIndexUnavailable,
    multimodal_index_status,
    resolve_data_source,
)
from studylens.rag.vector_store import (
    build_course_filter,
    connect_milvus,
    normalize_search_hits,
    search_vectors,
)


def retrieve(
    question,
    course_id,
    top_k=5,
    mode="dense",
    candidates=DEFAULT_CANDIDATES,
    rrf_k=DEFAULT_RRF_K,
    stats=None,
    data_source=DATA_SOURCE_ASR,
    query_vector=None,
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
        data_source: 数据来源，asr（默认）/ multimodal；与 mode 相互独立
        query_vector: 可选，已计算好的问题向量；评估时复用同一向量，避免重复 Embedding

    Returns:
        list[dict]，每条包含：
            id、text、score、course_id、source、start_time、end_time
        multimodal 来源额外带 modalities / frame_ids / frame_timestamps 等来源字段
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

    # ⑤ 解析数据来源（非法值在这里直接拒绝，不触达任何外部服务）
    target = resolve_data_source(data_source)

    # ⑥ 多模态来源：先确认集合与课程索引存在，再做向量化，避免无效 Embedding 请求
    if target.data_source == DATA_SOURCE_MULTIMODAL:
        status = multimodal_status(course_id)
        if status != STATUS_OK:
            raise MultimodalIndexUnavailable(
                f"数据来源 multimodal 不可用（{status}）：集合 {target.hybrid_collection}；"
                "不会回落到 ASR 集合"
            )

    # ⑦ 非 dense 模式交给混合检索模块，dense 保持原有逻辑不变
    if mode == "hybrid_rerank":
        # RRF 候选 → Rerank 二次排序；stats 用于评估模块记录耗时与调用次数
        return retrieve_hybrid_rerank(
            question,
            course_id,
            top_k=top_k,
            candidates=candidates,
            rrf_k=rrf_k,
            stats=stats,
            target=target,
            query_vector=query_vector,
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
            target=target,
            query_vector=query_vector,
        )

    # ⑧ 调用已有函数，把问题转换为向量（已传入向量时直接复用）
    started = perf_counter()
    query_vector = query_vector or embed_query(question)

    # ⑨ 连接 Milvus，并确保无论如何都关闭连接
    client = connect_milvus()
    try:
        # ⑩ 复用已有向量搜索，限定指定课程与目标集合
        raw_results = search_vectors(
            client,
            query_vector,
            limit=top_k,
            course_id=course_id,
            collection_name=target.dense_collection,
            output_fields=list(target.output_fields),
        )

        # ⑪ 整理 Milvus 原始结果（与 bm25/hybrid 共用同一套归一化）
        results = normalize_search_hits(raw_results)

    finally:
        client.close()

    # ⑫ 回填评估所需的耗时与 API 调用信息
    if stats is not None:
        stats["embedding_calls"] = 1
        stats["rerank_calls"] = 0
        stats["recall_ms"] = round((perf_counter() - started) * 1000, 2)
        stats["rerank_ms"] = 0.0

    return results


def multimodal_status(course_id):
    """只读检查多模态索引状态（集合不存在 / 课程未入库 / 可用）。"""
    client = connect_milvus()
    try:
        return multimodal_index_status(client, course_id)
    finally:
        client.close()
