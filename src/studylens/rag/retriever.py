"""
课程检索（Retriever）模块

只负责“问题 → 向量 → 限定课程检索 → 统一结果结构”，
不生成 LLM 回答，也不做混合检索。
"""
from studylens.rag.embedding import embed_query, search_vectors
from studylens.rag.vector_store import build_course_filter, connect_milvus


def retrieve(question, course_id, top_k=5):
    """
    在指定课程内检索与问题最相关的课程片段。

    Args:
        question: 用户问题
        course_id: 课程唯一标识，只在该课程范围内检索
        top_k: 返回的最相关结果数量

    Returns:
        list[dict]，每条包含：
            id、text、score、course_id、source、start_time、end_time
    """

    # ① 校验用户问题
    if not isinstance(question, str) or not question.strip():
        raise ValueError("用户问题不能为空")

    # ② 复用统一的课程 ID 校验规则：空值、非法字符、通配符都会被拒绝
    build_course_filter(course_id)

    # ③ 校验 top_k
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k 必须是大于 0 的整数")

    # ④ 调用已有函数，把问题转换为向量
    query_vector = embed_query(question)

    # ⑤ 连接 Milvus，并确保无论如何都关闭连接
    client = connect_milvus()
    try:
        # ⑥ 复用已有向量搜索，限定指定课程
        raw_results = search_vectors(
            client,
            query_vector,
            limit=top_k,
            course_id=course_id,
        )

        # ⑦ 整理 Milvus 原始结果
        return _normalize_results(raw_results)

    finally:
        client.close()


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
