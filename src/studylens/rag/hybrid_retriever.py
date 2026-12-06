"""
混合检索：dense / bm25 / hybrid

分工：
- dense：原有语义检索，走旧 Collection，与 baseline 保持一致（实际逻辑仍在 retriever.py）；
- bm25：Milvus 原生全文检索，只查新 Collection，不需要调用 Embedding；
- hybrid：Dense + BM25 各取若干候选，用 RRFRanker 融合后返回 Top-K。

分数语义（不要混为一谈）：
- score_type=cousine → 余弦相似度（越大越相似，[-1, 1]）
- score_type=bm25    → BM25 关键词得分（越大越相关，无固定上界）
- score_type=rrf     → RRF 融合分（只表示排序融合结果，不是概率/准确率）
"""
from pymilvus import AnnSearchRequest, RRFRanker

from studylens.rag.embedding import embed_query
from studylens.rag.hybrid_store import HYBRID_COLLECTION_NAME, SPARSE_FIELD_NAME
from studylens.rag.vector_store import build_course_filter, connect_milvus

# 支持的检索模式
VALID_MODES = ("dense", "bm25", "hybrid")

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
    把 Milvus 原始检索结果整理成统一结构。

    与 retriever._normalize_results 保持字段兼容（id/text/score/course_id/source/
    start_time/end_time），另外补充分数类型字段，避免把不同量纲的分数混着解读。
    """
    if not raw_results:
        return []

    hits = raw_results[0] if raw_results else []

    records = []
    for hit in hits:
        # entity 不存在时退化为从 hit 本身取字段
        entity = hit.get("entity") or hit
        score = hit.get("distance")

        if mode == "hybrid":
            score_type = "rrf"
        elif mode == "bm25":
            score_type = "bm25"
        else:
            score_type = "cosine"

        records.append({
            "id": hit.get("id", entity.get("id")),
            "text": entity.get("text"),
            # score 保持单一主分数字段，兼容 qa.py 等已有调用方
            "score": score,
            "score_type": score_type,
            # 三种分数分开记录，缺失的用 None 明确表示
            "dense_score": score if score_type == "cosine" else None,
            "bm25_score": score if score_type == "bm25" else None,
            "rrf_score": score if score_type == "rrf" else None,
            "course_id": entity.get("course_id"),
            "source": entity.get("source"),
            "start_time": entity.get("start_time"),
            "end_time": entity.get("end_time"),
        })

    return records


def retrieve_hybrid(
    question,
    course_id,
    top_k=5,
    mode="hybrid",
    candidates=DEFAULT_CANDIDATES,
    rrf_k=DEFAULT_RRF_K,
):
    """
    在指定课程内执行 bm25 或 hybrid 检索。

    Args:
        question: 用户问题
        course_id: 课程唯一标识，两路检索都会带上该过滤条件
        top_k: 最终返回条数
        mode: "bm25" 或 "hybrid"（dense 请走 retriever.retrieve）
        candidates: 每一路检索的候选数量
        rrf_k: RRFRanker 的平滑参数，默认 60

    Returns:
        list[dict]：统一检索结果结构，带 score_type 区分分数含义
    """
    _validate(question, course_id, top_k, mode, candidates, rrf_k)

    if mode == "dense":
        # dense 走旧 Collection，由 retriever.py 负责，这里直接拒绝避免绕开基线
        raise ValueError("dense 模式请使用 retriever.retrieve")

    # 课程过滤表达式由统一函数生成，两路检索共用
    expr = build_course_filter(course_id)

    # hybrid 需要把问题转成 Dense 向量；bm25 不需要 Embedding
    dense_vector = embed_query(question) if mode == "hybrid" else None

    client = connect_milvus()
    try:
        if mode == "bm25":
            # 原生全文检索：直接传原始文本，Milvus 用同一个 analyzer 生成查询稀疏向量
            raw_results = client.search(
                collection_name=HYBRID_COLLECTION_NAME,
                data=[question],
                anns_field=SPARSE_FIELD_NAME,
                search_params={"metric_type": "BM25"},
                limit=top_k,
                output_fields=_OUTPUT_FIELDS,
                filter=expr,
            )
        else:
            # 两路候选：Dense 余弦 + BM25 稀疏
            requests = [
                AnnSearchRequest(
                    data=[dense_vector],
                    anns_field="vector",
                    param={"metric_type": "COSINE"},
                    limit=candidates,
                    expr=expr,
                ),
                AnnSearchRequest(
                    data=[question],
                    anns_field=SPARSE_FIELD_NAME,
                    param={"metric_type": "BM25"},
                    limit=candidates,
                    expr=expr,
                ),
            ]

            raw_results = client.hybrid_search(
                collection_name=HYBRID_COLLECTION_NAME,
                reqs=requests,
                ranker=RRFRanker(rrf_k),
                limit=top_k,
                output_fields=_OUTPUT_FIELDS,
            )

        return _normalize_hits(raw_results, mode)

    finally:
        client.close()
