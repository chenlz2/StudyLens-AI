"""
RAG 检索评估指标（Chunk 级，基线版本）

设计要点：
1. 所有 Chunk ID 统一按字符串处理。Milvus 主键是 INT64，转成字符串可以
   避免在 Python / JSON / 前端 JavaScript 之间传递时出现大整数精度丢失。
2. 指标分母严格区分：
   - Precision@K = 命中的相关 Chunk 数 / K
   - Recall@K    = 命中的相关 Chunk 数 / 真实相关 Chunk 总数
   两者分母不能复用，否则 Recall 会退化成 Precision。
3. 当一个问题没有任何相关 Chunk（无相关资料）时，Recall 记为不适用（None），
   不计入普通召回率的平均值，避免拉低或拉高整体指标。
4. 检索结果可能存在重复 ID：Precision/Recall 先按原始 Top-K 截断、再在窗口内
   去重（重复 ID 消耗 K 名额，不会把后面的结果挤进前 K）；RR 保留原始排名，
   重复 ID 只取首次出现，避免虚增指标。
"""


def _to_str(value):
    """把任意 Chunk ID 规范成字符串；None 保持 None 表示缺失。"""
    if value is None:
        return None
    return str(value)


def _relevant_set(relevant_chunk_ids):
    """把真实相关 Chunk ID 列表转成字符串集合，自动忽略空值。"""
    return {
        _to_str(cid)
        for cid in (relevant_chunk_ids or [])
        if _to_str(cid) is not None
    }


def _validate_k(k):
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k 必须是大于 0 的整数")


def _top_k_unique_ids(retrieved, k):
    """
    先截取原始检索结果的前 K 条，再对其中的 Chunk ID 去重（保留首次出现顺序）。

    顺序很关键：先截断、再去重，意味着重复 ID 会真实消耗 Top-K 名额，
    不会因为去重把排名靠后的结果“挤”进前 K，避免重复结果虚增召回/精确率。
    兼容 list[dict]（取 "id"）和纯 Chunk ID 列表两种输入。
    """
    raw_top = (retrieved or [])[:k]
    seen = set()
    ids = []
    for item in raw_top:
        chunk_id = item.get("id") if isinstance(item, dict) else item
        sid = _to_str(chunk_id)
        if sid is None or sid in seen:
            continue
        seen.add(sid)
        ids.append(sid)
    return ids


def recall_at_k(retrieved, relevant_chunk_ids, k):
    """
    Recall@K：前 K 条（先截断再去重）中命中的相关 Chunk 数 / 真实相关 Chunk 总数。

    Returns:
        float: 召回率，取值 [0, 1]
        None: 当该问题没有任何相关 Chunk 时，记为不适用，
              由上层决定是否计入平均。
    """
    _validate_k(k)

    relevant = _relevant_set(relevant_chunk_ids)
    # 没有相关资料：召回率无定义，标记为不适用
    if not relevant:
        return None

    top = _top_k_unique_ids(retrieved, k)
    hits = sum(1 for cid in top if cid in relevant)
    return hits / len(relevant)


def precision_at_k(retrieved, relevant_chunk_ids, k):
    """
    Precision@K：前 K 条（先截断再去重）中命中的相关 Chunk 数 / K。

    分母固定为 K，即使实际返回结果不足 K 条也按 K 计算；重复结果消耗 K 名额。
    """
    _validate_k(k)

    relevant = _relevant_set(relevant_chunk_ids)
    top = _top_k_unique_ids(retrieved, k)
    hits = sum(1 for cid in top if cid in relevant)
    return hits / k


def reciprocal_rank(retrieved, relevant_chunk_ids):
    """
    单题倒数排名（RR）：第一个相关结果的「原始排名」的倒数。

    排名基于检索返回的原始顺序（不去重重排），但重复 ID 只取首次出现，
    避免同一相关 Chunk 被重复计分。未命中或无相关结果返回 0.0。
    """
    relevant = _relevant_set(relevant_chunk_ids)
    seen = set()
    for rank, item in enumerate(retrieved or [], start=1):
        chunk_id = item.get("id") if isinstance(item, dict) else item
        sid = _to_str(chunk_id)
        if sid is None or sid in seen:
            continue
        seen.add(sid)
        if sid in relevant:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(retrieved_lists, relevant_chunk_ids_lists):
    """
    平均倒数排名（MRR）：所有问题 RR 的算术平均。

    两个列表必须一一对应、长度相同。空列表返回 0.0。
    """
    if len(retrieved_lists) != len(relevant_chunk_ids_lists):
        raise ValueError("检索结果列表与相关 Chunk 列表长度不一致")

    if not retrieved_lists:
        return 0.0

    total = 0.0
    for retrieved, relevant in zip(retrieved_lists, relevant_chunk_ids_lists):
        total += reciprocal_rank(retrieved, relevant)
    return total / len(retrieved_lists)


def average_recall(recall_values):
    """
    对一组 Recall 值求平均，自动忽略 None（不适用项）。

    Returns:
        float: 适用项的平均召回率
        None: 没有任何适用项时返回 None
    """
    valid = [v for v in (recall_values or []) if v is not None]
    if not valid:
        return None
    return sum(valid) / len(valid)
