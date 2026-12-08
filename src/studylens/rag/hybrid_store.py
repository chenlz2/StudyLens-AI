"""
混合检索 Collection 管理（Milvus 原生 BM25）

设计要点：
1. 新 Collection 完整保留旧 Collection 的字段，只新增稀疏向量字段 sparse_vector；
2. text 字段启用中文 analyzer，由 Milvus 内置 BM25 Function 自动生成稀疏向量，
   不需要我们在 Python 侧手写 BM25 算法；
3. 主键显式指定（auto_id=False），迁移时直接复用旧 Collection 的原始 Chunk ID，
   这样已有的 RAG 评估标签可以继续使用；
4. 旧 Collection 只读复用，本模块不会修改或删除它。

所有函数都接收显式 client，方便脚本调用与单元测试注入 Mock。
"""
from collections import Counter

from pymilvus import DataType, Function, FunctionType, MilvusClient

from studylens.rag.vector_store import (
    COLLECTION_NAME,
    VECTOR_DIMENSION,
    build_course_filter,
    create_course_collection,
    insert_records,
)
from studylens.settings import settings

# 新的混合检索 Collection，旧 Collection 原样保留
HYBRID_COLLECTION_NAME = settings.milvus_hybrid_collection

# 稀疏向量字段名，由 BM25 Function 自动写入
SPARSE_FIELD_NAME = "sparse_vector"

# BM25 Function 名称
BM25_FUNCTION_NAME = "text_bm25"

# 与旧 Collection 保持一致的文本长度上限
TEXT_MAX_LENGTH = 8192

# 中文课程文本 + 英文专业术语：Milvus 2.5 内置 chinese analyzer（jieba 分词，
# 英文单词会保留下来），无需额外安装分词服务
ANALYZER_PARAMS = {"type": "chinese"}

# 迁移/查询整库时使用的主键过滤条件
# Milvus 的 query 需要一个过滤表达式，auto_id 生成的主键一定为正数
_ALL_ID_FILTER = "id >= 0"

# 从旧 Collection 读取数据时需要的字段（含 Dense 向量，迁移时直接复用，不重新 Embedding）
_SOURCE_OUTPUT_FIELDS = [
    "id",
    "vector",
    "text",
    "course_id",
    "source",
    "start_time",
    "end_time",
]


# ==============================
# 创建混合检索 Collection
# ==============================

def create_hybrid_collection(client):
    """
    创建混合检索 Collection（幂等）。

    Schema：
    - id：INT64 主键，auto_id=False（迁移时写入原始 Chunk ID）
    - vector：1024 维 Dense 向量，COSINE
    - sparse_vector：SPARSE_FLOAT_VECTOR，由 BM25 Function 根据 text 自动生成
    - text：VARCHAR，开启 analyzer（中文分词）
    - course_id / source / start_time / end_time：与旧 Collection 一致

    Returns:
        bool: True 表示本次新建，False 表示已存在（未做任何修改）
    """
    if client.has_collection(HYBRID_COLLECTION_NAME):
        print(f"混合检索 Collection 已存在：{HYBRID_COLLECTION_NAME}")
        return False

    schema = MilvusClient.create_schema(
        auto_id=False,
        enable_dynamic_field=False,
    )

    # 主键：显式传入，保证与旧 Collection 的 Chunk ID 一致
    schema.add_field(
        field_name="id",
        datatype=DataType.INT64,
        is_primary=True,
        auto_id=False,
    )

    # Dense 向量：直接复用旧 Collection 中已有的向量
    schema.add_field(
        field_name="vector",
        datatype=DataType.FLOAT_VECTOR,
        dim=VECTOR_DIMENSION,
    )

    # 稀疏向量：不需要在插入时提供，由下面的 BM25 Function 自动生成
    schema.add_field(
        field_name=SPARSE_FIELD_NAME,
        datatype=DataType.SPARSE_FLOAT_VECTOR,
    )

    # 文本字段：开启中文 analyzer，BM25 的输入就是它
    schema.add_field(
        field_name="text",
        datatype=DataType.VARCHAR,
        max_length=TEXT_MAX_LENGTH,
        enable_analyzer=True,
        analyzer_params=ANALYZER_PARAMS,
    )

    schema.add_field(
        field_name="course_id",
        datatype=DataType.VARCHAR,
        max_length=128,
    )

    schema.add_field(
        field_name="source",
        datatype=DataType.VARCHAR,
        max_length=512,
    )

    schema.add_field(
        field_name="start_time",
        datatype=DataType.DOUBLE,
    )

    schema.add_field(
        field_name="end_time",
        datatype=DataType.DOUBLE,
    )

    # 原生 BM25：输入 text，输出 sparse_vector
    schema.add_function(
        Function(
            name=BM25_FUNCTION_NAME,
            function_type=FunctionType.BM25,
            input_field_names=["text"],
            output_field_names=[SPARSE_FIELD_NAME],
        )
    )

    index_params = client.prepare_index_params()

    # Dense 索引：与旧 Collection 保持一致
    index_params.add_index(
        field_name="vector",
        index_type="AUTOINDEX",
        metric_type="COSINE",
    )

    # Sparse 索引：BM25 只能配 SPARSE_INVERTED_INDEX
    index_params.add_index(
        field_name=SPARSE_FIELD_NAME,
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="BM25",
    )

    client.create_collection(
        collection_name=HYBRID_COLLECTION_NAME,
        schema=schema,
        index_params=index_params,
    )

    print(f"混合检索 Collection 创建成功：{HYBRID_COLLECTION_NAME}")
    return True


# ==============================
# 读取旧 Collection（供迁移使用）
# ==============================

def fetch_source_chunks(client, batch_size=1000):
    """
    只读读取旧 Collection 的全部记录（含 Dense 向量）。

    迁移直接复用这些向量，不重新调用 Embedding API。

    Returns:
        list[dict]：每条包含 id、vector、text、course_id、source、start_time、end_time
    """
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("batch_size 必须是大于 0 的整数")

    if not client.has_collection(COLLECTION_NAME):
        return []

    # 过滤查询前需要先加载集合
    client.load_collection(COLLECTION_NAME)

    records = []
    offset = 0

    # 分页读取，避免单次返回数据过大
    while True:
        page = client.query(
            collection_name=COLLECTION_NAME,
            filter=_ALL_ID_FILTER,
            output_fields=_SOURCE_OUTPUT_FIELDS,
            limit=batch_size,
            offset=offset,
        )

        if not page:
            break

        records.extend(page)

        if len(page) < batch_size:
            break

        offset += batch_size

    return records


def build_hybrid_row(record):
    """
    把一条旧记录转换成新 Collection 的插入行。

    不做任何内容改写，只做类型规整；稀疏向量由 BM25 Function 生成，这里不提供。
    """
    vector = record.get("vector") or []

    if len(vector) != VECTOR_DIMENSION:
        raise ValueError(
            f"Chunk {record.get('id')} 向量维度错误：期望 {VECTOR_DIMENSION}，"
            f"实际 {len(vector)}"
        )

    if not record.get("text"):
        raise ValueError(f"Chunk {record.get('id')} 文本为空，拒绝写入")

    return {
        "id": int(record["id"]),
        "vector": list(vector),
        "text": record["text"],
        "course_id": record["course_id"],
        "source": record.get("source") or "",
        "start_time": float(record.get("start_time") or 0.0),
        "end_time": float(record.get("end_time") or 0.0),
    }


def fetch_hybrid_chunk_ids(
    client,
    batch_size=1000,
    collection_name=HYBRID_COLLECTION_NAME,
    course_filter=None,
    id_filter=None,
):
    """
    读取指定集合中已存在的主键集合，用于迁移幂等判断。

    collection_name / course_filter / id_filter 可参数化，供多模态集合复用同一实现。
    主键类型不同时过滤表达式也不同：INT64 用 id >= 0，VARCHAR 需用字符串比较。
    """
    if not client.has_collection(collection_name):
        return set()

    client.load_collection(collection_name)

    ids = set()
    offset = 0
    expr = course_filter or id_filter or _ALL_ID_FILTER

    while True:
        page = client.query(
            collection_name=collection_name,
            filter=expr,
            output_fields=["id"],
            limit=batch_size,
            offset=offset,
        )

        if not page:
            break

        ids.update(item["id"] for item in page)

        if len(page) < batch_size:
            break

        offset += batch_size

    return ids


def insert_hybrid_records(client, rows, collection_name=HYBRID_COLLECTION_NAME):
    """
    批量写入指定集合（默认混合检索集合）。

    行里已带显式主键，重复写入会因主键冲突而失败，
    因此迁移脚本会先用 fetch_hybrid_chunk_ids 跳过已存在的记录。
    """
    if not rows:
        return None

    result = client.insert(
        collection_name=collection_name,
        data=rows,
    )

    client.flush(collection_name=collection_name)

    return result


def get_hybrid_stats(client, collection_name=HYBRID_COLLECTION_NAME):
    """读取指定集合的统计信息（只读）。"""
    if not client.has_collection(collection_name):
        return {
            "collection_name": collection_name,
            "exists": False,
            "row_count": 0,
        }

    stats = client.get_collection_stats(collection_name)

    return {
        "collection_name": collection_name,
        "exists": True,
        "row_count": int(stats.get("row_count", 0)),
    }


# ==============================
# 一致性：统一写入 / 删除入口
# ==============================

class SyncError(RuntimeError):
    """
    双库同步失败：旧库已写入，但新库写入或一致性校验未通过。

    注意：这里不删除任何已写入的数据，也不做分布式事务回滚；
    调用方应记录失败状态，并可用 repair 脚本按 course_id 补齐。
    """

    def __init__(self, course_id, message, detail=None):
        super().__init__(message)
        self.course_id = course_id
        self.detail = detail or {}


def fetch_course_chunk_ids(
    client, course_id, collection_name=COLLECTION_NAME, batch_size=1000
):
    """
    按课程读取主键列表（只读）。

    返回的是原始列表，可能包含重复主键，由调用方用 diff_chunk_ids 判断。
    """
    if not client.has_collection(collection_name):
        return []

    expr = build_course_filter(course_id)
    client.load_collection(collection_name)

    ids = []
    offset = 0

    while True:
        page = client.query(
            collection_name=collection_name,
            filter=expr,
            output_fields=["id"],
            limit=batch_size,
            offset=offset,
        )
        if not page:
            break

        ids.extend(int(item["id"]) for item in page)

        if len(page) < batch_size:
            break

        offset += batch_size

    return ids


def diff_chunk_ids(dense_ids, hybrid_ids):
    """比较两库主键集合与重复情况（纯函数，便于测试）。"""
    dense = Counter(dense_ids)
    hybrid = Counter(hybrid_ids)

    return {
        "dense_count": sum(dense.values()),
        "hybrid_count": sum(hybrid.values()),
        "dense_unique": len(dense),
        "hybrid_unique": len(hybrid),
        "missing_ids": sorted(set(dense) - set(hybrid)),
        "extra_ids": sorted(set(hybrid) - set(dense)),
        "duplicate_dense_ids": sorted(k for k, v in dense.items() if v > 1),
        "duplicate_hybrid_ids": sorted(k for k, v in hybrid.items() if v > 1),
    }


def verify_course_sync(client, course_id):
    """
    校验某门课程在两个 Collection 中的数量与主键是否一致（只读）。
    """
    result = diff_chunk_ids(
        fetch_course_chunk_ids(client, course_id, COLLECTION_NAME),
        fetch_course_chunk_ids(client, course_id, HYBRID_COLLECTION_NAME),
    )

    result["course_id"] = course_id
    result["consistent"] = (
        not result["missing_ids"]
        and not result["extra_ids"]
        and not result["duplicate_dense_ids"]
        and not result["duplicate_hybrid_ids"]
        and result["dense_count"] == result["hybrid_count"]
    )
    return result


def hybrid_course_exists(client, course_id):
    """新库中是否已有该课程的数据。"""
    return bool(
        fetch_course_chunk_ids(client, course_id, HYBRID_COLLECTION_NAME)
    )


def write_course_chunks(client, records, course_id):
    """
    统一写入入口：同一批 Chunk 同时写入 Dense 旧集合和混合检索新集合。

    写入顺序：先写旧集合拿到自动生成的主键，再用这些主键写新集合，
    从而保证两个 Collection 的 Chunk ID 完全一致，评估标签始终有效。

    这是“尽力而为 + 可修复”的同步，不是原子事务：
    - 写入前检查两库是否已存在该课程，已存在直接拒绝，避免重复插入；
    - 写入后校验两库数量与主键，校验失败抛 SyncError，数据保留不删除；
    - 调用方可用 repair 脚本按 course_id 补齐缺失记录。
    """
    if not records:
        return {"dense_inserted": 0, "hybrid_inserted": 0, "ids": []}

    # ① 写入前检查两库，任一已有数据都拒绝，避免重复插入
    dense_existing = fetch_course_chunk_ids(client, course_id, COLLECTION_NAME)
    hybrid_existing = fetch_course_chunk_ids(client, course_id, HYBRID_COLLECTION_NAME)

    if dense_existing or hybrid_existing:
        raise ValueError(
            f"课程 {course_id} 已存在数据"
            f"（旧库 {len(dense_existing)} 条 / 新库 {len(hybrid_existing)} 条），"
            "拒绝重复写入；如需修复请使用 repair 脚本。"
        )

    # ② 写入旧集合（Dense），拿到自动生成的主键
    create_course_collection(client)
    dense_result = insert_records(client, records, course_id)
    ids = list((dense_result or {}).get("ids") or [])

    # 主键数量必须与记录数量一致，否则无法一一对应
    if len(ids) != len(records):
        raise SyncError(
            course_id,
            f"旧集合返回主键数量异常：记录 {len(records)} 条，主键 {len(ids)} 个",
            {"records": len(records), "ids": len(ids)},
        )

    # ③ 用同一批主键和同一批向量写入新集合（不重新 Embedding）
    rows = []
    for chunk_id, record in zip(ids, records):
        metadata = record["metadata"]
        rows.append({
            "id": int(chunk_id),
            "vector": record["vector"],
            "text": record["text"],
            "course_id": course_id,
            "source": metadata.get("source") or "",
            "start_time": float(metadata.get("start_time") or 0.0),
            "end_time": float(metadata.get("end_time") or 0.0),
        })

    try:
        create_hybrid_collection(client)
        hybrid_result = insert_hybrid_records(client, rows)
    except Exception as exc:
        # 旧库数据保留，记录为同步失败，交由 repair 补齐
        raise SyncError(
            course_id,
            f"新库写入失败：{type(exc).__name__}: {exc}",
            {"dense_inserted": len(ids)},
        ) from exc

    # ④ 写入后校验两库数量与主键
    verification = verify_course_sync(client, course_id)
    if not verification["consistent"]:
        raise SyncError(course_id, "两库一致性校验未通过", verification)

    return {
        "dense_inserted": int((dense_result or {}).get("insert_count", 0)),
        "hybrid_inserted": int((hybrid_result or {}).get("insert_count", 0)),
        "ids": [str(chunk_id) for chunk_id in ids],
        "verification": verification,
    }


def delete_course_chunks(client, course_id, confirm=False):
    """
    统一删除入口：同时删除旧集合与新集合中该课程的数据。

    复用 build_course_filter 做安全校验，不允许无条件删除。
    """
    if not confirm:
        raise ValueError("删除操作必须显式传入 confirm=True")

    expr = build_course_filter(course_id)

    result = {
        "course_id": course_id,
        "dense_deleted": 0,
        "hybrid_deleted": 0,
    }

    if client.has_collection(COLLECTION_NAME):
        dense = client.delete(collection_name=COLLECTION_NAME, filter=expr)
        client.flush(collection_name=COLLECTION_NAME)
        result["dense_deleted"] = int((dense or {}).get("delete_count", 0))

    if client.has_collection(HYBRID_COLLECTION_NAME):
        hybrid = client.delete(collection_name=HYBRID_COLLECTION_NAME, filter=expr)
        client.flush(collection_name=HYBRID_COLLECTION_NAME)
        result["hybrid_deleted"] = int((hybrid or {}).get("delete_count", 0))

    return result
