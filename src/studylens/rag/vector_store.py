
import re

from pymilvus import MilvusClient, DataType

from studylens.settings import settings


# ==============================
# Milvus 配置（默认值见 settings.py，可通过环境变量覆盖）
# ==============================

MILVUS_URI = settings.milvus_uri

COLLECTION_NAME = settings.milvus_collection

VECTOR_DIMENSION = 1024

# 课程 ID 只允许字母、数字、下划线、点和短横线，
# 从而在拼接过滤表达式时排除引号、空格、通配符等注入字符
COURSE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.\-]+$")

# 多模态集合额外返回的来源追踪字段（旧集合没有这些字段）
_EXTRA_METADATA_FIELDS = (
    "modalities",
    "frame_ids",
    "frame_timestamps",
    "asr_segment_ids",
    "ocr_covered",
    "window_id",
)


def build_course_filter(course_id):
    """
    安全构造 course_id 过滤表达式。

    所有按课程过滤的查询、检索、删除都复用此函数，
    避免直接拼接字符串导致过滤表达式注入。
    """
    if not isinstance(course_id, str) or not course_id.strip():
        raise ValueError("course_id 不能为空")

    if not COURSE_ID_PATTERN.fullmatch(course_id):
        raise ValueError(f"course_id 含非法字符：{course_id!r}")

    return f'course_id == "{course_id}"'


# ==============================
# 连接 Milvus
# ==============================

def connect_milvus():
    """连接 Milvus"""

    client = MilvusClient(
        uri=MILVUS_URI
    )

    return client


# ==============================
# 检索与结果归一化
# ==============================

def search_vectors(
    client,
    query_vector,
    limit=5,
    course_id=None,
    collection_name=None,
    output_fields=None,
):
    """
    根据问题向量检索相似课程内容（Dense）。

    从 embedding.py 迁入：本函数只依赖 Milvus 集合与过滤表达式，
    与向量化无关，放在向量存储边界更合理。

    Args:
        client: Milvus 客户端
        query_vector: 用户问题的向量
        limit: 返回最相似的结果数量
        course_id: 可选。传入时只检索指定课程；
                   不传时保持原有全库检索行为。
        collection_name: 可选。默认旧集合；多模态集合通过该参数复用同一实现。
        output_fields: 可选。默认与旧集合一致的字段；多模态集合需要额外来源字段。
    """

    # 检查向量维度
    if len(query_vector) != VECTOR_DIMENSION:
        raise ValueError(
            f"向量维度错误：期望 {VECTOR_DIMENSION}，"
            f"实际 {len(query_vector)}"
        )

    # 只有传入课程 ID 时才追加安全构造的过滤条件，
    # 不传时 search_kwargs 为空，保持原有调用行为
    search_kwargs = {}
    if course_id is not None:
        search_kwargs["filter"] = build_course_filter(course_id)

    # 执行向量检索
    results = client.search(
        collection_name=collection_name or COLLECTION_NAME,

        # 查询向量
        data=[query_vector],

        # 指定要搜索的向量字段
        anns_field="vector",

        # 返回最相似的 limit 条数据
        limit=limit,

        # 使用余弦相似度
        search_params={
            "metric_type": "COSINE",
            "params": {},
        },

        # 返回匹配记录的其他字段
        output_fields=output_fields or [
            "text",
            "course_id",
            "source",
            "start_time",
            "end_time",
        ],

        # 可选：指定课程过滤条件
        **search_kwargs,
    )

    return results


def normalize_search_hits(raw_results, score_type=None):
    """
    把 MilvusClient.search 的原始返回整理成统一 dict 列表。

    dense / bm25 / hybrid 共用同一套整理逻辑，避免两份实现漂移。

    Args:
        raw_results: client.search 的二维返回
        score_type: 为 None 时保持 dense 的原始字段（只有 score）；
                    传入余弦/bm25/rrf 时额外补充分数量纲字段。

    说明：Milvus 返回形如 [[{id, distance, entity:{...}}, ...]]，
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
        score = hit.get("distance")

        record = {
            "id": hit.get("id", entity.get("id")),
            "text": entity.get("text"),
            # score 保持单一主分数字段，兼容 qa.py 等已有调用方
            "score": score,
            "course_id": entity.get("course_id"),
            "source": entity.get("source"),
            "start_time": entity.get("start_time"),
            "end_time": entity.get("end_time"),
        }

        # 多模态集合会额外返回来源追踪字段；旧集合没有这些字段时不补空值，
        # 保持 dense 结果结构与之前完全一致。
        for field in _EXTRA_METADATA_FIELDS:
            if field in entity:
                record[field] = entity.get(field)

        if score_type is not None:
            record.update({
                "score_type": score_type,
                # 三种分数分开记录，缺失的用 None 明确表示
                "dense_score": score if score_type == "cosine" else None,
                "bm25_score": score if score_type == "bm25" else None,
                "rrf_score": score if score_type == "rrf" else None,
            })

        records.append(record)

    return records


# ==============================
# 创建课程知识 Collection
# ==============================

def create_course_collection(client):
    """创建课程知识 Collection"""

    # 检查集合是否已经存在
    if client.has_collection(COLLECTION_NAME):
        print(f"Collection 已存在：{COLLECTION_NAME}")
        return

    # ① 创建 Schema 对象
    schema = MilvusClient.create_schema(
        auto_id=True,
        enable_dynamic_field=False,
    )

    # ② 向 Schema 添加字段

    # 主键 ID
    schema.add_field(
        field_name="id",
        datatype=DataType.INT64,
        is_primary=True,
    )

    # 1024 维向量
    schema.add_field(
        field_name="vector",
        datatype=DataType.FLOAT_VECTOR,
        dim=VECTOR_DIMENSION,
    )

    # 课程文本
    schema.add_field(
        field_name="text",
        datatype=DataType.VARCHAR,
        max_length=8192,
    )

    # 课程 ID
    schema.add_field(
        field_name="course_id",
        datatype=DataType.VARCHAR,
        max_length=128,
    )

    # 视频来源
    schema.add_field(
        field_name="source",
        datatype=DataType.VARCHAR,
        max_length=512,
    )

    # 视频开始时间
    schema.add_field(
        field_name="start_time",
        datatype=DataType.DOUBLE,
    )

    # 视频结束时间
    schema.add_field(
        field_name="end_time",
        datatype=DataType.DOUBLE,
    )

    # ③ 创建向量索引
    index_params = client.prepare_index_params()

    index_params.add_index(
        field_name="vector",
        index_type="AUTOINDEX",
        metric_type="COSINE",
    )

    # ④ 创建 Collection
    client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema,
        index_params=index_params,
    )

    print(f"Collection 创建成功：{COLLECTION_NAME}")


# ==============================
# 查看 Collection 信息
# ==============================

def get_collection_info(client):
    """查看 Collection 信息"""

    if not client.has_collection(COLLECTION_NAME):
        print("Collection 不存在")
        return

    info = client.describe_collection(COLLECTION_NAME)

    print("Collection 信息：")
    print(info)



def insert_records(client, records, course_id):
    """将课程文本、向量和元数据批量插入 Milvus"""

    if not records:
        print("没有需要插入的数据")
        return None

    # 将 records 转换为 Milvus 所需的数据格式
    entities = []

    for record in records:

        metadata = record["metadata"]
        vector = record["vector"]

        # 检查向量维度
        if len(vector) != VECTOR_DIMENSION:
            raise ValueError(
                f"向量维度错误：期望 {VECTOR_DIMENSION}，"
                f"实际 {len(vector)}"
            )

        entity = {
            "vector": vector,
            "text": record["text"],
            "course_id": course_id,
            "source": metadata["source"],
            "start_time": metadata["start_time"],
            "end_time": metadata["end_time"],
        }

        entities.append(entity)

    # 批量插入 Milvus
    result = client.insert(
        collection_name=COLLECTION_NAME,
        data=entities,
    )

    # 刷新数据
    client.flush(
        collection_name=COLLECTION_NAME
    )

    print(f"成功插入 {result['insert_count']} 条数据")

    return result


# ==============================
# 查询指定课程记录
# ==============================

def query_course_records(client, course_id, limit=100):
    """
    查询指定课程的数据记录。

    默认不返回向量，只返回 ID、文本、课程编号、来源和时间戳。
    Collection 不存在时返回空列表，不抛错。
    """

    # 复用统一的过滤构造器：同时完成合法性校验与安全拼接
    expr = build_course_filter(course_id)

    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise ValueError("limit 必须是大于 0 的整数")

    if not client.has_collection(COLLECTION_NAME):
        return []

    # 查询前加载集合，保证过滤查询可用
    client.load_collection(COLLECTION_NAME)

    records = client.query(
        collection_name=COLLECTION_NAME,
        filter=expr,
        # 明确不包含 vector 字段，避免返回大体积向量
        output_fields=[
            "id",
            "text",
            "course_id",
            "source",
            "start_time",
            "end_time",
        ],
        limit=limit,
    )

    return records


# ==============================
# 查看 Collection 统计信息
# ==============================

def get_collection_stats(client):
    """获取当前 Collection 的统计信息，只读，不修改数据库。"""

    if not client.has_collection(COLLECTION_NAME):
        return {
            "collection_name": COLLECTION_NAME,
            "exists": False,
            "row_count": 0,
        }

    stats = client.get_collection_stats(COLLECTION_NAME)

    return {
        "collection_name": COLLECTION_NAME,
        "exists": True,
        "row_count": int(stats.get("row_count", 0)),
    }


# ==============================
# 删除指定课程记录
# ==============================

def delete_course_records(client, course_id, confirm=False):
    """
    删除指定 course_id 对应的数据。

    安全约束：
    - 必须显式传入 confirm=True，避免误删；
    - 课程 ID 不能为空或含非法字符，因此无法构造无条件删除；
    - 只删除指定课程，不影响其他课程数据；
    - 不执行 Compaction。
    """

    # 第一道保护：必须显式确认
    if not confirm:
        raise ValueError("删除操作必须显式传入 confirm=True")

    # 第二道保护：空 ID、非法 ID、通配符都会在这里被拒绝
    expr = build_course_filter(course_id)

    if not client.has_collection(COLLECTION_NAME):
        return {
            "course_id": course_id,
            "deleted_count": 0,
        }

    result = client.delete(
        collection_name=COLLECTION_NAME,
        filter=expr,
    )

    # 刷新删除日志，便于随后调用 query_course_records 验证
    client.flush(
        collection_name=COLLECTION_NAME
    )

    deleted_count = int(result.get("delete_count", 0)) if result else 0

    return {
        "course_id": course_id,
        "deleted_count": deleted_count,
    }
