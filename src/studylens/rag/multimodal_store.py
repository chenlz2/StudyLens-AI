"""
多模态课程集合（ASR + OCR）Schema 与数据来源解析（P4.1）

边界说明：
- 本轮只提供 Schema、行构建与校验，不创建远程集合同，不写入任何数据；
- 检索侧的读写复用 hybrid_store 已参数化的函数，不复制一整套混合检索实现；
- 主键使用 VARCHAR（course_id + 切片序号）：可人工核验、天然防止重复入库，
  且不会与旧集合的 INT64 主键混淆，两套集合的评估标注必须分别建立；
- 来源追踪字段使用 Milvus ARRAY（pymilvus 3.0.4 / Milvus 2.5 均支持），
  不使用字符串序列化，便于按帧时间戳检索与人工核对。
"""
from collections.abc import Iterable
from dataclasses import dataclass

from pymilvus import DataType, Function, FunctionType, MilvusClient

from studylens.rag.hybrid_store import (
    BM25_FUNCTION_NAME,
    SPARSE_FIELD_NAME,
    fetch_hybrid_chunk_ids,
    get_hybrid_stats,
    insert_hybrid_records,
)
from studylens.rag.vector_store import (
    COURSE_ID_PATTERN,
    VECTOR_DIMENSION,
    build_course_filter,
)
from studylens.settings import settings

# 独立的第三套集合：默认只设计，不自动创建
MULTIMODAL_COLLECTION_NAME = settings.milvus_multimodal_collection

# 数据来源：与检索模式（dense / bm25 / hybrid / hybrid_rerank）是两个独立维度
DATA_SOURCE_ASR = "asr"
DATA_SOURCE_MULTIMODAL = "multimodal"
DATA_SOURCES = (DATA_SOURCE_ASR, DATA_SOURCE_MULTIMODAL)

# 检索前置检查的返回状态
STATUS_OK = "ok"
STATUS_INDEX_UNAVAILABLE = "index_unavailable"
STATUS_COURSE_NOT_INDEXED = "course_not_indexed"

# 基础输出字段（与旧集合保持一致）
BASE_OUTPUT_FIELDS = (
    "text",
    "course_id",
    "source",
    "start_time",
    "end_time",
)

# 多模态集合额外返回的来源追踪字段
MULTIMODAL_OUTPUT_FIELDS = BASE_OUTPUT_FIELDS + (
    "modalities",
    "frame_ids",
    "frame_timestamps",
    "asr_segment_ids",
    "ocr_covered",
    "window_id",
)

# 字段长度约束：文本沿用旧集合上限，ARRAY 上限按单切片实际规模留足余量
TEXT_MAX_LENGTH = 8192
ID_MAX_LENGTH = 128
MODALITIES_MAX_LENGTH = 32
ARRAY_MAX_CAPACITY = 256
ARRAY_ELEMENT_MAX_LENGTH = 128

VALID_MODALITIES = ("asr", "ocr")

# 多模态集合主键是 VARCHAR，不能复用 INT64 的 id >= 0 过滤表达式
_ALL_ID_FILTER_VARCHAR = 'id != ""'


class MultimodalIndexUnavailable(RuntimeError):
    """多模态集合不存在或该课程未建立多模态索引：明确报错，不静默回落到 ASR 集合。"""


@dataclass(frozen=True)
class RetrievalTarget:
    """
    一次检索要访问的集合与需要返回的字段。

    dense_collection / hybrid_collection 分开保存：ASR 数据来源的 Dense 检索走旧集合，
    BM25 / Hybrid 检索走带稀疏字段的混合集合；多模态来源两者是同一个集合。
    """

    data_source: str
    dense_collection: str
    hybrid_collection: str
    output_fields: tuple


def resolve_data_source(data_source):
    """
    把数据来源解析成具体的检索目标。

    与检索模式完全独立：这里只决定「查哪套集合」，不决定「用什么算法查」。
    """
    if data_source is None:
        data_source = settings.rag_data_source

    if not isinstance(data_source, str):
        raise ValueError(f"不支持的数据来源：{data_source!r}，可选 {DATA_SOURCES}")

    normalized = data_source.strip().lower()
    if normalized == DATA_SOURCE_ASR:
        return RetrievalTarget(
            data_source=DATA_SOURCE_ASR,
            dense_collection=settings.milvus_collection,
            hybrid_collection=settings.milvus_hybrid_collection,
            output_fields=BASE_OUTPUT_FIELDS,
        )
    if normalized == DATA_SOURCE_MULTIMODAL:
        return RetrievalTarget(
            data_source=DATA_SOURCE_MULTIMODAL,
            dense_collection=MULTIMODAL_COLLECTION_NAME,
            hybrid_collection=MULTIMODAL_COLLECTION_NAME,
            output_fields=MULTIMODAL_OUTPUT_FIELDS,
        )
    raise ValueError(f"不支持的数据来源：{data_source!r}，可选 {DATA_SOURCES}")


# ==============================
# 主键与行构建
# ==============================

def multimodal_chunk_id(course_id, index):
    """
    生成可人工核验的多模态切片主键。

    形如 jsonloader_real_001:mm0007，与旧集合的 INT64 主键不会冲突。
    """
    if not isinstance(course_id, str) or not COURSE_ID_PATTERN.fullmatch(course_id):
        raise ValueError(f"course_id 非法：{course_id!r}")

    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError("切片序号必须是非负整数")

    return f"{course_id}:mm{index:04d}"


def _as_list(value):
    """把 Milvus 返回的 ARRAY 或本地 list 统一成 list"""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def validate_chunk_for_ingestion(chunk, index=None) -> list:
    """
    校验单个融合切片能否安全写入多模态集合。

    只做结构校验，不修改内容；返回问题列表，空列表表示通过。
    """
    issues = []
    if not isinstance(chunk, dict):
        return ["切片必须是 dict（page_content + metadata）"]

    text = chunk.get("page_content")
    metadata = chunk.get("metadata") or {}

    if not isinstance(text, str) or not text.strip():
        issues.append("文本为空")
    elif len(text.encode("utf-8")) > TEXT_MAX_LENGTH:
        issues.append(
            f"文本字节长度 {len(text.encode('utf-8'))} 超过上限 {TEXT_MAX_LENGTH}"
        )

    for key in ("course_id", "source", "start_time", "end_time"):
        if metadata.get(key) in (None, ""):
            issues.append(f"metadata 缺少 {key}")

    # 来源窗口追踪字段：融合流程写入 context_id，多模态集合统一存为 window_id
    if metadata.get("window_id") in (None, "") and metadata.get("context_id") in (None, ""):
        issues.append("metadata 缺少 window_id / context_id")

    try:
        start = float(metadata.get("start_time"))
        end = float(metadata.get("end_time"))
        if end < start:
            issues.append("end_time 小于 start_time")
    except (TypeError, ValueError):
        issues.append("start_time / end_time 不是有效数字")

    frame_ids = _as_list(metadata.get("frame_ids"))
    frame_timestamps = _as_list(metadata.get("frame_timestamps"))
    if len(frame_ids) != len(frame_timestamps):
        issues.append("frame_ids 与 frame_timestamps 数量不一致")

    modalities = [
        part for part in str(metadata.get("modalities") or "").split("+") if part
    ]
    unknown = [part for part in modalities if part not in VALID_MODALITIES]
    if unknown:
        issues.append(f"modalities 含未知取值：{unknown}")
    if "ocr" in modalities and not frame_ids:
        issues.append("标记为 ocr 但没有任何 frame_ids")
    if frame_ids and "ocr" not in modalities:
        issues.append("存在 frame_ids 但 modalities 未包含 ocr")

    if index is not None:
        try:
            multimodal_chunk_id(metadata.get("course_id"), index)
        except ValueError as exc:
            issues.append(str(exc))

    return issues


def build_multimodal_row(chunk, chunk_id, vector):
    """
    把融合切片转换成多模态集合的插入行。

    稀疏向量由 BM25 Function 自动生成，这里不提供。
    """
    issues = validate_chunk_for_ingestion(chunk)
    if issues:
        raise ValueError(f"切片 {chunk_id} 校验失败：{'；'.join(issues)}")

    if len(vector) != VECTOR_DIMENSION:
        raise ValueError(
            f"切片 {chunk_id} 向量维度错误：期望 {VECTOR_DIMENSION}，实际 {len(vector)}"
        )

    metadata = chunk["metadata"]

    return {
        "id": chunk_id,
        "vector": list(vector),
        "text": chunk["page_content"],
        "course_id": metadata["course_id"],
        "source": metadata.get("source") or "",
        "start_time": float(metadata.get("start_time") or 0.0),
        "end_time": float(metadata.get("end_time") or 0.0),
        "modalities": str(metadata.get("modalities") or ""),
        "frame_ids": _as_list(metadata.get("frame_ids")),
        "frame_timestamps": [float(value) for value in _as_list(metadata.get("frame_timestamps"))],
        "asr_segment_ids": [
            str(value) for value in _as_list(metadata.get("segment_ids") or metadata.get("asr_segment_ids"))
        ],
        "ocr_covered": bool(metadata.get("ocr_covered")),
        "window_id": str(metadata.get("window_id") or metadata.get("context_id") or ""),
    }


# ==============================
# Schema 创建（本轮不执行）
# ==============================

def create_multimodal_collection(client):
    """
    创建多模态集合（幂等），本轮只提供实现，不实际调用。

    Schema 与混合检索集合保持一致的检索能力（Dense + BM25 + RRF + Rerank），
    只额外增加多模态来源追踪字段。
    """
    if client.has_collection(MULTIMODAL_COLLECTION_NAME):
        print(f"多模态集合已存在：{MULTIMODAL_COLLECTION_NAME}")
        return False

    schema = MilvusClient.create_schema(
        auto_id=False,
        enable_dynamic_field=False,
    )

    # 主键：VARCHAR，显式写入，天然防止重复入库
    schema.add_field(
        field_name="id",
        datatype=DataType.VARCHAR,
        max_length=ID_MAX_LENGTH,
        is_primary=True,
        auto_id=False,
    )

    schema.add_field(
        field_name="vector",
        datatype=DataType.FLOAT_VECTOR,
        dim=VECTOR_DIMENSION,
    )

    schema.add_field(
        field_name=SPARSE_FIELD_NAME,
        datatype=DataType.SPARSE_FLOAT_VECTOR,
    )

    schema.add_field(
        field_name="text",
        datatype=DataType.VARCHAR,
        max_length=TEXT_MAX_LENGTH,
        enable_analyzer=True,
        analyzer_params={"type": "chinese"},
    )

    schema.add_field(field_name="course_id", datatype=DataType.VARCHAR, max_length=128)
    schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="start_time", datatype=DataType.DOUBLE)
    schema.add_field(field_name="end_time", datatype=DataType.DOUBLE)

    # 多模态来源追踪字段：Milvus ARRAY（不拼接字符串）
    schema.add_field(
        field_name="modalities",
        datatype=DataType.VARCHAR,
        max_length=MODALITIES_MAX_LENGTH,
    )
    schema.add_field(
        field_name="frame_ids",
        datatype=DataType.ARRAY,
        element_type=DataType.VARCHAR,
        max_capacity=ARRAY_MAX_CAPACITY,
        max_length=ARRAY_ELEMENT_MAX_LENGTH,
    )
    schema.add_field(
        field_name="frame_timestamps",
        datatype=DataType.ARRAY,
        element_type=DataType.DOUBLE,
        max_capacity=ARRAY_MAX_CAPACITY,
    )
    schema.add_field(
        field_name="asr_segment_ids",
        datatype=DataType.ARRAY,
        element_type=DataType.VARCHAR,
        max_capacity=ARRAY_MAX_CAPACITY,
        max_length=ARRAY_ELEMENT_MAX_LENGTH,
    )
    schema.add_field(field_name="ocr_covered", datatype=DataType.BOOL)
    schema.add_field(
        field_name="window_id",
        datatype=DataType.VARCHAR,
        max_length=ID_MAX_LENGTH,
    )

    schema.add_function(
        Function(
            name=BM25_FUNCTION_NAME,
            function_type=FunctionType.BM25,
            input_field_names=["text"],
            output_field_names=[SPARSE_FIELD_NAME],
        )
    )

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="vector",
        index_type="AUTOINDEX",
        metric_type="COSINE",
    )
    index_params.add_index(
        field_name=SPARSE_FIELD_NAME,
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="BM25",
    )

    client.create_collection(
        collection_name=MULTIMODAL_COLLECTION_NAME,
        schema=schema,
        index_params=index_params,
    )

    print(f"多模态集合创建成功：{MULTIMODAL_COLLECTION_NAME}")
    return True


# ==============================
# 集合可用性与读写（复用 hybrid_store 参数化实现）
# ==============================

def multimodal_index_status(client, course_id):
    """
    检索前检查多模态索引状态：集合不存在 / 该课程未建索引 / 可用。

    检查在向量化之前完成，避免在不可用的集合上浪费 Embedding 请求。
    """
    build_course_filter(course_id)

    if not client.has_collection(MULTIMODAL_COLLECTION_NAME):
        return STATUS_INDEX_UNAVAILABLE

    client.load_collection(MULTIMODAL_COLLECTION_NAME)
    rows = client.query(
        collection_name=MULTIMODAL_COLLECTION_NAME,
        filter=build_course_filter(course_id),
        output_fields=["id"],
        limit=1,
    )
    return STATUS_OK if rows else STATUS_COURSE_NOT_INDEXED


def multimodal_course_exists(client, course_id):
    """多模态集合中是否已有该课程数据（用于重复入库防护）。"""
    return bool(
        fetch_hybrid_chunk_ids(
            client,
            collection_name=MULTIMODAL_COLLECTION_NAME,
            course_filter=build_course_filter(course_id),
        )
    )


def fetch_multimodal_chunk_ids(client):
    """读取多模态集合中已存在的主键（幂等入库判断）。"""
    return fetch_hybrid_chunk_ids(
        client,
        collection_name=MULTIMODAL_COLLECTION_NAME,
        id_filter=_ALL_ID_FILTER_VARCHAR,
    )


def insert_multimodal_rows(client, rows: Iterable):
    """写入多模态集合：复用 hybrid_store 的参数化插入实现。"""
    return insert_hybrid_records(
        client, list(rows), collection_name=MULTIMODAL_COLLECTION_NAME
    )


def get_multimodal_stats(client):
    """读取多模态集合统计信息（只读）。"""
    return get_hybrid_stats(client, collection_name=MULTIMODAL_COLLECTION_NAME)
