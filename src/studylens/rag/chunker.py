
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# 合并时需要累加的列表型 metadata（OCR 帧、ASR 片段等来源追踪字段）
_LIST_METADATA_KEYS = ("frame_ids", "frame_timestamps", "segment_ids", "asr_segment_ids")


def _merge_metadata(group_meta: dict, doc_meta: dict):
    """把后一个 Document 的来源追踪字段合并进当前组，避免合并时丢失 OCR/ASR 溯源"""
    for key in _LIST_METADATA_KEYS:
        values = doc_meta.get(key)
        if not isinstance(values, list):
            continue
        existing = group_meta.setdefault(key, [])
        for value in values:
            if value not in existing:
                existing.append(value)

    # 只要组内任一文档有画面覆盖，合并后仍标记为有 OCR 覆盖
    if doc_meta.get("ocr_covered"):
        group_meta["ocr_covered"] = True

    # 模态取并集（asr / ocr）
    parts = [part for part in str(group_meta.get("modalities") or "").split("+") if part]
    for part in str(doc_meta.get("modalities") or "").split("+"):
        if part and part not in parts:
            parts.append(part)
    if parts:
        group_meta["modalities"] = "+".join(parts)


def _course_changed(group_meta: dict, doc_meta: dict) -> bool:
    """不同课程的文档不得合并到同一组，避免跨课程混切"""
    group_course = group_meta.get("course_id")
    return group_course is not None and doc_meta.get("course_id") != group_course


def merge_documents(
    documents: list[Document],
    merge_size: int = 500
):
    """
    合并相邻 Document，保留来源、时间范围与多模态追踪字段。
    """

    merged_documents = []

    current_texts = []
    current_length = 0
    group_meta = None

    def flush():
        """把当前累积的文本落成一个合并 Document"""
        nonlocal current_texts, current_length, group_meta
        if not current_texts:
            return
        merged_documents.append(
            Document(
                page_content="\n".join(current_texts),
                metadata=dict(group_meta),
            )
        )
        current_texts = []
        current_length = 0
        group_meta = None

    for doc in documents:

        text = doc.page_content
        meta = doc.metadata or {}

        # 跨课程时强制断开，避免不同课程被混进同一个 chunk
        if group_meta is not None and _course_changed(group_meta, meta):
            flush()

        if current_length + len(text) > merge_size and current_texts:
            flush()

        if group_meta is None:
            # 第一段直接沿用其 metadata，保持纯 ASR 流程输出结构不变
            group_meta = dict(meta)
        else:
            _merge_metadata(group_meta, meta)
            group_meta["end_time"] = meta.get("end_time", group_meta.get("end_time"))

        current_texts.append(text)
        current_length += len(text)

    # 保存最后一组
    flush()

    return merged_documents


def split_documents(
    documents: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 50
):
    """
    使用 RecursiveCharacterTextSplitter 切分 Document。
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks = splitter.split_documents(documents)

    return chunks


def process_documents(documents: list[Document],
                      chunk_size: int = 500,
                      chunk_overlap: int = 50):
    """完整文本处理流程：合并 + 切片"""

    merged_documents = merge_documents(documents)

    chunks = split_documents(merged_documents, chunk_size, chunk_overlap)

    return chunks
