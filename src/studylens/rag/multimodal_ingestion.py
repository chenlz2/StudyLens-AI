"""
多模态切片入库计划与预算（P4.1）

只做纯计算与结构校验，不连接 Milvus、不调用 Embedding：
- dry-run 报告：切片数量、文本字节、主键唯一性、metadata 完整性、批次与 token 估算；
- 真实执行前的预算守卫：批次数量必须落在显式授权上限内；
- 已有主键会从待写入计划中剔除，避免重复入库。

token 估算为字符启发式（中日韩字符按 1 token、其余非空白按 4 字符 1 token），
只用于预算量级判断，不作为计费依据。
"""
import math

from studylens.rag.multimodal_store import (
    multimodal_chunk_id,
    validate_chunk_for_ingestion,
)

# 与 embedding.embed_documents 的批次上限保持一致
DEFAULT_BATCH_SIZE = 10


def estimate_tokens(text) -> int:
    """按字符类型估算 token 数（中文字符 1 token，其它字符 4 字符 1 token）。"""
    if not isinstance(text, str) or not text:
        return 0

    cjk = 0
    other = 0
    for char in text:
        if char.isspace():
            continue
        if "\u4e00" <= char <= "\u9fff" or "\u3000" <= char <= "\u303f" or "\uff00" <= char <= "\uffef":
            cjk += 1
        else:
            other += 1

    return cjk + math.ceil(other / 4)


def assign_chunk_ids(course_id, chunks) -> list:
    """按切片顺序分配可人工核验的主键（course_id:mmNNNN）。"""
    return [
        multimodal_chunk_id(course_id, index)
        for index, _ in enumerate(chunks)
    ]


def _modality_breakdown(chunks) -> dict:
    """统计纯 ASR / 含画面 / 纯画面切片数量（按 metadata.modalities 判定）。"""
    asr_only = 0
    ocr_only = 0
    fused = 0
    unknown = 0

    for chunk in chunks:
        parts = [
            part
            for part in str((chunk.get("metadata") or {}).get("modalities") or "").split("+")
            if part
        ]
        if parts == ["asr"]:
            asr_only += 1
        elif parts == ["ocr"]:
            ocr_only += 1
        elif "asr" in parts and "ocr" in parts:
            fused += 1
        else:
            unknown += 1

    return {
        "asr_only": asr_only,
        "ocr_only": ocr_only,
        "fused": fused,
        "unknown": unknown,
    }


def build_ingestion_plan(chunks, course_id, batch_size=DEFAULT_BATCH_SIZE, existing_ids=None):
    """
    生成入库计划（dry-run 与真实执行共用）。

    Args:
        chunks: 融合切片列表（page_content + metadata）
        course_id: 课程唯一标识
        batch_size: Embedding 单批上限，1-10
        existing_ids: 集合中已存在的主键集合（真实执行时用于跳过，避免重复入库）

    Returns:
        dict：可直接作为 dry-run 报告输出
    """
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or not 1 <= batch_size <= 10:
        raise ValueError("batch_size 必须在 1 到 10 之间")

    chunks = list(chunks or [])
    existing_ids = {str(value) for value in (existing_ids or ())}
    chunk_ids = assign_chunk_ids(course_id, chunks)

    issues = []
    total_bytes = 0
    max_bytes = 0
    total_tokens = 0
    frame_ids = set()
    frame_timestamps = []

    for index, (chunk_id, chunk) in enumerate(zip(chunk_ids, chunks)):
        chunk_issues = validate_chunk_for_ingestion(chunk, index=index)
        if chunk_issues:
            issues.append({"index": index, "chunk_id": chunk_id, "issues": chunk_issues})

        text = chunk.get("page_content") or ""
        byte_length = len(text.encode("utf-8"))
        total_bytes += byte_length
        max_bytes = max(max_bytes, byte_length)
        total_tokens += estimate_tokens(text)

        metadata = chunk.get("metadata") or {}
        for frame_id in metadata.get("frame_ids") or []:
            frame_ids.add(str(frame_id))
        frame_timestamps.extend(metadata.get("frame_timestamps") or [])

    duplicate_ids = sorted(
        {chunk_id for chunk_id in chunk_ids if chunk_ids.count(chunk_id) > 1}
    )
    pending_ids = [chunk_id for chunk_id in chunk_ids if chunk_id not in existing_ids]
    batch_count = math.ceil(len(pending_ids) / batch_size) if pending_ids else 0

    return {
        "course_id": course_id,
        "chunk_count": len(chunks),
        "pending_count": len(pending_ids),
        "skipped_existing": len(chunk_ids) - len(pending_ids),
        "total_bytes": total_bytes,
        "max_chunk_bytes": max_bytes,
        "estimated_tokens": total_tokens,
        "batch_size": batch_size,
        "batch_count": batch_count,
        "embedding_requests": batch_count,
        "modalities": _modality_breakdown(chunks),
        "ocr_frame_count": len(frame_ids),
        "ocr_first_timestamp": min(frame_timestamps) if frame_timestamps else None,
        "ocr_last_timestamp": max(frame_timestamps) if frame_timestamps else None,
        "duplicate_chunk_ids": duplicate_ids,
        "issue_count": len(issues),
        "issues": issues,
        "ready": not issues and not duplicate_ids and bool(chunks),
    }


def assert_within_budget(plan, max_embedding_requests):
    """
    预算守卫：预计 Embedding 请求数超过授权上限时直接拒绝执行。

    放在调用 Embedding 之前，避免 SDK 重试或分批逻辑绕过授权上限。
    """
    if not isinstance(max_embedding_requests, int) or max_embedding_requests <= 0:
        raise ValueError("max_embedding_requests 必须是大于 0 的整数")

    planned = int(plan.get("embedding_requests") or 0)
    if planned > max_embedding_requests:
        raise ValueError(
            f"预计 Embedding 请求 {planned} 次，超过授权上限 {max_embedding_requests} 次，已中止"
        )
    return planned
