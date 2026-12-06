"""
课程自动入库模块

把一份 ASR 转录 JSON 自动处理成向量并写入 Milvus。
全部复用 rag 包内已有的函数，不重复实现加载、切片、向量化和入库逻辑。
"""
from pathlib import Path
from typing import Union

from studylens.rag.document_loader import load_documents
from studylens.rag.chunker import process_documents
from studylens.rag.embedding import embed_documents
from studylens.rag.hybrid_store import (
    SyncError,
    hybrid_course_exists,
    write_course_chunks,
)
from studylens.rag.sync_status import record_failure
from studylens.rag.vector_store import (
    COLLECTION_NAME,
    build_course_filter,
    connect_milvus,
)


def course_exists(client, course_id: str) -> bool:
    """
    检查某个课程 ID 是否已经入库。

    在调用 Embedding 之前调用，避免重复入库浪费 API 调用。
    Collection 不存在时直接返回 False（课程不可能存在），不会抛错。
    """
    # 集合都不存在，说明还没有任何课程入库
    if not client.has_collection(COLLECTION_NAME):
        return False

    # 查询前先加载集合，保证已有集合也能正常过滤查询
    client.load_collection(COLLECTION_NAME)

    # 按 course_id 过滤查询，只取 1 条即可判断是否存在
    # 复用统一的过滤构造器，避免过滤表达式注入
    results = client.query(
        collection_name=COLLECTION_NAME,
        filter=build_course_filter(course_id),
        output_fields=["course_id"],
        limit=1,
    )
    return len(results) > 0


def ingest_course(
    transcript_path: Union[str, Path],
    course_id: str,
) -> dict:
    """
    将一份课程转录 JSON 自动入库到两个 Milvus Collection。

    完整流程：
        加载文档 → 合并切片 → 两库重复检查 → 生成向量（仅一次）→
        校验数量 → 组装记录 → 双库写入并校验 → 返回统计信息。

    Args:
        transcript_path: ASR 转录 JSON 文件路径
        course_id: 课程唯一标识，任一库已存在时拒绝重复入库

    Returns:
        dict:
            - document_count: 原始 Document 数量
            - chunk_count: 切片后的 Chunk 数量
            - inserted_count: 成功插入旧库的数量（与新库一致）
            - hybrid_inserted: 成功插入新库的数量
            - sync_status: "ok" 表示两库校验通过
    """
    # ① 加载转录 JSON，得到原始 Document 列表
    documents = load_documents(transcript_path)

    # ② 合并相邻片段并切片，得到最终用于入库的 Chunk
    chunks = process_documents(documents)

    # ③ 连接 Milvus（用 try / finally 保证连接一定关闭）
    client = connect_milvus()
    try:
        # ④ 在调用 Embedding 之前检查两个 Collection 是否已有该课程
        #    任一库已有数据都拒绝，避免重复插入或只写一半
        if course_exists(client, course_id) or hybrid_course_exists(client, course_id):
            raise ValueError(
                f"课程 ID 已存在：{course_id}，拒绝重复入库。"
                "如只有单库有数据，请先用 repair 脚本补齐，不要重复入库。"
            )

        # ⑤ 提取所有 Chunk 的文本，批量生成向量（全流程只调用一次 Embedding）
        texts = [chunk.page_content for chunk in chunks]
        vectors = embed_documents(texts)

        # ⑥ 校验文本数量与向量数量必须一致，否则不允许入库
        if len(texts) != len(vectors):
            raise ValueError(
                f"文本与向量数量不一致：文本 {len(texts)} 条，"
                f"向量 {len(vectors)} 条"
            )

        # ⑦ 组装 records：把文本、向量、元数据一一对应起来
        records = []
        for chunk, vector in zip(chunks, vectors):
            records.append({
                "text": chunk.page_content,
                "vector": vector,
                "metadata": chunk.metadata,
            })

        # ⑧ 双库写入：同一批主键写入旧库与新库，并做一致性校验
        try:
            write_result = write_course_chunks(client, records, course_id)
        except SyncError as exc:
            # 旧库已写入但新库失败：只记录待修复状态，不删除任何数据
            record_failure(course_id, str(exc), exc.detail)
            raise

        # ⑨ 统计成功插入数量并返回（两库数量已校验一致）
        return {
            "document_count": len(documents),
            "chunk_count": len(chunks),
            "inserted_count": write_result["dense_inserted"],
            "hybrid_inserted": write_result["hybrid_inserted"],
            "sync_status": "ok",
        }

    finally:
        # 无论成功或失败，都关闭 Milvus 连接
        client.close()
