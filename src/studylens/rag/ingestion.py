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
from studylens.rag.vector_store import (
    COLLECTION_NAME,
    build_course_filter,
    connect_milvus,
    create_course_collection,
    insert_records,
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
    将一份课程转录 JSON 自动入库到 Milvus。

    完整流程：
        加载文档 → 合并切片 → 检查重复 → 生成向量 → 校验数量 →
        组装记录 → 写入 Milvus → 返回统计信息。

    Args:
        transcript_path: ASR 转录 JSON 文件路径
        course_id: 课程唯一标识，已存在时拒绝重复入库（不删除、不覆盖）

    Returns:
        dict:
            - document_count: 原始 Document 数量
            - chunk_count: 切片后的 Chunk 数量
            - inserted_count: 成功插入 Milvus 的数量
    """
    # ① 加载转录 JSON，得到原始 Document 列表
    documents = load_documents(transcript_path)

    # ② 合并相邻片段并切片，得到最终用于入库的 Chunk
    chunks = process_documents(documents)

    # ③ 连接 Milvus（用 try / finally 保证连接一定关闭）
    client = connect_milvus()
    try:
        # ④ 在调用 Embedding 之前检查课程是否已存在
        #    已存在则直接拒绝，不删除、不覆盖已有数据
        if course_exists(client, course_id):
            raise ValueError(
                f"课程 ID 已存在：{course_id}，拒绝重复入库。"
                "如需重新入库，请先手动删除该课程的数据。"
            )

        # ⑤ 提取所有 Chunk 的文本，批量生成向量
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

        # ⑧ 确保 Collection 存在（幂等，已存在则跳过），然后批量插入
        create_course_collection(client)
        result = insert_records(client, records, course_id)

        # ⑨ 统计成功插入数量并返回
        inserted_count = result["insert_count"] if result else 0

        return {
            "document_count": len(documents),
            "chunk_count": len(chunks),
            "inserted_count": inserted_count,
        }

    finally:
        # 无论成功或失败，都关闭 Milvus 连接
        client.close()
