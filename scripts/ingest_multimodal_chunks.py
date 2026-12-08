"""
多模态切片入库脚本（dry-run 优先，P4.1）

默认只做 dry-run：不连接 Milvus、不调用 Embedding，只输出入库计划与预算。
真实执行必须显式加 --execute，并受 --max-embedding-requests 预算上限保护。

用法（项目根目录）：
    # dry-run：统计切片、字节、批次与 token 估算
    python scripts/ingest_multimodal_chunks.py

    # 指定融合结果文件
    python scripts/ingest_multimodal_chunks.py \
        --chunks data/fusion/jsonloader_real_001/fusion_chunks.json \
        --course-id jsonloader_real_001 --output data/fusion/jsonloader_real_001/ingest_plan.json

    # 真实入库（需要显式授权；会创建集合、调用 Embedding）
    python scripts/ingest_multimodal_chunks.py --execute --max-embedding-requests 5
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from studylens.rag.embedding import embed_documents  # noqa: E402
from studylens.rag.multimodal_ingestion import (  # noqa: E402
    DEFAULT_BATCH_SIZE,
    assert_within_budget,
    build_ingestion_plan,
)
from studylens.rag.multimodal_store import (  # noqa: E402
    MULTIMODAL_COLLECTION_NAME,
    build_multimodal_row,
    create_multimodal_collection,
    fetch_multimodal_chunk_ids,
    get_multimodal_stats,
    insert_multimodal_rows,
    multimodal_course_exists,
)
from studylens.rag.vector_store import connect_milvus  # noqa: E402

DEFAULT_CHUNKS = ROOT / "data" / "fusion" / "jsonloader_real_001" / "fusion_chunks.json"
DEFAULT_COURSE_ID = "jsonloader_real_001"


def load_chunks(path):
    """读取融合切片（list[{page_content, metadata}]），不做任何内容改写"""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, list):
        raise ValueError(f"融合切片文件格式错误，应为 list：{path}")

    return data


def run_dry_run(chunks, course_id, batch_size):
    """dry-run：不连接任何外部服务"""
    plan = build_ingestion_plan(chunks, course_id, batch_size=batch_size)
    plan["mode"] = "dry_run"
    plan["collection"] = MULTIMODAL_COLLECTION_NAME
    return plan


def run_execute(chunks, course_id, batch_size, max_embedding_requests):
    """真实入库：创建集合 → 跳过已存在主键 → 预算守卫 → Embedding → 写入 → 校验"""
    client = connect_milvus()
    try:
        created = create_multimodal_collection(client)
        existing = fetch_multimodal_chunk_ids(client)

        plan = build_ingestion_plan(
            chunks, course_id, batch_size=batch_size, existing_ids=existing
        )
        plan["mode"] = "execute"
        plan["collection"] = MULTIMODAL_COLLECTION_NAME
        plan["collection_created"] = created

        if plan["issue_count"] or plan["duplicate_chunk_ids"]:
            raise ValueError("切片校验未通过，已中止入库（不写入任何数据）")

        if multimodal_course_exists(client, course_id):
            raise ValueError(
                f"课程 {course_id} 已存在于 {MULTIMODAL_COLLECTION_NAME}，拒绝重复入库"
            )

        # 预算守卫在调用 Embedding 之前执行
        assert_within_budget(plan, max_embedding_requests)

        pending = [
            (index, chunk)
            for index, chunk in enumerate(chunks)
            if f"{course_id}:mm{index:04d}" not in {str(value) for value in existing}
        ]

        if not pending:
            plan["inserted_count"] = 0
            return plan

        vectors = embed_documents(
            [chunk["page_content"] for _, chunk in pending],
            batch_size=batch_size,
            max_retries=0,
        )
        if len(vectors) != len(pending):
            raise ValueError(
                f"文本与向量数量不一致：文本 {len(pending)} 条，向量 {len(vectors)} 条"
            )

        rows = [
            build_multimodal_row(chunk, f"{course_id}:mm{index:04d}", vector)
            for (index, chunk), vector in zip(pending, vectors)
        ]

        result = insert_multimodal_rows(client, rows)
        plan["inserted_count"] = int((result or {}).get("insert_count", 0))
        plan["stats"] = get_multimodal_stats(client)
        return plan
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description="多模态切片入库（默认 dry-run）")
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS), help="融合切片 JSON 路径")
    parser.add_argument("--course-id", default=DEFAULT_COURSE_ID, help="课程唯一标识")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Embedding 单批条数，默认 {DEFAULT_BATCH_SIZE}（上限 10）",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="真实执行：会创建集合并调用 Embedding，需要显式授权",
    )
    parser.add_argument(
        "--max-embedding-requests",
        type=int,
        default=0,
        help="真实执行时允许的最大 Embedding 请求数（预算守卫）",
    )
    parser.add_argument("--output", default=None, help="把计划写入 JSON 文件")
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)

    if args.execute:
        if args.max_embedding_requests <= 0:
            parser.error("--execute 必须同时指定 --max-embedding-requests 预算上限")
        plan = run_execute(
            chunks, args.course_id, args.batch_size, args.max_embedding_requests
        )
    else:
        plan = run_dry_run(chunks, args.course_id, args.batch_size)

    text = json.dumps(plan, ensure_ascii=False, indent=2)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as handle:
            handle.write(text)
        print(f"计划已保存：{output_path}")
    print(text)


if __name__ == "__main__":
    main()
