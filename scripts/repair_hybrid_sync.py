"""
按 course_id 修复双库同步（默认 dry-run）

背景：
    写入流程先写旧 Collection，再写新 Collection。若新库写入或校验失败，
    旧库数据会保留，此时需要把新库缺失的记录补齐。

本脚本做什么：
- 对比同一 course_id 在旧库/新库中的主键；
- 只补齐新库缺失的记录，直接复用旧库的向量与主键，不重新 Embedding；
- 不删除任何数据；重复主键只报告，需人工确认后再处理；
- 修复成功后清除 data/sync/pending_sync.json 中该课程的失败记录。

用法（项目根目录执行）：
    python scripts/repair_hybrid_sync.py --course-id jsonloader_real_001
    python scripts/repair_hybrid_sync.py --course-id jsonloader_real_001 --execute
    python scripts/repair_hybrid_sync.py --all
"""
import argparse
import sys
from pathlib import Path

# 把项目 src 加入模块搜索路径，保证直接运行脚本也能导入 studylens
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from studylens.rag.hybrid_store import (  # noqa: E402
    HYBRID_COLLECTION_NAME,
    build_hybrid_row,
    create_hybrid_collection,
    diff_chunk_ids,
    fetch_course_chunk_ids,
    insert_hybrid_records,
    verify_course_sync,
)
from studylens.rag.sync_status import clear_failure, load_ledger  # noqa: E402
from studylens.rag.vector_store import COLLECTION_NAME, connect_milvus  # noqa: E402

BATCH_SIZE = 200


def fetch_course_rows(client, course_id, batch_size=BATCH_SIZE):
    """按课程读取旧库完整记录（含向量），只用 query，不写库。"""
    records = []
    offset = 0

    while True:
        page = client.query(
            collection_name=COLLECTION_NAME,
            filter=f'course_id == "{course_id}"',
            output_fields=[
                "id", "vector", "text", "course_id",
                "source", "start_time", "end_time",
            ],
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


def build_repair_rows(source_rows, missing_ids):
    """把缺失主键对应的旧记录转换成新库插入行（纯函数，便于测试）。"""
    missing = set(int(chunk_id) for chunk_id in missing_ids)
    return [
        build_hybrid_row(row)
        for row in source_rows
        if int(row["id"]) in missing
    ]


def repair_course(client, course_id, execute=False):
    """修复单门课程，返回检查/修复结果。"""
    dense_ids = fetch_course_chunk_ids(client, course_id, COLLECTION_NAME)

    if not dense_ids:
        return {
            "course_id": course_id,
            "status": "not_in_dense",
            "message": "旧库没有该课程数据，无法补齐",
        }

    diff = diff_chunk_ids(
        dense_ids,
        fetch_course_chunk_ids(client, course_id, HYBRID_COLLECTION_NAME),
    )

    print(f"\n=== {course_id} ===")
    print(f"旧库：{diff['dense_count']} 条（唯一 {diff['dense_unique']}）")
    print(f"新库：{diff['hybrid_count']} 条（唯一 {diff['hybrid_unique']}）")
    print(f"新库缺失：{diff['missing_ids'] or '无'}")
    print(f"新库多余：{diff['extra_ids'] or '无'}")
    print(f"旧库重复主键：{diff['duplicate_dense_ids'] or '无'}")
    print(f"新库重复主键：{diff['duplicate_hybrid_ids'] or '无'}")

    if diff["duplicate_dense_ids"] or diff["duplicate_hybrid_ids"]:
        return {
            "course_id": course_id,
            "status": "needs_manual_check",
            "message": "存在重复主键，脚本不会自动删除，请人工确认",
            "diff": diff,
        }

    if not diff["missing_ids"]:
        return {"course_id": course_id, "status": "already_consistent", "diff": diff}

    if not execute:
        return {
            "course_id": course_id,
            "status": "dry_run",
            "would_insert": len(diff["missing_ids"]),
            "diff": diff,
        }

    # 复用旧库向量与主键补齐，绝不重新 Embedding
    source_rows = fetch_course_rows(client, course_id)
    rows = build_repair_rows(source_rows, diff["missing_ids"])

    if len(rows) != len(diff["missing_ids"]):
        return {
            "course_id": course_id,
            "status": "source_mismatch",
            "message": "旧库缺少部分向量的记录，无法补齐",
            "expected": len(diff["missing_ids"]),
            "found": len(rows),
        }

    create_hybrid_collection(client)
    insert_hybrid_records(client, rows)

    verification = verify_course_sync(client, course_id)
    print(f"修复后一致：{verification['consistent']}")

    if verification["consistent"]:
        clear_failure(course_id)

    return {
        "course_id": course_id,
        "status": "repaired" if verification["consistent"] else "verify_failed",
        "inserted": len(rows),
        "diff": verification,
    }


def resolve_courses(args):
    """确定要处理的课程列表。"""
    if args.course_id:
        return list(dict.fromkeys(args.course_id))

    if args.all:
        client = connect_milvus()
        try:
            rows = client.query(
                collection_name=COLLECTION_NAME,
                filter="id >= 0",
                output_fields=["course_id"],
                limit=16384,
            )
        finally:
            client.close()
        return sorted({row["course_id"] for row in rows})

    # 默认：处理台账中记录的失败课程
    return sorted(load_ledger(args.ledger).keys())


def main():
    parser = argparse.ArgumentParser(description="按课程修复新旧 Collection 同步（默认 dry-run）")
    parser.add_argument("--course-id", action="append", default=None, help="要修复的课程，可多次传入")
    parser.add_argument("--all", action="store_true", help="检查旧库所有课程")
    parser.add_argument("--execute", action="store_true", help="真正写入新库；不加时只做 dry-run")
    parser.add_argument("--ledger", default=None, help="同步失败台账路径")
    args = parser.parse_args()

    courses = resolve_courses(args)

    if not courses:
        print("没有需要修复的课程（台账为空）。可用 --course-id 或 --all 指定。")
        return

    print("待检查课程：", courses)
    print("模式：", "EXECUTE（会写入新库）" if args.execute else "DRY-RUN（不写入）")

    client = connect_milvus()
    try:
        results = [repair_course(client, cid, execute=args.execute) for cid in courses]
    finally:
        client.close()

    print("\n=== 汇总 ===")
    for item in results:
        print(f"{item['course_id']}: {item['status']}")


if __name__ == "__main__":
    main()
