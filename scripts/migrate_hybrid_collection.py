"""
Milvus 混合检索 Collection 迁移脚本（默认 dry-run）

做什么：
- 只读读取旧 Collection studylens_course_chunks 的全部数据（含 Dense 向量）；
- 检查重复主键、空文本、向量维度、课程分布；
- 与 MySQL 中「已完成课程」的记录数量做对比，说明 84 与 82 的差异；
- 默认 dry-run：只打印将要写入的内容，不修改任何数据；
- 加 --execute 才真正写入新 Collection studylens_course_chunks_hybrid_v1。

不做什么：
- 不重新调用 Embedding API（直接复用旧向量）；
- 不删除、不修改旧 Collection；
- 重复执行不会产生重复记录（已存在的主键会被跳过）。

用法（项目根目录执行）：
    python scripts/migrate_hybrid_collection.py
    python scripts/migrate_hybrid_collection.py --execute
"""
import argparse
import hashlib
import sys
from collections import Counter
from pathlib import Path

# 把项目 src 加入模块搜索路径，保证直接运行脚本也能导入 studylens
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from studylens.rag.hybrid_store import (  # noqa: E402
    HYBRID_COLLECTION_NAME,
    SPARSE_FIELD_NAME,
    build_hybrid_row,
    create_hybrid_collection,
    fetch_hybrid_chunk_ids,
    fetch_source_chunks,
    get_hybrid_stats,
    insert_hybrid_records,
)
from studylens.rag.vector_store import (  # noqa: E402
    COLLECTION_NAME,
    VECTOR_DIMENSION,
    connect_milvus,
)

BATCH_SIZE = 200


def text_digest(text):
    """文本摘要，用于迁移前后内容一致性比对。"""
    return hashlib.md5((text or "").encode("utf-8")).hexdigest()


# ==============================
# 纯函数：分析 / 构造 / 校验（方便单元测试）
# ==============================

def analyze_chunks(records):
    """
    统计源数据并找出异常项。

    Returns:
        dict: 总数、课程分布、重复主键、空文本、维度错误、课程 ID 缺失
    """
    ids = [int(record["id"]) for record in records]

    duplicate_ids = sorted(
        chunk_id for chunk_id, count in Counter(ids).items() if count > 1
    )

    empty_text_ids = [
        int(record["id"]) for record in records if not record.get("text")
    ]

    bad_vector_ids = [
        int(record["id"])
        for record in records
        if len(record.get("vector") or []) != VECTOR_DIMENSION
    ]

    missing_course_ids = [
        int(record["id"]) for record in records if not record.get("course_id")
    ]

    per_course = Counter(record.get("course_id") or "" for record in records)

    return {
        "total": len(records),
        "per_course": dict(per_course),
        "duplicate_ids": duplicate_ids,
        "empty_text_ids": empty_text_ids,
        "bad_vector_ids": bad_vector_ids,
        "missing_course_ids": missing_course_ids,
        "has_blocking_issue": bool(
            duplicate_ids or empty_text_ids or bad_vector_ids or missing_course_ids
        ),
    }


def build_migration_rows(records):
    """把旧记录转换成新 Collection 的插入行（复用 hybrid_store 的规整逻辑）。"""
    return [build_hybrid_row(record) for record in records]


def verify_migration(source_records, target_records):
    """
    迁移前后一致性校验：数量、缺失主键、多余主键、文本内容。

    Returns:
        dict: 是否一致，以及缺失/多余/文本不一致的主键列表
    """
    source_map = {int(record["id"]): record for record in source_records}
    target_map = {int(record["id"]): record for record in target_records}

    missing_ids = sorted(set(source_map) - set(target_map))
    extra_ids = sorted(set(target_map) - set(source_map))

    text_mismatch_ids = [
        chunk_id
        for chunk_id in source_map
        if chunk_id in target_map
        and text_digest(source_map[chunk_id].get("text"))
        != text_digest(target_map[chunk_id].get("text"))
    ]

    return {
        "source_count": len(source_map),
        "target_count": len(target_map),
        "missing_ids": missing_ids,
        "extra_ids": extra_ids,
        "text_mismatch_ids": sorted(text_mismatch_ids),
        "consistent": (
            not missing_ids
            and not extra_ids
            and not text_mismatch_ids
            and len(source_map) == len(target_map)
        ),
    }


def fetch_completed_course_ids():
    """
    只读查询 MySQL 中已完成课程的 course_id。

    数据库不可用时返回 None，不影响 Milvus 侧的检查。
    """
    try:
        from studylens.db.models import STATUS_COMPLETED, Course
        from studylens.db.session import SessionLocal

        db = SessionLocal()
        try:
            rows = (
                db.query(Course.course_id)
                .filter(Course.status == STATUS_COMPLETED)
                .all()
            )
            return {row[0] for row in rows}
        finally:
            db.close()
    except Exception as exc:  # 数据库连不上时只提示，不中断迁移检查
        print(f"[警告] 读取 MySQL 已完成课程失败：{exc}")
        return None


def fetch_hybrid_records(client, batch_size=1000):
    """读取新 Collection 的记录（用于迁移后校验）。"""
    if not client.has_collection(HYBRID_COLLECTION_NAME):
        return []

    client.load_collection(HYBRID_COLLECTION_NAME)

    records = []
    offset = 0

    while True:
        page = client.query(
            collection_name=HYBRID_COLLECTION_NAME,
            filter="id >= 0",
            output_fields=["id", "text", "course_id"],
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


# ==============================
# 主流程
# ==============================

def run(execute=False, batch_size=BATCH_SIZE):
    """执行迁移检查；execute=True 时真正写入。"""
    client = connect_milvus()

    try:
        print(f"源 Collection：{COLLECTION_NAME}")
        print(f"目标 Collection：{HYBRID_COLLECTION_NAME}")
        print(f"稀疏字段：{SPARSE_FIELD_NAME}（由 BM25 Function 自动生成）")

        stats = get_hybrid_stats(client)
        print(f"目标 Collection 当前状态：{stats}")

        # ① 只读取源数据
        source_records = fetch_source_chunks(client)

        if not source_records:
            print("源 Collection 没有数据，迁移结束。")
            return {"status": "empty"}

        # ② 数据质量检查
        analysis = analyze_chunks(source_records)
        print("\n=== 源数据检查 ===")
        print(f"记录总数：{analysis['total']}")
        print(f"课程分布：{analysis['per_course']}")
        print(f"重复主键：{analysis['duplicate_ids'] or '无'}")
        print(f"空文本：{analysis['empty_text_ids'] or '无'}")
        print(f"向量维度异常：{analysis['bad_vector_ids'] or '无'}")
        print(f"课程 ID 缺失：{analysis['missing_course_ids'] or '无'}")

        # ③ 与 MySQL 已完成课程对比，说明数量差异
        completed = fetch_completed_course_ids()
        if completed is not None:
            extra_courses = {
                course_id: count
                for course_id, count in analysis["per_course"].items()
                if course_id not in completed
            }
            print(f"MySQL 已完成课程数：{len(completed)}")
            print(f"不在已完成课程中的 Chunk：{extra_courses or '无'}")
            print("说明：这些记录不会被删除，仍会一并迁移，仅在此提示差异。")

        # ④ 幂等：跳过目标 Collection 中已存在的主键
        existing_ids = fetch_hybrid_chunk_ids(client)
        pending_rows = [
            row for row in build_migration_rows(source_records)
            if row["id"] not in existing_ids
        ]

        print("\n=== 迁移计划 ===")
        print(f"目标已存在主键：{len(existing_ids)}")
        print(f"本次待写入：{len(pending_rows)}")
        print(f"将保留原始主键：是（auto_id=False，主键来自旧 Collection）")

        if analysis["has_blocking_issue"]:
            print("\n[中止] 源数据存在异常项，请先人工确认后再迁移。")
            return {
                "status": "blocked",
                "analysis": analysis,
            }

        # ⑤ dry-run：只打印，不写任何数据
        if not execute:
            print("\n[DRY-RUN] 未写入任何数据。确认无误后加 --execute 执行真实迁移。")
            return {
                "status": "dry_run",
                "analysis": analysis,
                "pending_count": len(pending_rows),
            }

        # ⑥ 真实迁移：先建库，再分批写入
        create_hybrid_collection(client)

        inserted = 0
        for start in range(0, len(pending_rows), batch_size):
            batch = pending_rows[start:start + batch_size]
            result = insert_hybrid_records(client, batch)
            inserted += int((result or {}).get("insert_count", 0))
            print(f"已写入 {start + len(batch)}/{len(pending_rows)}")

        print(f"\n迁移完成，累计写入 {inserted} 条。")

        # ⑦ 迁移后一致性校验
        target_records = fetch_hybrid_records(client)
        verification = verify_migration(source_records, target_records)

        print("\n=== 迁移后校验 ===")
        print(f"源数量：{verification['source_count']}")
        print(f"目标数量：{verification['target_count']}")
        print(f"缺失主键：{verification['missing_ids'] or '无'}")
        print(f"多余主键：{verification['extra_ids'] or '无'}")
        print(f"文本不一致：{verification['text_mismatch_ids'] or '无'}")
        print(f"结论：{'一致' if verification['consistent'] else '不一致，请人工核对'}")

        return {
            "status": "executed",
            "inserted": inserted,
            "verification": verification,
        }

    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(
        description="迁移旧课程 Chunk 到混合检索 Collection（默认 dry-run）"
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="真正写入新 Collection；不加该参数时只做 dry-run 检查",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"写入批次大小，默认 {BATCH_SIZE}",
    )
    args = parser.parse_args()

    if not args.execute:
        print("当前为 DRY-RUN 模式，不会写入任何数据。\n")

    run(execute=args.execute, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
