"""
只读导出已完成课程的全部 Chunk，供人工标注 RAG 评估数据集。

复用 vector_store 中的连接与查询函数：
- 只做 query，不做 insert / delete / flush；
- 不返回 vector 字段，避免导出大体积向量；
- 导出某门课程的全部 Chunk，而不是 Top-K 检索结果，保证人工标注范围完整。

用法（项目根目录执行）：
    python scripts/export_eval_chunks.py
    python scripts/export_eval_chunks.py --course-id jsonloader_real_001 --course-id 2_5202b3aed5
    python scripts/export_eval_chunks.py --output data/evaluation/chunks_export.json
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# 把项目 src 加入模块搜索路径，保证直接运行脚本也能导入 studylens
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from studylens.db.models import STATUS_COMPLETED, Course  # noqa: E402
from studylens.db.session import SessionLocal  # noqa: E402
from studylens.rag.vector_store import (  # noqa: E402
    COLLECTION_NAME,
    connect_milvus,
    query_course_records,
)

# 单门课程一次查询的上限。真实视频课程 Chunk 数量通常远小于此值；
# 若返回数量恰好等于该上限，会在结果中标记 truncated，提醒人工复核。
EXPORT_LIMIT = 5000


def fetch_completed_courses():
    """查询所有已完成课程（只读，不提交事务）。"""
    db = SessionLocal()
    try:
        rows = (
            db.query(Course)
            .filter(Course.status == STATUS_COMPLETED)
            .order_by(Course.id)
            .all()
        )
        return [{"course_id": c.course_id, "name": c.name} for c in rows]
    finally:
        db.close()


def export_course_chunks(client, course_id, limit=EXPORT_LIMIT):
    """导出指定课程的全部 Chunk（只读）。"""
    records = query_course_records(client, course_id, limit=limit)

    chunks = []
    for record in records:
        chunks.append({
            # Milvus INT64 主键统一转字符串，与评估/检索口径保持一致
            "id": str(record.get("id")),
            "text": record.get("text"),
            "source": record.get("source"),
            "start_time": record.get("start_time"),
            "end_time": record.get("end_time"),
        })

    return {
        "course_id": course_id,
        "chunk_count": len(chunks),
        "truncated": len(chunks) >= limit,
        "chunks": chunks,
    }


def main():
    parser = argparse.ArgumentParser(description="导出已完成课程的全部 Chunk 用于评估标注")
    parser.add_argument(
        "--course-id",
        action="append",
        default=None,
        help="只导出指定课程（可多次传入）；不传则导出全部已完成课程",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "data" / "evaluation" / "chunks_export.json"),
        help="导出文件路径",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=EXPORT_LIMIT,
        help=f"单课程查询上限，默认 {EXPORT_LIMIT}",
    )
    args = parser.parse_args()

    if args.course_id:
        courses = [{"course_id": cid, "name": cid} for cid in args.course_id]
    else:
        courses = fetch_completed_courses()

    client = connect_milvus()
    exported = []
    total_chunks = 0
    try:
        for course in courses:
            result = export_course_chunks(client, course["course_id"], limit=args.limit)
            result["name"] = course["name"]
            exported.append(result)
            total_chunks += result["chunk_count"]
            flag = " [TRUNCATED]" if result["truncated"] else ""
            print(f"{course['course_id']}: {result['chunk_count']} chunks{flag}")
    finally:
        client.close()

    report = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "collection": COLLECTION_NAME,
        "total_courses": len(exported),
        "total_chunks": total_chunks,
        "courses": exported,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n已导出 {len(exported)} 门课程、{total_chunks} 个 Chunk")
    print(f"文件：{output_path}")


if __name__ == "__main__":
    main()
