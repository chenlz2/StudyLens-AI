"""
已有真实课程登记脚本（手动执行）

将已入库 Milvus 的两门课程登记到 MySQL courses 表：
- jsonloader_real_001
- 2_5202b3aed5

所有字段均来自真实记录，不编造数据：
- 视频路径：本地真实视频文件
- 视频时长：ffprobe 读取视频元数据
- Chunk 数量：Milvus 只读查询实际记录数
- 处理状态：completed（两门课程均已真实完成入库）

用法（在项目根目录）：
  # dry-run：只打印将写入的数据，不连接 MySQL
  & "E:\p\anda_\envs\studylens\python.exe" scripts\import_existing_courses.py --dry-run

  # 真实写入（需先执行 alembic upgrade head 建表；已存在的课程自动跳过）
  & "E:\p\anda_\envs\studylens\python.exe" scripts\import_existing_courses.py
"""
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from studylens.media.metadata import get_video_metadata
from studylens.rag.vector_store import connect_milvus, query_course_records

# 两门真实课程与各自视频文件的对应关系（已核实存在）
COURSES = [
    {"course_id": "jsonloader_real_001", "video": "data/input/JSONLoader.mp4"},
    {"course_id": "2_5202b3aed5", "video": "data/input/2.mp4"},
]


def collect_facts():
    """从真实文件和 Milvus 记录中核实每门课程的信息"""
    client = connect_milvus()
    facts = []
    try:
        for item in COURSES:
            video = PROJECT_ROOT / item["video"]
            if not video.is_file():
                raise FileNotFoundError(f"视频文件不存在：{video}")

            metadata = get_video_metadata(str(video))
            # 只读查询 Milvus，统计该课程实际 Chunk 数
            rows = query_course_records(
                client, item["course_id"], limit=10000
            )
            if not rows:
                raise ValueError(
                    f"Milvus 中未找到课程 {item['course_id']} 的记录，"
                    "请确认已完成入库"
                )

            facts.append({
                "course_id": item["course_id"],
                "name": video.stem,
                "video_path": str(video),
                "video_duration": metadata.get("duration"),
                "chunk_count": len(rows),
                "status": "completed",
            })
    finally:
        client.close()

    return facts


def main():
    parser = argparse.ArgumentParser(description="登记已有课程到 MySQL")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只展示将写入的数据，不连接 MySQL",
    )
    args = parser.parse_args()

    facts = collect_facts()
    print(json.dumps(facts, ensure_ascii=False, indent=2))

    if args.dry_run:
        print("\ndry-run：未连接 MySQL，未写入任何数据")
        return

    # 延迟导入，保证 dry-run 完全不触碰 MySQL
    from sqlalchemy import select

    from studylens.db.models import Course
    from studylens.db.session import SessionLocal

    db = SessionLocal()
    created, skipped = [], []
    try:
        for item in facts:
            exists = db.scalar(
                select(Course).where(Course.course_id == item["course_id"])
            )
            if exists:
                # 幂等：重复执行不重复创建
                skipped.append(item["course_id"])
                continue

            db.add(Course(**item))
            created.append(item["course_id"])

        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

    print(f"\n新建课程：{created or '无'}")
    print(f"已存在跳过：{skipped or '无'}")


if __name__ == "__main__":
    main()
