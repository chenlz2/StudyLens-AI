"""
数据库模型与会话行为测试

使用 SQLite 内存库，不连接真实 MySQL，不访问 Milvus。
说明：create_all 仅用于测试内存库建表；正式环境建表统一走 Alembic 迁移。
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from sqlalchemy import create_engine, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from studylens.db.models import (
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_PARTIAL,
    STATUS_PENDING,
    STATUS_RUNNING,
    Course,
    ProcessingTask,
)
from studylens.db.session import Base


class DBTestBase(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite+pysqlite:///:memory:")
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine, expire_on_commit=False)
        self.db = self.Session()

    def tearDown(self):
        self.db.close()
        self.engine.dispose()

    def make_course(self, course_id="course_001"):
        return Course(
            course_id=course_id,
            name="测试课程",
            video_path="data/input/a.mp4",
        )


class TestCourseModel(DBTestBase):
    """courses 表"""

    def test_defaults_and_timestamps(self):
        self.db.add(self.make_course())
        self.db.commit()

        course = self.db.scalar(select(Course))
        self.assertIsNotNone(course.id)
        self.assertEqual(course.status, STATUS_PENDING)
        self.assertEqual(course.chunk_count, 0)
        self.assertIsNone(course.video_duration)
        self.assertIsNotNone(course.created_at)
        self.assertIsNotNone(course.updated_at)

    def test_course_id_unique(self):
        self.db.add(self.make_course("dup_001"))
        self.db.commit()

        self.db.add(self.make_course("dup_001"))
        with self.assertRaises(IntegrityError):
            self.db.commit()

        # 唯一约束冲突后回滚，已有数据不受影响
        self.db.rollback()
        courses = self.db.scalars(select(Course)).all()
        self.assertEqual(len(courses), 1)

    def test_rollback_discards_changes(self):
        course = self.make_course()
        self.db.add(course)
        self.db.commit()

        course.name = "未提交的新名字"
        self.db.rollback()

        self.assertEqual(course.name, "测试课程")


class TestProcessingTaskModel(DBTestBase):
    """processing_tasks 表"""

    def test_all_status_values_and_relationship(self):
        course = self.make_course()
        self.db.add(course)
        self.db.commit()

        statuses = [
            STATUS_PENDING,
            STATUS_RUNNING,
            STATUS_COMPLETED,
            STATUS_FAILED,
            STATUS_PARTIAL,
        ]
        for status in statuses:
            self.db.add(ProcessingTask(course_id=course.id, status=status))
        self.db.commit()

        self.db.refresh(course)
        self.assertEqual(len(course.tasks), 5)
        self.assertEqual(
            {task.status for task in course.tasks}, set(statuses)
        )
        self.assertIs(course.tasks[0].course, course)

    def test_failure_fields(self):
        course = self.make_course()
        self.db.add(course)
        self.db.commit()

        task = ProcessingTask(
            course_id=course.id,
            status=STATUS_FAILED,
            stage="ingest",
            error="Embedding 服务异常",
        )
        self.db.add(task)
        self.db.commit()

        saved = self.db.scalar(select(ProcessingTask))
        self.assertEqual(saved.stage, "ingest")
        self.assertEqual(saved.error, "Embedding 服务异常")
        self.assertIsNone(saved.started_at)
        self.assertIsNone(saved.finished_at)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
