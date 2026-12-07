"""
视频上传、后台任务与视频播放测试

隔离措施：
- SQLite 内存库替换真实 MySQL（含后台执行器的 SessionLocal）
- 上传/播放根目录替换为临时目录
- get_video_metadata 与 process_video 全部 Mock，不调用 ffprobe/Whisper/
  Embedding/Milvus
注意：TestClient 会等待 BackgroundTasks 执行完才返回，
这里验证的是状态流转正确性，不代表真实 HTTP 的后台执行耗时。
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import studylens.tasks as tasks_module
from studylens.db.models import Course, ProcessingTask
from studylens.db.session import Base, get_db
from studylens.main import app

engine = create_engine(
    "sqlite+pysqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSession = sessionmaker(bind=engine, expire_on_commit=False)


def override_get_db():
    db = TestingSession()
    try:
        yield db
    finally:
        db.close()


COMPLETED_RESULT = {
    "status": "completed",
    "stage": "done",
    "chunk_count": 7,
    "inserted_count": 7,
    "document_count": 3,
    "warning": None,
    "error": None,
}


class FeatureTestBase(unittest.TestCase):
    """公共脚手架：临时目录 + SQLite + Mock Pipeline/元数据"""

    def setUp(self):
        Base.metadata.drop_all(engine)
        Base.metadata.create_all(engine)
        # 在用例内安装覆盖，避免多个测试模块导入时互相覆盖全局依赖
        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)
        self.db = TestingSession()

        self.tmp = tempfile.TemporaryDirectory()
        self.upload_root = Path(self.tmp.name) / "uploads"
        self.input_root = Path(self.tmp.name) / "input"
        self.upload_root.mkdir()
        self.input_root.mkdir()

        self._patches = [
            patch.multiple(
                "studylens.api.uploads",
                UPLOAD_ROOT=self.upload_root,
                VIDEO_INPUT_ROOT=self.input_root,
            ),
            patch(
                "studylens.api.courses.get_video_metadata",
                return_value={"duration": 12.5, "has_audio": True},
            ),
            patch("studylens.tasks.SessionLocal", TestingSession),
            patch(
                "studylens.pipeline.process_video",
                return_value=dict(COMPLETED_RESULT),
            ),
            patch.dict(os.environ, {"MAX_ACTIVE_TASKS": "5"}),
        ]
        for item in self._patches:
            item.start()

    def tearDown(self):
        patch.stopall()
        app.dependency_overrides.pop(get_db, None)
        self.db.close()
        self.tmp.cleanup()

    # ---- 工具方法 ----

    def post_upload(self, filename="lesson.mp4", content=b"fake-video", name=None):
        data = {} if name is None else {"name": name}
        return self.client.post(
            "/api/courses/upload",
            files={"file": (filename, content, "video/mp4")},
            data=data,
        )

    def seed_course_task(self, status="pending", video_path="data/input/x.mp4"):
        course = Course(
            course_id=f"seed_{self.db.query(Course).count()}",
            name="种子课程",
            video_path=video_path,
            status="pending",
        )
        task = ProcessingTask(course=course, status=status)
        self.db.add(course)
        self.db.add(task)
        self.db.commit()
        self.db.refresh(course)
        self.db.refresh(task)
        return course, task

    def get_course(self, course_id):
        return self.db.scalar(
            select(Course).where(Course.course_id == course_id)
        )


class TestUploadFlow(FeatureTestBase):
    """POST /api/courses/upload"""

    def test_upload_success_and_background_completed(self):
        response = self.post_upload(name="第一课")

        self.assertEqual(response.status_code, 202)
        body = response.json()
        self.assertIn("course_id", body)
        self.assertIn("task_id", body)
        self.assertEqual(body["status"], "pending")

        course = self.get_course(body["course_id"])
        self.assertIsNotNone(course)
        self.assertEqual(course.name, "第一课")
        self.assertEqual(course.video_duration, 12.5)

        # 文件保存在独立课程目录，文件名为服务端生成
        saved = Path(course.video_path)
        self.assertTrue(saved.is_file())
        self.assertTrue(saved.is_relative_to(self.upload_root))
        self.assertTrue(saved.name.startswith(body["course_id"]))

        # TestClient 会等待后台任务完成：校验真实状态落库
        task = self.db.get(ProcessingTask, body["task_id"])
        self.assertEqual(task.status, "completed")
        self.assertEqual(task.stage, "done")
        self.assertIsNotNone(task.started_at)
        self.assertIsNotNone(task.finished_at)
        self.assertEqual(course.status, "completed")
        self.assertEqual(course.chunk_count, 7)

    def test_upload_default_name_from_filename(self):
        response = self.post_upload(filename="my lesson.mp4")

        self.assertEqual(response.status_code, 202)
        course = self.get_course(response.json()["course_id"])
        self.assertEqual(course.name, "my lesson")

    def test_invalid_extension_rejected(self):
        response = self.post_upload(filename="notes.txt")

        self.assertEqual(response.status_code, 400)
        self.assertEqual(list(self.upload_root.iterdir()), [])
        self.assertEqual(self.db.query(Course).count(), 0)

    def test_empty_file_rejected(self):
        response = self.post_upload(content=b"")

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "上传文件为空")
        self.assertEqual(list(self.upload_root.iterdir()), [])

    def test_oversize_file_rejected(self):
        with patch.dict(os.environ, {"UPLOAD_MAX_MB": "0"}):
            response = self.post_upload(content=b"x" * 2048)

        self.assertEqual(response.status_code, 413)
        self.assertEqual(list(self.upload_root.iterdir()), [])

    def test_dangerous_filename_neutralized(self):
        response = self.post_upload(filename="../../evil.mp4")

        self.assertEqual(response.status_code, 202)
        course = self.get_course(response.json()["course_id"])
        saved = Path(course.video_path)
        # 实际保存位置仍在授权目录内，客户端路径未生效
        self.assertTrue(saved.is_relative_to(self.upload_root))
        self.assertNotIn("..", saved.parts)
        self.assertEqual(course.name, "evil")

    def test_metadata_failure_cleans_up(self):
        with patch(
            "studylens.api.courses.get_video_metadata",
            side_effect=RuntimeError("ffprobe error"),
        ):
            response = self.post_upload()

        self.assertEqual(response.status_code, 400)
        self.assertEqual(list(self.upload_root.iterdir()), [])
        self.assertEqual(self.db.query(Course).count(), 0)

    def test_no_audio_rejected(self):
        with patch(
            "studylens.api.courses.get_video_metadata",
            return_value={"duration": 5.0, "has_audio": False},
        ):
            response = self.post_upload()

        self.assertEqual(response.status_code, 400)
        self.assertIn("音轨", response.json()["detail"])
        self.assertEqual(list(self.upload_root.iterdir()), [])

    def test_db_failure_triggers_file_compensation(self):
        def failing_get_db():
            db = TestingSession()

            def bad_commit():
                raise SQLAlchemyError("simulated commit failure")

            db.commit = bad_commit
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = failing_get_db
        try:
            response = self.post_upload()
        finally:
            app.dependency_overrides[get_db] = override_get_db

        self.assertEqual(response.status_code, 500)
        # 数据库失败时已保存的文件被补偿清理
        self.assertEqual(list(self.upload_root.iterdir()), [])

    def test_queue_limit_returns_429(self):
        self.seed_course_task(status="running")

        with patch.dict(os.environ, {"MAX_ACTIVE_TASKS": "1"}):
            response = self.post_upload()

        self.assertEqual(response.status_code, 429)


class TestBackgroundRunner(FeatureTestBase):
    """run_processing_task 直接调用（不经 HTTP）"""

    def run_task(self, task, course):
        tasks_module.run_processing_task(task.id, course.course_id)

    def test_duplicate_execution_protection(self):
        course, task = self.seed_course_task()

        with patch(
            "studylens.pipeline.process_video",
            return_value=dict(COMPLETED_RESULT),
        ) as mock_pipeline:
            self.run_task(task, course)
            self.run_task(task, course)  # 第二次应被原子认领拒绝

        self.assertEqual(mock_pipeline.call_count, 1)
        self.db.refresh(task)
        self.assertEqual(task.status, "completed")

    def test_failed_result_and_error_sanitized(self):
        course, task = self.seed_course_task()
        failed = {
            "status": "failed",
            "stage": "ingest",
            "error": "AuthenticationError: bad key sk-abc123456789xyz",
        }

        with patch("studylens.pipeline.process_video", return_value=failed):
            self.run_task(task, course)

        self.db.refresh(task)
        self.db.refresh(course)
        self.assertEqual(task.status, "failed")
        self.assertEqual(course.status, "failed")
        self.assertEqual(task.stage, "ingest")
        self.assertIn("sk-***", task.error)
        self.assertNotIn("sk-abc123456789xyz", task.error)
        self.assertIsNotNone(task.finished_at)

    def test_partial_result_marks_partial(self):
        course, task = self.seed_course_task()
        partial = {
            "status": "partial",
            "stage": "done",
            "chunk_count": 10,
            "inserted_count": 5,
            "warning": "仅成功插入 5/10 条",
        }

        with patch("studylens.pipeline.process_video", return_value=partial):
            self.run_task(task, course)

        self.db.refresh(task)
        self.db.refresh(course)
        self.assertEqual(task.status, "partial")
        self.assertEqual(course.status, "partial")
        self.assertEqual(course.chunk_count, 10)
        self.assertIn("5/10", task.error)

    def test_skipped_existing_not_marked_completed(self):
        course, task = self.seed_course_task()
        skipped = {"status": "skipped_existing", "stage": "check_existing"}

        with patch("studylens.pipeline.process_video", return_value=skipped):
            self.run_task(task, course)

        self.db.refresh(task)
        self.assertEqual(task.status, "partial")
        self.assertNotEqual(task.status, "completed")
        self.assertIn("人工核查", task.error)

    def test_pipeline_exception_caught(self):
        course, task = self.seed_course_task()

        with patch(
            "studylens.pipeline.process_video",
            side_effect=ValueError("unexpected boom"),
        ):
            self.run_task(task, course)

        self.db.refresh(task)
        self.assertEqual(task.status, "failed")
        self.assertIn("boom", task.error)

    def test_heavy_lock_held_during_pipeline(self):
        course, task = self.seed_course_task()
        observed = []

        def spy(*args, **kwargs):
            # Pipeline 执行期间必须持有重型任务互斥锁
            observed.append(tasks_module._heavy_lock.locked())
            return dict(COMPLETED_RESULT)

        with patch("studylens.pipeline.process_video", side_effect=spy):
            self.run_task(task, course)

        self.assertEqual(observed, [True])

    def test_unknown_task_is_noop(self):
        with patch("studylens.pipeline.process_video") as mock_pipeline:
            tasks_module.run_processing_task(99999, "not_exists")

        mock_pipeline.assert_not_called()


class TestTaskQuery(FeatureTestBase):
    """GET /api/tasks/{task_id}"""

    def test_task_detail(self):
        course, task = self.seed_course_task()

        response = self.client.get(f"/api/tasks/{task.id}")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["id"], task.id)
        self.assertEqual(body["course_id"], course.course_id)
        self.assertEqual(body["status"], "pending")

    def test_task_not_found(self):
        response = self.client.get("/api/tasks/99999")

        self.assertEqual(response.status_code, 404)


class TestVideoPlayback(FeatureTestBase):
    """GET /api/courses/{course_id}/video"""

    def seed_video_course(self, content=b"0123456789"):
        course_dir = self.upload_root / "vid_course_001"
        course_dir.mkdir()
        video = course_dir / "vid_course_001.mp4"
        video.write_bytes(content)
        course = Course(
            course_id="vid_course_001",
            name="视频课程",
            video_path=str(video),
            status="completed",
        )
        self.db.add(course)
        self.db.commit()
        return course, video

    def test_full_video(self):
        self.seed_video_course()

        response = self.client.get("/api/courses/vid_course_001/video")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"0123456789")
        self.assertEqual(response.headers["accept-ranges"], "bytes")
        self.assertEqual(response.headers["content-length"], "10")

    def test_range_request(self):
        self.seed_video_course()

        response = self.client.get(
            "/api/courses/vid_course_001/video",
            headers={"Range": "bytes=2-5"},
        )

        self.assertEqual(response.status_code, 206)
        self.assertEqual(response.content, b"2345")
        self.assertEqual(response.headers["content-range"], "bytes 2-5/10")
        self.assertEqual(response.headers["content-length"], "4")

    def test_suffix_range(self):
        self.seed_video_course()

        response = self.client.get(
            "/api/courses/vid_course_001/video",
            headers={"Range": "bytes=-3"},
        )

        self.assertEqual(response.status_code, 206)
        self.assertEqual(response.content, b"789")

    def test_range_not_satisfiable(self):
        self.seed_video_course()

        response = self.client.get(
            "/api/courses/vid_course_001/video",
            headers={"Range": "bytes=99-"},
        )

        self.assertEqual(response.status_code, 416)
        self.assertEqual(response.headers["content-range"], "bytes */10")

    def test_path_outside_roots_forbidden(self):
        outside = Path(self.tmp.name) / "secret.mp4"
        outside.write_bytes(b"secret")
        course = Course(
            course_id="bad_path_001",
            name="越权路径",
            video_path=str(outside),
        )
        self.db.add(course)
        self.db.commit()

        response = self.client.get("/api/courses/bad_path_001/video")

        self.assertEqual(response.status_code, 403)

    def test_missing_file_404(self):
        course = Course(
            course_id="lost_file_001",
            name="丢失文件",
            video_path=str(self.upload_root / "lost_file_001" / "x.mp4"),
        )
        self.db.add(course)
        self.db.commit()

        response = self.client.get("/api/courses/lost_file_001/video")

        self.assertEqual(response.status_code, 404)

    def test_unknown_course_404(self):
        response = self.client.get("/api/courses/not_exists_001/video")

        self.assertEqual(response.status_code, 404)


class TestQASourceIdString(FeatureTestBase):
    """Milvus INT64 ID 的 JSON 兼容性"""

    def test_source_id_serialized_as_string(self):
        big_id = 4607591234567890123  # 超过 JS Number 安全整数范围
        with patch("studylens.api.qa.answer_question") as mock_answer:
            mock_answer.return_value = {
                "question": "q",
                "answer": "a",
                "course_id": "jsonloader_real_001",
                "sources": [
                    {
                        "id": big_id,
                        "text": "t",
                        "score": 0.9,
                        "source": "s",
                        "start_time": 1.0,
                        "end_time": 2.0,
                    }
                ],
            }
            response = self.client.post(
                "/api/qa/ask",
                json={"question": "q", "course_id": "jsonloader_real_001"},
            )

        self.assertEqual(response.status_code, 200)
        source = response.json()["sources"][0]
        # 完整精度以字符串保留，其余字段不受影响
        self.assertEqual(source["id"], str(big_id))
        self.assertIsInstance(source["id"], str)
        self.assertEqual(source["start_time"], 1.0)
        self.assertEqual(source["end_time"], 2.0)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
