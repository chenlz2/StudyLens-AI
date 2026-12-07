"""
课程管理 API 测试

通过 dependency_overrides 将 get_db 替换为 SQLite 内存库：
- 不连接真实 MySQL
- 不访问 Milvus
- 不调用任何模型 API
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from studylens.db.models import Course, ProcessingTask
from studylens.db.session import Base, get_db
from studylens.main import app

# StaticPool + 内存库：保证 TestClient 工作线程共享同一个数据库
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


COURSE_ID = "jsonloader_real_001"


class CoursesAPITestBase(unittest.TestCase):
    def setUp(self):
        # 每个用例重建空表，互不干扰
        Base.metadata.drop_all(engine)
        Base.metadata.create_all(engine)
        # 在用例内安装覆盖，避免多个测试模块导入时互相覆盖全局依赖
        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)
        self.db = TestingSession()

    def tearDown(self):
        app.dependency_overrides.pop(get_db, None)
        self.db.close()

    def seed_course(self, course_id=COURSE_ID, name="JSONLoader"):
        course = Course(
            course_id=course_id,
            name=name,
            video_path="data/input/JSONLoader.mp4",
            video_duration=999.8,
            status="completed",
            chunk_count=24,
        )
        self.db.add(course)
        self.db.commit()
        self.db.refresh(course)
        return course


class TestListCourses(CoursesAPITestBase):
    """GET /api/courses"""

    def test_empty_list(self):
        response = self.client.get("/api/courses")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["total"], 0)
        self.assertEqual(body["items"], [])

    def test_pagination(self):
        for index in range(3):
            self.seed_course(course_id=f"course_{index}", name=f"课程{index}")

        first = self.client.get(
            "/api/courses", params={"page": 1, "page_size": 2}
        ).json()
        second = self.client.get(
            "/api/courses", params={"page": 2, "page_size": 2}
        ).json()

        self.assertEqual(first["total"], 3)
        self.assertEqual(len(first["items"]), 2)
        self.assertEqual(len(second["items"]), 1)

        # 按主键倒序：最新创建的课程排在前面
        self.assertEqual(first["items"][0]["course_id"], "course_2")
        self.assertEqual(second["items"][0]["course_id"], "course_0")

    def test_invalid_page_params(self):
        response = self.client.get("/api/courses", params={"page": 0})
        self.assertEqual(response.status_code, 422)

        response = self.client.get(
            "/api/courses", params={"page_size": 101}
        )
        self.assertEqual(response.status_code, 422)


class TestCourseDetail(CoursesAPITestBase):
    """GET /api/courses/{course_id}"""

    def test_detail(self):
        self.seed_course()

        response = self.client.get(f"/api/courses/{COURSE_ID}")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["course_id"], COURSE_ID)
        self.assertEqual(body["chunk_count"], 24)
        self.assertEqual(body["status"], "completed")
        self.assertAlmostEqual(body["video_duration"], 999.8)

    def test_detail_not_found(self):
        response = self.client.get("/api/courses/not_exists_001")

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "课程不存在")


class TestUpdateCourse(CoursesAPITestBase):
    """PATCH /api/courses/{course_id}"""

    def test_rename(self):
        self.seed_course()

        response = self.client.patch(
            f"/api/courses/{COURSE_ID}",
            json={"name": "  LangChain 文档加载器  "},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["name"], "LangChain 文档加载器"
        )

        # 确认修改已真正落库
        course = self.db.scalar(
            select(Course).where(Course.course_id == COURSE_ID)
        )
        self.assertEqual(course.name, "LangChain 文档加载器")

    def test_blank_name_rejected(self):
        self.seed_course()

        response = self.client.patch(
            f"/api/courses/{COURSE_ID}", json={"name": "   "}
        )

        self.assertEqual(response.status_code, 422)

    def test_rename_not_found(self):
        response = self.client.patch(
            "/api/courses/not_exists_001", json={"name": "新名字"}
        )

        self.assertEqual(response.status_code, 404)


class TestCourseTasks(CoursesAPITestBase):
    """GET /api/courses/{course_id}/tasks"""

    def test_tasks_list(self):
        course = self.seed_course()
        self.db.add(
            ProcessingTask(
                course_id=course.id, status="completed", stage="done"
            )
        )
        self.db.add(
            ProcessingTask(
                course_id=course.id,
                status="failed",
                stage="ingest",
                error="Embedding 服务异常",
            )
        )
        self.db.commit()

        response = self.client.get(f"/api/courses/{COURSE_ID}/tasks")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(len(body), 2)

        # 按主键倒序，最新任务在前
        self.assertEqual(body[0]["status"], "failed")
        self.assertEqual(body[0]["stage"], "ingest")
        self.assertEqual(body[0]["error"], "Embedding 服务异常")
        self.assertEqual(body[1]["status"], "completed")

    def test_tasks_empty(self):
        self.seed_course()

        response = self.client.get(f"/api/courses/{COURSE_ID}/tasks")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [])

    def test_tasks_not_found(self):
        response = self.client.get("/api/courses/not_exists_001/tasks")

        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
