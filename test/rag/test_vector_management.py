"""
Milvus 基础数据管理测试

说明：
- 所有自动化用例都使用 Mock 客户端，不会连接真实 Milvus，
  不会调用 Embedding API，也不会写入或删除任何数据。
- 直接运行本文件默认执行单元测试；
  加 --manual 参数时执行只读的真实查询与统计（不删除、不写入）。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

# 把项目 src 目录加入模块搜索路径，保证直接运行也能导入 studylens
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.rag.vector_store import search_vectors
from studylens.rag.ingestion import course_exists
from studylens.rag.vector_store import (
    COLLECTION_NAME,
    VECTOR_DIMENSION,
    build_course_filter,
    delete_course_records,
    get_collection_stats,
    query_course_records,
)

# 真实课程 ID，仅用于手动只读检查
REAL_COURSE_ID = "jsonloader_real_001"


def make_client(collection_exists=True):
    """创建一个不会连接真实数据库的 Mock Milvus 客户端"""
    client = MagicMock()
    client.has_collection.return_value = collection_exists
    return client


class TestBuildCourseFilter(unittest.TestCase):
    """统一过滤构造器的合法性与安全性"""

    def test_valid_course_id(self):
        expr = build_course_filter(REAL_COURSE_ID)
        self.assertEqual(expr, f'course_id == "{REAL_COURSE_ID}"')

    def test_empty_course_id_rejected(self):
        for value in ["", "   ", None, 123]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    build_course_filter(value)

    def test_injection_chars_rejected(self):
        # 引号、空格、分号、通配符等都会破坏或注入过滤表达式
        unsafe_ids = [
            'jsonloader" or course_id != "x',
            "jsonloader or 1 == 1",
            "jsonloader; drop",
            "jsonloader*",
            "course_id in [1]",
            "json loader",
        ]
        for value in unsafe_ids:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    build_course_filter(value)


class TestQueryCourseRecords(unittest.TestCase):
    """按课程查询记录"""

    def test_query_returns_records_without_vector(self):
        client = make_client()
        client.query.return_value = [
            {
                "id": 1,
                "text": "示例文本",
                "course_id": REAL_COURSE_ID,
                "source": "JSONLoader.json",
                "start_time": 0.0,
                "end_time": 1.0,
            }
        ]

        records = query_course_records(client, REAL_COURSE_ID, limit=10)

        self.assertEqual(len(records), 1)
        client.load_collection.assert_called_once_with(COLLECTION_NAME)

        kwargs = client.query.call_args.kwargs
        self.assertEqual(kwargs["filter"], f'course_id == "{REAL_COURSE_ID}"')
        self.assertEqual(kwargs["limit"], 10)
        # 默认不返回向量字段
        self.assertNotIn("vector", kwargs["output_fields"])
        for field in ["id", "text", "course_id", "source", "start_time", "end_time"]:
            self.assertIn(field, kwargs["output_fields"])

    def test_query_when_collection_missing(self):
        client = make_client(collection_exists=False)
        result = query_course_records(client, REAL_COURSE_ID)
        self.assertEqual(result, [])
        client.query.assert_not_called()

    def test_invalid_limit_rejected(self):
        client = make_client()
        for value in [0, -1, "10", True]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    query_course_records(client, REAL_COURSE_ID, limit=value)
        client.query.assert_not_called()

    def test_unsafe_course_id_rejected(self):
        client = make_client()
        with self.assertRaises(ValueError):
            query_course_records(client, 'x" or course_id != "y')
        client.query.assert_not_called()


class TestGetCollectionStats(unittest.TestCase):
    """集合统计只读"""

    def test_stats_when_collection_exists(self):
        client = make_client()
        client.get_collection_stats.return_value = {"row_count": 24}

        stats = get_collection_stats(client)

        self.assertEqual(stats["collection_name"], COLLECTION_NAME)
        self.assertTrue(stats["exists"])
        self.assertEqual(stats["row_count"], 24)

    def test_stats_when_collection_missing(self):
        client = make_client(collection_exists=False)

        stats = get_collection_stats(client)

        self.assertFalse(stats["exists"])
        self.assertEqual(stats["row_count"], 0)
        client.get_collection_stats.assert_not_called()

    def test_stats_does_not_write(self):
        client = make_client()
        client.get_collection_stats.return_value = {"row_count": 24}

        get_collection_stats(client)

        client.insert.assert_not_called()
        client.delete.assert_not_called()
        client.flush.assert_not_called()


class TestDeleteCourseRecords(unittest.TestCase):
    """删除保护逻辑"""

    def test_requires_confirm(self):
        client = make_client()
        with self.assertRaises(ValueError):
            delete_course_records(client, REAL_COURSE_ID)
        client.delete.assert_not_called()

    def test_rejects_empty_or_unsafe_course_id(self):
        client = make_client()
        for value in ["", "   ", "*", 'x" or course_id != "y']:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    delete_course_records(client, value, confirm=True)
        client.delete.assert_not_called()

    def test_delete_only_target_course(self):
        client = make_client()
        client.delete.return_value = {"delete_count": 3}

        result = delete_course_records(client, REAL_COURSE_ID, confirm=True)

        self.assertEqual(result["course_id"], REAL_COURSE_ID)
        self.assertEqual(result["deleted_count"], 3)

        kwargs = client.delete.call_args.kwargs
        self.assertEqual(kwargs["filter"], f'course_id == "{REAL_COURSE_ID}"')
        # 删除后刷新，便于查询验证；但不执行 Compaction
        client.flush.assert_called_once_with(collection_name=COLLECTION_NAME)
        client.compact.assert_not_called()
        client.drop_collection.assert_not_called()

    def test_delete_when_collection_missing(self):
        client = make_client(collection_exists=False)
        result = delete_course_records(client, REAL_COURSE_ID, confirm=True)
        self.assertEqual(result["deleted_count"], 0)
        client.delete.assert_not_called()


class TestSearchVectorsWithCourseFilter(unittest.TestCase):
    """向量检索的课程过滤与向后兼容"""

    def setUp(self):
        self.client = make_client()
        self.client.search.return_value = [[{"id": 1, "distance": 0.9}]]
        self.vector = [0.0] * VECTOR_DIMENSION

    def test_search_with_course_filter(self):
        search_vectors(self.client, self.vector, limit=3, course_id=REAL_COURSE_ID)

        kwargs = self.client.search.call_args.kwargs
        self.assertEqual(kwargs["filter"], f'course_id == "{REAL_COURSE_ID}"')

    def test_search_without_course_filter_keeps_old_behavior(self):
        search_vectors(self.client, self.vector, limit=3)

        kwargs = self.client.search.call_args.kwargs
        self.assertNotIn("filter", kwargs)

    def test_search_rejects_unsafe_course_id(self):
        with self.assertRaises(ValueError):
            search_vectors(self.client, self.vector, course_id='x" or 1 == 1')
        self.client.search.assert_not_called()

    def test_search_still_checks_vector_dimension(self):
        with self.assertRaises(ValueError):
            search_vectors(self.client, [0.0] * 3)


class TestCourseExistsReuse(unittest.TestCase):
    """查重逻辑复用统一过滤构造器"""

    def test_course_not_exists(self):
        client = make_client()
        client.query.return_value = []

        self.assertFalse(course_exists(client, REAL_COURSE_ID))

        kwargs = client.query.call_args.kwargs
        self.assertEqual(kwargs["filter"], f'course_id == "{REAL_COURSE_ID}"')
        self.assertEqual(kwargs["limit"], 1)

    def test_course_exists(self):
        client = make_client()
        client.query.return_value = [{"course_id": REAL_COURSE_ID}]

        self.assertTrue(course_exists(client, REAL_COURSE_ID))

    def test_collection_missing_returns_false(self):
        client = make_client(collection_exists=False)

        self.assertFalse(course_exists(client, REAL_COURSE_ID))
        client.query.assert_not_called()

    def test_unsafe_course_id_rejected(self):
        client = make_client()
        with self.assertRaises(ValueError):
            course_exists(client, 'x" or 1 == 1')
        client.query.assert_not_called()


def run_manual_readonly_check():
    """
    手动只读检查：查询真实课程记录和集合统计。

    只执行 query 与 stats，不写入、不删除。
    """
    from studylens.rag.vector_store import connect_milvus

    client = connect_milvus()
    try:
        print("集合统计：", get_collection_stats(client))

        records = query_course_records(client, REAL_COURSE_ID, limit=5)
        print(f"\n课程 {REAL_COURSE_ID} 查询到 {len(records)} 条记录（最多显示 5 条）：")
        for record in records:
            print(record)
    finally:
        client.close()


if __name__ == "__main__":
    if "--manual" in sys.argv:
        # 只读入口：不涉及删除，不会破坏已有真实课程数据
        run_manual_readonly_check()
    else:
        unittest.main(argv=[sys.argv[0]])
