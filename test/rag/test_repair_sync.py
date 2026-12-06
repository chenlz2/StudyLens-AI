"""
同步失败台账与修复脚本辅助函数测试

全部离线：不连接 Milvus，只使用临时文件与 Mock。
"""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from studylens.rag import sync_status
from studylens.rag.hybrid_store import diff_chunk_ids, verify_course_sync

# 以文件方式加载修复脚本，验证其中的纯函数
_spec = importlib.util.spec_from_file_location(
    "repair_hybrid_sync", ROOT / "scripts" / "repair_hybrid_sync.py"
)
repair = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(repair)


class TestSyncStatusLedger(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "pending.json"

    def test_record_and_list(self):
        sync_status.record_failure("c1", "写入失败", {"step": "insert"}, path=self.path)

        failures = sync_status.list_failures(path=self.path)

        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["course_id"], "c1")
        self.assertEqual(failures[0]["message"], "写入失败")
        self.assertIn("recorded_at", failures[0])

    def test_record_overwrites_same_course(self):
        sync_status.record_failure("c1", "第一次", path=self.path)
        sync_status.record_failure("c1", "第二次", path=self.path)

        failures = sync_status.list_failures(path=self.path)

        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["message"], "第二次")

    def test_clear(self):
        sync_status.record_failure("c1", "失败", path=self.path)

        self.assertTrue(sync_status.clear_failure("c1", path=self.path))
        self.assertEqual(sync_status.list_failures(path=self.path), [])
        # 清除不存在的课程返回 False
        self.assertFalse(sync_status.clear_failure("c1", path=self.path))

    def test_missing_or_broken_file(self):
        self.assertEqual(sync_status.load_ledger(self.path), {})

        self.path.write_text("{not json", encoding="utf-8")
        self.assertEqual(sync_status.load_ledger(self.path), {})


class TestDiffChunkIds(unittest.TestCase):
    def test_counts_and_differences(self):
        result = diff_chunk_ids([1, 2, 3], [1, 3, 4])

        self.assertEqual(result["dense_count"], 3)
        self.assertEqual(result["hybrid_count"], 3)
        self.assertEqual(result["missing_ids"], [2])
        self.assertEqual(result["extra_ids"], [4])

    def test_duplicates_detected(self):
        result = diff_chunk_ids([1, 1, 2], [1, 2])

        self.assertEqual(result["duplicate_dense_ids"], [1])
        self.assertEqual(result["duplicate_hybrid_ids"], [])
        self.assertEqual(result["dense_unique"], 2)


class TestVerifyCourseSync(unittest.TestCase):
    @patch("studylens.rag.hybrid_store.fetch_course_chunk_ids")
    def test_consistent(self, mock_fetch):
        mock_fetch.side_effect = [[1, 2], [1, 2]]

        result = verify_course_sync(MagicMock(), "c1")

        self.assertTrue(result["consistent"])
        self.assertEqual(result["course_id"], "c1")

    @patch("studylens.rag.hybrid_store.fetch_course_chunk_ids")
    def test_missing_in_hybrid(self, mock_fetch):
        mock_fetch.side_effect = [[1, 2], [1]]

        result = verify_course_sync(MagicMock(), "c1")

        self.assertFalse(result["consistent"])
        self.assertEqual(result["missing_ids"], [2])


class TestBuildRepairRows(unittest.TestCase):
    def test_only_missing_ids_selected(self):
        source = [
            {"id": 1, "vector": [0.0] * 1024, "text": "a", "course_id": "c1",
             "source": "s", "start_time": 0.0, "end_time": 1.0},
            {"id": 2, "vector": [0.0] * 1024, "text": "b", "course_id": "c1",
             "source": "s", "start_time": 0.0, "end_time": 1.0},
        ]

        rows = repair.build_repair_rows(source, [2])

        self.assertEqual([row["id"] for row in rows], [2])
        # 修复复用旧向量，不重新 Embedding
        self.assertEqual(len(rows[0]["vector"]), 1024)

    def test_nothing_missing(self):
        self.assertEqual(repair.build_repair_rows([], []), [])


if __name__ == "__main__":
    unittest.main()
