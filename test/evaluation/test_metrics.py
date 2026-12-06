"""
RAG 评估指标单元测试

全部为纯函数测试，不调用 Embedding / LLM，不连接 Milvus 或数据库。
覆盖空结果、无相关资料、重复 ID、K 值边界、字符串/整数 ID 混用等情况。
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.evaluation import metrics


class TestRecallAtK(unittest.TestCase):
    def test_full_recall(self):
        retrieved = [{"id": 1}, {"id": 2}, {"id": 3}]
        self.assertEqual(metrics.recall_at_k(retrieved, [1, 2, 3], 3), 1.0)

    def test_partial_recall(self):
        retrieved = [{"id": 1}, {"id": 9}, {"id": 3}]
        # 命中 1、3，共 3 个相关 → 2/3
        self.assertAlmostEqual(metrics.recall_at_k(retrieved, [1, 2, 3], 3), 2 / 3)

    def test_empty_retrieved(self):
        self.assertEqual(metrics.recall_at_k([], [1, 2], 5), 0.0)

    def test_no_relevant_is_not_applicable(self):
        # 没有相关资料时召回率无定义，返回 None，不计入平均
        self.assertIsNone(metrics.recall_at_k([{"id": 1}], [], 5))

    def test_k_larger_than_retrieved(self):
        retrieved = [{"id": 1}, {"id": 2}]
        self.assertAlmostEqual(metrics.recall_at_k(retrieved, [1, 2, 3, 4], 10), 0.5)

    def test_k_truncates_results(self):
        retrieved = [{"id": 9}, {"id": 8}, {"id": 1}]
        # 前 2 条只命中 0 个相关，即使第 3 条相关也不计入
        self.assertEqual(metrics.recall_at_k(retrieved, [1], 2), 0.0)

    def test_int_and_str_ids_are_compatible(self):
        # Milvus 返回 int ID，人工标注可能写成字符串，应能匹配
        retrieved = [{"id": 470775019663791280}]
        self.assertEqual(
            metrics.recall_at_k(retrieved, ["470775019663791280"], 5),
            1.0,
        )

    def test_duplicate_retrieved_ids_counted_once(self):
        retrieved = [{"id": 1}, {"id": 1}, {"id": 1}]
        # 相关只有 1 个，重复命中不应让召回率超过 1
        self.assertEqual(metrics.recall_at_k(retrieved, [1], 5), 1.0)

    def test_invalid_k(self):
        for k in [0, -1, "5", None, True]:
            with self.subTest(k=k):
                with self.assertRaises(ValueError):
                    metrics.recall_at_k([], [1], k)


class TestPrecisionAtK(unittest.TestCase):
    def test_precision_uses_k_as_denominator(self):
        # 命中 1 个，K=5 → 0.2，即使只返回了 1 条
        retrieved = [{"id": 1}]
        self.assertEqual(metrics.precision_at_k(retrieved, [1], 5), 0.2)

    def test_all_relevant_top(self):
        retrieved = [{"id": 1}, {"id": 2}]
        self.assertEqual(metrics.precision_at_k(retrieved, [1, 2], 2), 1.0)

    def test_no_relevant_precision_zero(self):
        retrieved = [{"id": 1}, {"id": 2}]
        self.assertEqual(metrics.precision_at_k(retrieved, [], 2), 0.0)

    def test_empty_retrieved(self):
        self.assertEqual(metrics.precision_at_k([], [1, 2], 3), 0.0)

    def test_duplicate_relevant_counts_once(self):
        retrieved = [{"id": 1}, {"id": 1}]
        # 命中去重后只有 1 个，K=2 → 0.5
        self.assertEqual(metrics.precision_at_k(retrieved, [1], 2), 0.5)

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            metrics.precision_at_k([], [1], 0)


class TestReciprocalRank(unittest.TestCase):
    def test_first_rank(self):
        retrieved = [{"id": 1}, {"id": 2}]
        self.assertEqual(metrics.reciprocal_rank(retrieved, [1]), 1.0)

    def test_third_rank(self):
        retrieved = [{"id": 9}, {"id": 8}, {"id": 1}]
        self.assertAlmostEqual(metrics.reciprocal_rank(retrieved, [1]), 1 / 3)

    def test_not_found(self):
        self.assertEqual(metrics.reciprocal_rank([{"id": 9}], [1]), 0.0)

    def test_empty_retrieved(self):
        self.assertEqual(metrics.reciprocal_rank([], [1]), 0.0)

    def test_no_relevant(self):
        self.assertEqual(metrics.reciprocal_rank([{"id": 1}], []), 0.0)

    def test_plain_id_list_input(self):
        # 也支持直接传 ID 列表
        self.assertAlmostEqual(
            metrics.reciprocal_rank(["a", "b", "c"], ["c"]), 1 / 3
        )


class TestMeanReciprocalRank(unittest.TestCase):
    def test_basic(self):
        retrieved = [
            [{"id": 1}],   # RR=1
            [{"id": 9}, {"id": 2}],  # RR=0.5
        ]
        relevant = [[1], [2]]
        self.assertAlmostEqual(
            metrics.mean_reciprocal_rank(retrieved, relevant), 0.75
        )

    def test_empty_lists(self):
        self.assertEqual(metrics.mean_reciprocal_rank([], []), 0.0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            metrics.mean_reciprocal_rank([[1]], [[1], [2]])


class TestAverageRecall(unittest.TestCase):
    def test_ignores_none(self):
        values = [1.0, None, 0.5]
        self.assertAlmostEqual(metrics.average_recall(values), 0.75)

    def test_all_none(self):
        self.assertIsNone(metrics.average_recall([None, None]))

    def test_empty(self):
        self.assertIsNone(metrics.average_recall([]))


class TestDedupAndRankOrdering(unittest.TestCase):
    """锁定：先截断原始 Top-K 再去重；RR 保留原始排名。"""

    def test_duplicate_consumes_k_slot_before_truncate(self):
        # 前两条是重复的 A，会把 B 挤出前 K=2
        retrieved = [{"id": "A"}, {"id": "A"}, {"id": "B"}]
        # 若先去重再截断，B 会进入前 2 → recall=1；正确做法是先截断 → B 被挤出
        self.assertEqual(metrics.recall_at_k(retrieved, ["B"], 2), 0.0)
        self.assertEqual(metrics.precision_at_k(retrieved, ["B"], 2), 0.0)

    def test_duplicate_within_truncation_window(self):
        # B 落在截断窗口内：先截 [A,A,B] 再去重 [A,B]，命中 B
        retrieved = [{"id": "A"}, {"id": "A"}, {"id": "B"}]
        self.assertEqual(metrics.recall_at_k(retrieved, ["B"], 3), 1.0)
        self.assertEqual(metrics.precision_at_k(retrieved, ["B"], 3), 1 / 3)

    def test_rr_keeps_original_rank(self):
        # 两条无关重复 X 占掉原始排名 1、2，B 的原始排名是 3 → RR=1/3
        retrieved = [{"id": "X"}, {"id": "X"}, {"id": "B"}]
        self.assertAlmostEqual(metrics.reciprocal_rank(retrieved, ["B"]), 1 / 3)

    def test_rr_duplicate_relevant_uses_first_occurrence(self):
        retrieved = [{"id": "B"}, {"id": "B"}, {"id": "C"}]
        self.assertEqual(metrics.reciprocal_rank(retrieved, ["B"]), 1.0)


if __name__ == "__main__":
    unittest.main()
