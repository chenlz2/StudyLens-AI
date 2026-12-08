"""
Milvus 结果归一化测试

验证 dense / bm25 / hybrid 共用同一个归一化实现，
且字段结构与合并前保持一致（dense 不额外多出分数字段）。
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.rag import embedding
from studylens.rag.vector_store import normalize_search_hits, search_vectors

BASE_FIELDS = {
    "id",
    "text",
    "score",
    "course_id",
    "source",
    "start_time",
    "end_time",
}


def make_hit(chunk_id=1, score=0.9, flat=False):
    entity = {
        "text": "课程片段",
        "course_id": "c1",
        "source": "a.txt",
        "start_time": 1.0,
        "end_time": 2.0,
    }
    hit = {"id": chunk_id, "distance": score}
    if flat:
        hit.update(entity)
    else:
        hit["entity"] = entity
    return hit


class TestDenseShape(unittest.TestCase):
    """dense 保持原有字段，不引入额外键"""

    def test_dense_fields_unchanged(self):
        records = normalize_search_hits([[make_hit()]])

        self.assertEqual(len(records), 1)
        self.assertEqual(set(records[0]), BASE_FIELDS)
        self.assertEqual(records[0]["id"], 1)
        self.assertEqual(records[0]["score"], 0.9)
        self.assertEqual(records[0]["source"], "a.txt")

    def test_flat_hit_supported(self):
        records = normalize_search_hits([[make_hit(flat=True)]])

        self.assertEqual(records[0]["text"], "课程片段")
        self.assertEqual(records[0]["start_time"], 1.0)


class TestScoredModes(unittest.TestCase):
    """bm25 / hybrid 追加分数量纲字段"""

    def test_bm25_score_fields(self):
        record = normalize_search_hits([[make_hit(score=3.2)]], score_type="bm25")[0]

        self.assertEqual(record["score_type"], "bm25")
        self.assertEqual(record["bm25_score"], 3.2)
        self.assertIsNone(record["dense_score"])
        self.assertIsNone(record["rrf_score"])

    def test_rrf_score_fields(self):
        record = normalize_search_hits([[make_hit(score=0.03)]], score_type="rrf")[0]

        self.assertEqual(record["score_type"], "rrf")
        self.assertEqual(record["rrf_score"], 0.03)
        self.assertIsNone(record["bm25_score"])

    def test_cosine_score_fields(self):
        record = normalize_search_hits([[make_hit()]], score_type="cosine")[0]

        self.assertEqual(record["score_type"], "cosine")
        self.assertEqual(record["dense_score"], 0.9)


class TestEmptyInput(unittest.TestCase):
    def test_empty_or_none(self):
        self.assertEqual(normalize_search_hits(None), [])
        self.assertEqual(normalize_search_hits([]), [])
        self.assertEqual(normalize_search_hits([[]]), [])


class TestModuleBoundary(unittest.TestCase):
    """search_vectors 已从 embedding 迁到 vector_store"""

    def test_search_vectors_lives_in_vector_store(self):
        self.assertTrue(callable(search_vectors))
        self.assertFalse(hasattr(embedding, "search_vectors"))


if __name__ == "__main__":
    unittest.main()
