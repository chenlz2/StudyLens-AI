"""
Evidence / Citation 数据结构测试

全部为纯内存测试：不访问 Milvus，不调用 Embedding / LLM。
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.evidence import Evidence, extract_citations

COURSE_ID = "c1"


def make_record(**overrides):
    record = {
        "id": 101,
        "course_id": COURSE_ID,
        "text": "课程片段",
        "score": 0.82,
        "score_type": "cosine",
        "source": "a.json",
        "start_time": 1.0,
        "end_time": 2.5,
    }
    record.update(overrides)
    return record


class TestEvidenceFromRecord(unittest.TestCase):
    """检索结果 → Evidence 的字段映射"""

    def test_preserves_identity_and_scores(self):
        evidence = Evidence.from_record(
            make_record(rerank_score=0.77), mode="hybrid_rerank", rank=2
        )

        self.assertEqual(evidence.chunk_id, "101")
        self.assertEqual(evidence.course_id, COURSE_ID)
        self.assertEqual(evidence.source, "a.json")
        self.assertEqual(evidence.start_time, 1.0)
        self.assertEqual(evidence.end_time, 2.5)
        self.assertEqual(evidence.recall_score, 0.82)
        self.assertEqual(evidence.rerank_score, 0.77)
        self.assertEqual(evidence.score_type, "cosine")
        self.assertEqual(evidence.retrieval_mode, "hybrid_rerank")
        self.assertEqual(evidence.rank, 2)

    def test_missing_score_type_defaults_to_cosine(self):
        record = make_record()
        record.pop("score_type")

        evidence = Evidence.from_record(record)

        self.assertEqual(evidence.score_type, "cosine")

    def test_missing_id_becomes_none(self):
        record = make_record(id=None)

        self.assertIsNone(Evidence.from_record(record).chunk_id)

    def test_context_dict_keeps_v1_keys(self):
        context = Evidence.from_record(make_record()).to_context_dict()

        self.assertEqual(
            set(context),
            {"text", "source", "start_time", "end_time"},
        )
        self.assertEqual(context["source"], "a.json")
        self.assertEqual(context["start_time"], 1.0)


class TestExtractCitations(unittest.TestCase):
    """从回答中提取有效引用"""

    def setUp(self):
        self.evidence = (
            Evidence.from_record(make_record(id=1), rank=1),
            Evidence.from_record(
                make_record(id=2, source="b.json", start_time=3.0, end_time=4.0),
                rank=2,
            ),
        )

    def test_valid_marker_produces_citation(self):
        citations = extract_citations("答案见 [资料2]", self.evidence)

        self.assertEqual(len(citations), 1)
        self.assertEqual(citations[0].evidence_index, 2)
        self.assertEqual(citations[0].chunk_id, "2")
        self.assertEqual(citations[0].source, "b.json")
        self.assertEqual(citations[0].start_time, 3.0)
        self.assertEqual(citations[0].recall_score, 0.82)

    def test_multiple_markers_keep_first_appearance_order(self):
        citations = extract_citations(
            "[资料2] 先讲，然后 [资料1] 补充", self.evidence
        )

        self.assertEqual([c.evidence_index for c in citations], [2, 1])

    def test_duplicate_marker_deduplicated(self):
        citations = extract_citations(
            "[资料1] 和 [资料1] 说的是同一件事", self.evidence
        )

        self.assertEqual(len(citations), 1)

    def test_out_of_range_marker_ignored(self):
        citations = extract_citations("[资料9] 不存在", self.evidence)

        self.assertEqual(citations, [])

    def test_no_marker_means_no_citation(self):
        self.assertEqual(extract_citations("没有任何编号的回答", self.evidence), [])

    def test_empty_answer_or_evidence(self):
        self.assertEqual(extract_citations("", self.evidence), [])
        self.assertEqual(extract_citations("[资料1]", ()), [])

    def test_spacing_variants_supported(self):
        citations = extract_citations("参考 [资料 1]", self.evidence)

        self.assertEqual(len(citations), 1)
        self.assertEqual(citations[0].evidence_index, 1)


if __name__ == "__main__":
    unittest.main()
