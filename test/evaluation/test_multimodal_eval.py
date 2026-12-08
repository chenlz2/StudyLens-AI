"""
多模态评估数据集与指标汇总测试（P4.1）

验证：
- 两套集合分别取相关 Chunk 标注，互不复用；
- 无答案问题不混入普通 Recall 平均；
- 画面依赖问题的可回答性单独统计。
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.evaluation.multimodal import (
    CATEGORY_COURSE_KNOWLEDGE,
    CATEGORY_SCREEN_DEPENDENT,
    CATEGORY_UNANSWERABLE,
    build_dataset_view,
    load_multimodal_dataset,
    relevant_ids_for,
    summarize_results,
)

COURSE_ID = "jsonloader_real_001"


def make_question(question_id, category, asr_ids, multimodal_ids):
    return {
        "question_id": question_id,
        "course_id": COURSE_ID,
        "category": category,
        "question": f"问题 {question_id}",
        "relevant_chunk_ids": {
            "asr": list(asr_ids),
            "multimodal": list(multimodal_ids),
        },
        "label_status": "confirmed",
    }


QUESTIONS = [
    make_question("q_screen", CATEGORY_SCREEN_DEPENDENT, [], [f"{COURSE_ID}:mm0024"]),
    make_question("q_knowledge", CATEGORY_COURSE_KNOWLEDGE, ["a303"], [f"{COURSE_ID}:mm0040"]),
    make_question("q_noanswer", CATEGORY_UNANSWERABLE, [], []),
]


class TestDatasetLoading(unittest.TestCase):
    def test_load_dataset(self):
        payload = {"version": "multimodal-1.0", "questions": QUESTIONS}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.json"
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

            version, questions = load_multimodal_dataset(path)

        self.assertEqual(version, "multimodal-1.0")
        self.assertEqual(len(questions), 3)

    def test_invalid_dataset_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps({"questions": "x"}), encoding="utf-8")

            with self.assertRaises(ValueError):
                load_multimodal_dataset(path)


class TestRelevantMapping(unittest.TestCase):
    def test_per_source_mapping(self):
        self.assertEqual(
            relevant_ids_for(QUESTIONS[0], "multimodal"),
            [f"{COURSE_ID}:mm0024"],
        )
        # 画面依赖问题在 ASR 集合中没有相关证据，返回空列表而不是伪造 ID
        self.assertEqual(relevant_ids_for(QUESTIONS[0], "asr"), [])

    def test_unknown_source_label_rejected(self):
        question = {
            "question_id": "q",
            "relevant_chunk_ids": {"ocr": ["x"]},
        }

        with self.assertRaises(ValueError):
            relevant_ids_for(question, "asr")

    def test_build_view_marks_answerable(self):
        view = build_dataset_view(QUESTIONS, "asr")

        self.assertEqual([item["answerable"] for item in view], [False, True, False])
        self.assertEqual(view[1]["relevant_chunk_ids"], ["a303"])
        self.assertEqual(view[0]["data_source"], "asr")


class TestSummary(unittest.TestCase):
    def test_recall_excludes_not_applicable_and_unanswerable(self):
        results = [
            {
                "question_id": "q_screen",
                "retrieved_chunk_ids": [f"{COURSE_ID}:mm0024"],
                "recall": None,
                "precision": 0.2,
                "reciprocal_rank": 1.0,
                "error": None,
            },
            {
                "question_id": "q_knowledge",
                "retrieved_chunk_ids": ["a999"],
                "recall": 0.0,
                "precision": 0.0,
                "reciprocal_rank": 0.0,
                "error": None,
            },
            {
                "question_id": "q_noanswer",
                "retrieved_chunk_ids": ["a303"],
                "recall": None,
                "precision": 0.2,
                "reciprocal_rank": 0.0,
                "error": None,
            },
        ]

        summary = summarize_results(results, QUESTIONS, "asr", k=5)

        # 只有 q_knowledge 有相关证据，因此 Recall / MRR 平均只统计它
        self.assertEqual(summary["overall"]["recall_avg"], 0.0)
        self.assertEqual(summary["overall"]["answerable_count"], 1)
        self.assertEqual(summary["overall"]["not_applicable_count"], 0)
        self.assertEqual(summary["unanswerable_questions"], 1)
        self.assertEqual(
            summary["categories"][CATEGORY_UNANSWERABLE]["recall_avg"], None
        )
        # 画面依赖问题在 ASR 集合中不可回答
        self.assertEqual(summary["screen_dependent_count"], 1)
        self.assertEqual(summary["screen_dependent_answerable_count"], 0)
        self.assertEqual(summary["screen_dependent_answerable_rate"], 0.0)
        self.assertIsNone(summary["screen_dependent_hit_rate"])

    def test_multimodal_summary_metrics(self):
        results = [
            {
                "question_id": "q_screen",
                "retrieved_chunk_ids": [f"{COURSE_ID}:mm0024"],
                "recall": 1.0,
                "precision": 0.2,
                "reciprocal_rank": 1.0,
                "error": None,
            },
            {
                "question_id": "q_knowledge",
                "retrieved_chunk_ids": ["a999"],
                "recall": 0.0,
                "precision": 0.0,
                "reciprocal_rank": 0.0,
                "error": None,
            },
            {
                "question_id": "q_noanswer",
                "retrieved_chunk_ids": [],
                "recall": None,
                "precision": 0.0,
                "reciprocal_rank": 0.0,
                "error": None,
            },
        ]

        summary = summarize_results(results, QUESTIONS, "multimodal", k=5)

        self.assertEqual(summary["overall"]["recall_avg"], 0.5)
        self.assertEqual(summary["overall"]["mrr"], 0.5)
        self.assertEqual(summary["screen_dependent_answerable_rate"], 1.0)
        self.assertEqual(summary["screen_dependent_hit_rate"], 1.0)
        self.assertEqual(
            summary["categories"][CATEGORY_COURSE_KNOWLEDGE]["answerable_count"], 1
        )

    def test_unknown_source_rejected(self):
        with self.assertRaises(ValueError):
            summarize_results([], QUESTIONS, "ocr", k=5)


if __name__ == "__main__":
    unittest.main()
