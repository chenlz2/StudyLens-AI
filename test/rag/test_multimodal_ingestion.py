"""
多模态入库计划与预算测试（P4.1）

全部纯计算：不连接 Milvus、不调用 Embedding。
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.rag.multimodal_ingestion import (
    DEFAULT_BATCH_SIZE,
    assert_within_budget,
    assign_chunk_ids,
    build_ingestion_plan,
    estimate_tokens,
)
from studylens.rag.multimodal_store import multimodal_chunk_id

COURSE_ID = "jsonloader_real_001"


def make_chunk(index, modalities="asr", frames=None):
    frame_ids = list(frames or [])
    return {
        "page_content": f"【语音内容】\n第 {index} 段语音内容",
        "metadata": {
            "course_id": COURSE_ID,
            "source": "JSONLoader.json",
            "start_time": float(index * 10),
            "end_time": float(index * 10 + 8),
            "modalities": modalities,
            "frame_ids": frame_ids,
            "frame_timestamps": [410.0 + offset for offset in range(len(frame_ids))],
            "segment_ids": [f"seg_{index}"],
            "ocr_covered": bool(frame_ids),
            "window_id": f"{COURSE_ID}:w{index:04d}",
        },
    }


class TestTokenEstimate(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens(None), 0)

    def test_ascii_and_cjk(self):
        # 4 个 ASCII 字符按 1 token 估算
        self.assertEqual(estimate_tokens("abcd"), 1)
        self.assertEqual(estimate_tokens("中文四字"), 4)


class TestChunkIds(unittest.TestCase):
    def test_assign_ids(self):
        chunks = [make_chunk(0), make_chunk(1)]

        self.assertEqual(
            assign_chunk_ids(COURSE_ID, chunks),
            [f"{COURSE_ID}:mm0000", f"{COURSE_ID}:mm0001"],
        )

    def test_ids_are_unique(self):
        chunks = [make_chunk(index) for index in range(41)]

        ids = assign_chunk_ids(COURSE_ID, chunks)

        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids[-1], multimodal_chunk_id(COURSE_ID, 40))


class TestIngestionPlan(unittest.TestCase):
    def test_batches_and_tokens(self):
        chunks = [make_chunk(index) for index in range(41)]

        plan = build_ingestion_plan(chunks, COURSE_ID)

        self.assertEqual(plan["chunk_count"], 41)
        self.assertEqual(plan["batch_size"], DEFAULT_BATCH_SIZE)
        # 41 条按每批 10 条计算 = 5 次请求
        self.assertEqual(plan["batch_count"], 5)
        self.assertEqual(plan["embedding_requests"], 5)
        self.assertGreater(plan["estimated_tokens"], 0)
        self.assertTrue(plan["ready"])
        self.assertEqual(plan["duplicate_chunk_ids"], [])

    def test_modality_breakdown(self):
        chunks = [
            make_chunk(0),
            make_chunk(1, modalities="asr+ocr", frames=["frame_0007"]),
            make_chunk(2, modalities="ocr", frames=["frame_0011"]),
        ]

        plan = build_ingestion_plan(chunks, COURSE_ID)

        self.assertEqual(
            plan["modalities"],
            {"asr_only": 1, "ocr_only": 1, "fused": 1, "unknown": 0},
        )
        self.assertEqual(plan["ocr_frame_count"], 2)

    def test_duplicate_ingestion_protection(self):
        chunks = [make_chunk(index) for index in range(3)]
        existing = assign_chunk_ids(COURSE_ID, chunks)

        plan = build_ingestion_plan(chunks, COURSE_ID, existing_ids=existing)

        self.assertEqual(plan["pending_count"], 0)
        self.assertEqual(plan["skipped_existing"], 3)
        self.assertEqual(plan["batch_count"], 0)

    def test_partial_skip(self):
        chunks = [make_chunk(index) for index in range(12)]
        existing = assign_chunk_ids(COURSE_ID, chunks[:2])

        plan = build_ingestion_plan(chunks, COURSE_ID, existing_ids=existing)

        self.assertEqual(plan["pending_count"], 10)
        self.assertEqual(plan["batch_count"], 1)

    def test_invalid_chunk_reported(self):
        chunk = make_chunk(0)
        chunk["page_content"] = ""

        plan = build_ingestion_plan([chunk], COURSE_ID)

        self.assertFalse(plan["ready"])
        self.assertEqual(plan["issue_count"], 1)
        self.assertIn("文本为空", plan["issues"][0]["issues"][0])

    def test_batch_size_range(self):
        for value in [0, 11, True]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    build_ingestion_plan([make_chunk(0)], COURSE_ID, batch_size=value)


class TestBudgetGuard(unittest.TestCase):
    def test_within_budget(self):
        plan = {"embedding_requests": 5}

        self.assertEqual(assert_within_budget(plan, 5), 5)
        self.assertEqual(assert_within_budget(plan, 10), 5)

    def test_over_budget_rejected(self):
        with self.assertRaises(ValueError):
            assert_within_budget({"embedding_requests": 6}, 5)

    def test_invalid_limit(self):
        for value in [0, -1, None]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    assert_within_budget({"embedding_requests": 1}, value)


if __name__ == "__main__":
    unittest.main()
