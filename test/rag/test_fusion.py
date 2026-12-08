"""ASR + OCR 融合测试（纯离线，不调用任何外部 API）"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from langchain_core.documents import Document

from studylens.rag.chunker import merge_documents
from studylens.rag.fusion import (
    build_chunks,
    build_learning_contexts,
    context_to_document,
    prune_chunk_frame_metadata,
    summarize_contexts,
)


def make_segment(seg_id, start, end, text):
    return {"id": seg_id, "start": start, "end": end, "text": text}


def make_frame(frame_id, timestamp, text="", blocks=None, status="ok"):
    return {
        "frame_id": frame_id,
        "timestamp": timestamp,
        "image_path": f"{frame_id}.jpg",
        "text": text,
        "blocks": blocks if blocks is not None else (
            [{"text": text, "score": 0.9, "box": None}] if text else []
        ),
        "status": status,
        "error": None,
        "attempts": 1,
        "ocr_ms": 10.0,
    }


class FusionTestBase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.temp_dir, ignore_errors=True))

    def write_transcript(self, segments, duration=100.0, name="course.json"):
        path = self.temp_dir / name
        path.write_text(json.dumps({
            "video_name": "course",
            "language": "zh",
            "duration": duration,
            "segment_count": len(segments),
            "segments": segments,
        }, ensure_ascii=False), encoding="utf-8")
        return path

    def write_manifest(self, frames, name="ocr.json"):
        path = self.temp_dir / name
        path.write_text(json.dumps({
            "schema_version": "1.0",
            "source": "course.mp4",
            "video_fingerprint": "abc123",
            "sampling_interval": 5.0,
            "config": {},
            "created_at": "2026-12-07T00:00:00+00:00",
            "frames": frames,
            "stats": {},
        }, ensure_ascii=False), encoding="utf-8")
        return path


class TestTimeAlignment(FusionTestBase):
    def test_normal_alignment_fuses_window(self):
        transcript = self.write_transcript([
            make_segment(0, 0.0, 5.0, "第一段"),
            make_segment(1, 5.5, 10.0, "第二段"),
        ])
        manifest = self.write_manifest([make_frame("frame_0000", 6.0, "import json")])

        contexts, _ = build_learning_contexts("c1", transcript, manifest)

        self.assertEqual(len(contexts), 1)
        context = contexts[0]
        self.assertEqual(context.speech_text, "第一段\n第二段")
        self.assertIn("[画面 @6.00s] import json", context.screen_text)
        self.assertEqual(context.asr_segment_ids, [0, 1])
        self.assertEqual(context.ocr_frame_ids, ["frame_0000"])
        self.assertEqual(context.ocr_frame_timestamps, [6.0])
        self.assertEqual(context.modalities, ["asr", "ocr"])
        self.assertTrue(context.ocr_covered)

    def test_gap_splits_windows_and_frame_not_duplicated(self):
        transcript = self.write_transcript([
            make_segment(0, 0.0, 5.0, "前一段"),
            make_segment(1, 20.0, 25.0, "后一段"),
        ])
        manifest = self.write_manifest([make_frame("frame_0000", 20.0, "画面")])

        contexts, _ = build_learning_contexts("c1", transcript, manifest)

        self.assertEqual(len(contexts), 2)
        self.assertEqual(contexts[0].ocr_frame_ids, [])
        self.assertFalse(contexts[0].ocr_covered)
        self.assertEqual(contexts[1].ocr_frame_ids, ["frame_0000"])
        # 同一帧只出现在一个窗口
        total = sum(len(c.ocr_frame_ids) for c in contexts)
        self.assertEqual(total, 1)

    def test_window_size_limit_splits(self):
        transcript = self.write_transcript([
            make_segment(0, 0.0, 40.0, "A"),
            make_segment(1, 40.5, 80.0, "B"),
        ])
        contexts, _ = build_learning_contexts(
            "c1", transcript, window_seconds=30.0
        )
        self.assertEqual(len(contexts), 2)

    def test_frame_at_boundary_assigned_once(self):
        transcript = self.write_transcript([
            make_segment(0, 0.0, 10.0, "A"),
            make_segment(1, 10.0, 20.0, "B"),
        ])
        manifest = self.write_manifest([make_frame("frame_0000", 10.0, "X")])

        contexts, _ = build_learning_contexts("c1", transcript, manifest)

        frame_ids = [fid for c in contexts for fid in c.ocr_frame_ids]
        self.assertEqual(frame_ids, ["frame_0000"])

    def test_orphan_frame_becomes_ocr_only_window(self):
        transcript = self.write_transcript([make_segment(0, 0.0, 5.0, "语音")])
        manifest = self.write_manifest([make_frame("frame_0000", 50.0, "纯画面")])

        contexts, _ = build_learning_contexts("c1", transcript, manifest)

        ocr_only = [c for c in contexts if c.ocr_covered and not c.speech_text]
        self.assertEqual(len(ocr_only), 1)
        # 不把单帧扩展成长时间区间
        self.assertEqual(ocr_only[0].start_time, 50.0)
        self.assertEqual(ocr_only[0].end_time, 50.0)
        self.assertEqual(ocr_only[0].modalities, ["ocr"])


class TestModalityCases(FusionTestBase):
    def test_no_ocr_keeps_pure_asr(self):
        transcript = self.write_transcript([make_segment(0, 0.0, 5.0, "只有语音")])

        contexts, _ = build_learning_contexts("c1", transcript, None)

        self.assertEqual(len(contexts), 1)
        self.assertEqual(contexts[0].modalities, ["asr"])
        self.assertFalse(contexts[0].ocr_covered)
        self.assertEqual(contexts[0].screen_text, "")

    def test_no_asr_keeps_ocr(self):
        transcript = self.write_transcript([])
        manifest = self.write_manifest([make_frame("frame_0000", 3.0, "只有画面")])

        contexts, _ = build_learning_contexts("c1", transcript, manifest)

        self.assertEqual(len(contexts), 1)
        self.assertEqual(contexts[0].modalities, ["ocr"])
        self.assertEqual(contexts[0].speech_text, "")
        self.assertEqual(contexts[0].asr_segment_ids, [])

    def test_failed_frame_excluded(self):
        transcript = self.write_transcript([make_segment(0, 0.0, 10.0, "语音")])
        manifest = self.write_manifest([
            make_frame("frame_0000", 5.0, "有效", status="ok"),
            make_frame("frame_0001", 6.0, "失败", status="failed"),
        ])

        contexts, meta = build_learning_contexts("c1", transcript, manifest)

        frame_ids = [fid for c in contexts for fid in c.ocr_frame_ids]
        self.assertEqual(frame_ids, ["frame_0000"])
        self.assertEqual(meta["failed_frames_skipped"], 1)

    def test_empty_frame_marks_covered_without_text(self):
        transcript = self.write_transcript([make_segment(0, 0.0, 10.0, "语音")])
        manifest = self.write_manifest([make_frame("frame_0000", 5.0, "", status="empty")])

        contexts, _ = build_learning_contexts("c1", transcript, manifest)

        self.assertTrue(contexts[0].ocr_covered)
        self.assertEqual(contexts[0].modalities, ["asr"])
        self.assertEqual(contexts[0].screen_text, "")


class TestTextProcessing(FusionTestBase):
    def test_duplicate_lines_and_frames_deduped(self):
        transcript = self.write_transcript([make_segment(0, 0.0, 15.0, "语音")])
        manifest = self.write_manifest([
            make_frame("frame_0000", 5.0, "重复内容"),
            make_frame("frame_0001", 10.0, "重复内容"),
            # 重复时间戳的帧应在加载阶段被剔除
            make_frame("frame_0002", 10.0, "重复内容"),
        ])

        contexts, meta = build_learning_contexts("c1", transcript, manifest)
        context = contexts[0]

        self.assertEqual(context.screen_text.count("重复内容"), 1)
        self.assertEqual(context.ocr_dedup_removed, 1)
        self.assertEqual(meta["duplicate_frames_removed"], 1)

    def test_identifiers_and_paths_preserved(self):
        transcript = self.write_transcript([make_segment(0, 0.0, 10.0, "语音")])
        text = 'jq_schema=".data[]" file_path="./data/stu.json"'
        manifest = self.write_manifest([make_frame("frame_0000", 5.0, text)])

        contexts, _ = build_learning_contexts("c1", transcript, manifest)

        self.assertIn("jq_schema", contexts[0].screen_text)
        self.assertIn('file_path="./data/stu.json"', contexts[0].screen_text)

    def test_confidence_filter_is_configurable(self):
        transcript = self.write_transcript([make_segment(0, 0.0, 10.0, "语音")])
        manifest = self.write_manifest([
            make_frame("frame_0000", 5.0, "", blocks=[
                {"text": "高分", "score": 0.95, "box": None},
                {"text": "低分", "score": 0.10, "box": None},
            ]),
        ])

        contexts, _ = build_learning_contexts(
            "c1", transcript, manifest, ocr_min_confidence=0.5
        )

        self.assertIn("高分", contexts[0].screen_text)
        self.assertNotIn("低分", contexts[0].screen_text)
        # 原始低置信度数据仍保留在 manifest 中，不被改写
        raw = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertEqual(len(raw["frames"][0]["blocks"]), 2)

    def test_control_chars_and_blank_lines_removed(self):
        transcript = self.write_transcript([make_segment(0, 0.0, 10.0, "语音")])
        manifest = self.write_manifest([
            make_frame("frame_0000", 5.0, "", blocks=[
                {"text": "正常\x00文本", "score": 0.9},
                {"text": "   ", "score": 0.9},
            ]),
        ])

        contexts, _ = build_learning_contexts("c1", transcript, manifest)

        self.assertIn("正常文本", contexts[0].screen_text)
        self.assertNotIn("\x00", contexts[0].screen_text)
        self.assertEqual(contexts[0].ocr_blank_removed, 1)


class TestCoverageStats(FusionTestBase):
    def test_partial_coverage_is_not_full(self):
        segments = [make_segment(0, 410.0, 500.0, "语音")]
        transcript = self.write_transcript(segments, duration=1000.0)
        manifest = self.write_manifest([
            make_frame("frame_0000", 410.0, "A"),
            make_frame("frame_0001", 465.0, "B"),
        ])

        contexts, meta = build_learning_contexts("c1", transcript, manifest)
        summary = summarize_contexts(contexts, meta["duration"])

        self.assertEqual(summary["ocr_first_timestamp"], 410.0)
        self.assertEqual(summary["ocr_last_timestamp"], 465.0)
        self.assertEqual(summary["ocr_span_seconds"], 55.0)
        self.assertLess(summary["ocr_span_ratio"], 1.0)
        self.assertFalse(summary["full_coverage"])

    def test_summary_counts_modalities(self):
        transcript = self.write_transcript([
            make_segment(0, 0.0, 5.0, "A"),
            make_segment(1, 100.0, 105.0, "B"),
        ])
        manifest = self.write_manifest([make_frame("frame_0000", 3.0, "画面")])

        contexts, meta = build_learning_contexts("c1", transcript, manifest)
        summary = summarize_contexts(contexts, meta["duration"])

        self.assertEqual(summary["total_contexts"], 2)
        self.assertEqual(summary["fused"], 1)
        self.assertEqual(summary["pure_asr"], 1)
        self.assertEqual(summary["pure_ocr"], 0)


class TestDocumentAndChunks(FusionTestBase):
    def _contexts(self):
        transcript = self.write_transcript([make_segment(0, 0.0, 10.0, "语音内容")])
        manifest = self.write_manifest([make_frame("frame_0000", 5.0, "jq_schema")])
        contexts, _ = build_learning_contexts("c1", transcript, manifest)
        return contexts

    def test_document_sections_and_metadata(self):
        context = self._contexts()[0]
        document = context_to_document(context)

        self.assertIn("【语音内容】", document.page_content)
        self.assertIn("【画面内容】", document.page_content)
        self.assertEqual(document.metadata["course_id"], "c1")
        self.assertEqual(document.metadata["modalities"], "asr+ocr")
        self.assertEqual(document.metadata["frame_ids"], ["frame_0000"])
        self.assertEqual(document.metadata["frame_timestamps"], [5.0])
        self.assertEqual(document.metadata["source"], "course.json")
        self.assertEqual(document.metadata["start_time"], 0.0)
        self.assertEqual(document.metadata["end_time"], 10.0)

    def test_chunk_metadata_kept_after_split(self):
        chunks = build_chunks(self._contexts(), chunk_size=100, chunk_overlap=0)

        self.assertTrue(chunks)
        self.assertTrue(all(chunk.metadata["course_id"] == "c1" for chunk in chunks))
        self.assertTrue(any("frame_0000" in chunk.metadata["frame_ids"] for chunk in chunks))

    def test_chunk_prunes_frames_not_in_text(self):
        chunk = Document(
            page_content="【语音内容】\n语音\n\n【画面内容】\n[画面 @445.00s] A",
            metadata={
                "frame_ids": ["frame_0007", "frame_0008"],
                "frame_timestamps": [445.0, 450.0],
                "modalities": "asr+ocr",
                "ocr_covered": True,
            },
        )

        pruned = prune_chunk_frame_metadata(chunk)

        self.assertEqual(pruned.metadata["frame_ids"], ["frame_0007"])
        self.assertEqual(pruned.metadata["frame_timestamps"], [445.0])
        self.assertEqual(pruned.metadata["modalities"], "asr+ocr")

    def test_chunk_without_screen_marker_is_asr_only(self):
        chunk = Document(
            page_content="【语音内容】\n只有语音",
            metadata={
                "frame_ids": ["frame_0007"],
                "frame_timestamps": [445.0],
                "modalities": "asr+ocr",
                "ocr_covered": True,
            },
        )

        pruned = prune_chunk_frame_metadata(chunk)
        self.assertEqual(pruned.metadata["frame_ids"], [])
        self.assertFalse(pruned.metadata["ocr_covered"])
        self.assertEqual(pruned.metadata["modalities"], "asr")


class TestChunkerCompatibility(unittest.TestCase):
    def test_pure_asr_metadata_unchanged(self):
        documents = [
            Document(page_content="A", metadata={
                "source": "a.json", "start_time": 0.0, "end_time": 1.0, "segment_id": 0}),
            Document(page_content="B", metadata={
                "source": "a.json", "start_time": 1.0, "end_time": 2.0, "segment_id": 1}),
        ]

        merged = merge_documents(documents, merge_size=500)

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].page_content, "A\nB")
        self.assertEqual(merged[0].metadata["source"], "a.json")
        self.assertEqual(merged[0].metadata["start_time"], 0.0)
        self.assertEqual(merged[0].metadata["end_time"], 2.0)

    def test_frames_aggregated_when_merging(self):
        documents = [
            Document(page_content="A", metadata={
                "course_id": "c1", "source": "a.json", "start_time": 0.0, "end_time": 1.0,
                "modalities": "asr+ocr", "frame_ids": ["f0"], "frame_timestamps": [0.5],
                "ocr_covered": True}),
            Document(page_content="B", metadata={
                "course_id": "c1", "source": "a.json", "start_time": 1.0, "end_time": 2.0,
                "modalities": "asr", "frame_ids": [], "frame_timestamps": []}),
        ]

        merged = merge_documents(documents, merge_size=500)

        self.assertEqual(merged[0].metadata["frame_ids"], ["f0"])
        self.assertEqual(merged[0].metadata["frame_timestamps"], [0.5])
        self.assertEqual(merged[0].metadata["modalities"], "asr+ocr")
        self.assertTrue(merged[0].metadata["ocr_covered"])

    def test_cross_course_not_merged(self):
        documents = [
            Document(page_content="A", metadata={
                "course_id": "c1", "source": "a.json", "start_time": 0.0, "end_time": 1.0}),
            Document(page_content="B", metadata={
                "course_id": "c2", "source": "b.json", "start_time": 2.0, "end_time": 3.0}),
        ]

        merged = merge_documents(documents, merge_size=500)

        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0].metadata["course_id"], "c1")
        self.assertEqual(merged[1].metadata["course_id"], "c2")


class TestDeterminism(FusionTestBase):
    def test_repeated_runs_identical(self):
        transcript = self.write_transcript([
            make_segment(0, 0.0, 5.0, "A"),
            make_segment(1, 20.0, 25.0, "B"),
        ])
        manifest = self.write_manifest([
            make_frame("frame_0000", 3.0, "X"),
            make_frame("frame_0001", 22.0, "Y"),
        ])

        first, _ = build_learning_contexts("c1", transcript, manifest)
        second, _ = build_learning_contexts("c1", transcript, manifest)

        first_json = json.dumps([c.to_dict() for c in first], ensure_ascii=False, sort_keys=True)
        second_json = json.dumps([c.to_dict() for c in second], ensure_ascii=False, sort_keys=True)
        self.assertEqual(first_json, second_json)


if __name__ == "__main__":
    unittest.main()
