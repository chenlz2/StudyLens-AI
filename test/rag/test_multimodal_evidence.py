"""
多模态 Evidence / Citation 元数据传递测试（P4.1）

验证真实画面时间戳与模态来源能沿现有数据结构传递，
同时 ASR 来源的结构保持不变。
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.evidence import Citation, Evidence, extract_citations

COURSE_ID = "jsonloader_real_001"


def make_multimodal_record():
    return {
        "id": "jsonloader_real_001:mm0024",
        "course_id": COURSE_ID,
        "text": "【画面内容】[画面 @450.00s] pip install-Ujq",
        "score": 0.88,
        "source": "JSONLoader.json",
        "start_time": 425.12,
        "end_time": 454.72,
        "modalities": "asr+ocr",
        "frame_ids": ["frame_0007", "frame_0008"],
        "frame_timestamps": [445.0, 450.0],
        "asr_segment_ids": ["seg_15"],
        "ocr_covered": True,
        "window_id": f"{COURSE_ID}:w0015",
    }


def make_asr_record():
    return {
        "id": 470775019663791303,
        "course_id": COURSE_ID,
        "text": "这里其实主要就有四个核心的参数",
        "score": 0.81,
        "source": "JSONLoader.json",
        "start_time": 963.12,
        "end_time": 1012.52,
    }


class TestEvidenceMetadata(unittest.TestCase):
    def test_multimodal_fields_parsed(self):
        evidence = Evidence.from_record(make_multimodal_record(), mode="dense", rank=1)

        self.assertEqual(evidence.modalities, ("asr", "ocr"))
        self.assertEqual(evidence.frame_ids, ("frame_0007", "frame_0008"))
        self.assertEqual(evidence.frame_timestamps, (445.0, 450.0))
        self.assertTrue(evidence.ocr_covered)
        self.assertEqual(evidence.window_id, f"{COURSE_ID}:w0015")
        # 主键统一转字符串，与旧集合口径一致
        self.assertEqual(evidence.chunk_id, "jsonloader_real_001:mm0024")

    def test_asr_record_keeps_previous_structure(self):
        evidence = Evidence.from_record(make_asr_record())

        self.assertEqual(evidence.chunk_id, "470775019663791303")
        self.assertEqual(evidence.modalities, ())
        self.assertEqual(evidence.frame_ids, ())
        self.assertEqual(evidence.frame_timestamps, ())
        self.assertFalse(evidence.ocr_covered)
        self.assertIsNone(evidence.window_id)

    def test_context_dict_contract_unchanged(self):
        record = make_multimodal_record()
        context = Evidence.from_record(record).to_context_dict()

        # V1 上下文格式不变，不把多模态字段混进 LLM 上下文
        self.assertEqual(
            set(context),
            {"text", "source", "start_time", "end_time"},
        )

    def test_list_modalities_supported(self):
        record = make_asr_record()
        record["modalities"] = ["asr", "ocr"]

        self.assertEqual(
            Evidence.from_record(record).modalities,
            ("asr", "ocr"),
        )


class TestCitationMetadata(unittest.TestCase):
    def test_citation_carries_modality_and_frames(self):
        evidence = (Evidence.from_record(make_multimodal_record(), rank=1),)

        citations = extract_citations("依据 [资料1] 可确认。", evidence)

        self.assertEqual(len(citations), 1)
        citation = citations[0]
        self.assertEqual(citation.modalities, ("asr", "ocr"))
        self.assertEqual(citation.frame_ids, ("frame_0007", "frame_0008"))
        self.assertEqual(citation.frame_timestamps, (445.0, 450.0))
        self.assertTrue(citation.ocr_covered)
        self.assertEqual(citation.window_id, f"{COURSE_ID}:w0015")

    def test_citation_defaults_for_asr(self):
        evidence = (Evidence.from_record(make_asr_record(), rank=1),)

        citation = extract_citations("[资料1]", evidence)[0]

        self.assertEqual(citation.modalities, ())
        self.assertEqual(citation.frame_ids, ())
        self.assertFalse(citation.ocr_covered)

    def test_citation_from_evidence_directly(self):
        evidence = Evidence.from_record(make_multimodal_record(), rank=2)

        citation = Citation.from_evidence(evidence, 2)

        self.assertEqual(citation.evidence_index, 2)
        self.assertEqual(citation.frame_timestamps, (445.0, 450.0))


if __name__ == "__main__":
    unittest.main()
