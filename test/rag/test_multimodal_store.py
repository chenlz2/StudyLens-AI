"""
多模态集合 Schema 与数据来源解析测试（P4.1）

全部离线：不连接 Milvus、不创建集合、不调用 Embedding。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from pymilvus import DataType

from studylens.rag import multimodal_store as ms
from studylens.settings import settings

COURSE_ID = "jsonloader_real_001"


def make_chunk(**overrides):
    chunk = {
        "page_content": "【语音内容】\n第一段语音\n\n【画面内容】\n[画面 @445.00s] class JSoNLoader(BaseLoader)",
        "metadata": {
            "course_id": COURSE_ID,
            "source": "JSONLoader.json",
            "start_time": 425.12,
            "end_time": 454.72,
            "modalities": "asr+ocr",
            "frame_ids": ["frame_0007"],
            "frame_timestamps": [445.0],
            "segment_ids": ["seg_1"],
            "ocr_covered": True,
            "window_id": f"{COURSE_ID}:w0015",
        },
    }
    chunk.update(overrides)
    return chunk


class TestDataSourceResolution(unittest.TestCase):
    """数据来源与检索模式是两个独立维度"""

    def test_default_is_asr(self):
        self.assertEqual(settings.rag_data_source, "asr")
        target = ms.resolve_data_source("asr")
        self.assertEqual(target.data_source, "asr")
        self.assertEqual(target.dense_collection, settings.milvus_collection)
        self.assertEqual(target.hybrid_collection, settings.milvus_hybrid_collection)
        self.assertNotIn("frame_ids", target.output_fields)

    def test_multimodal_target(self):
        target = ms.resolve_data_source("multimodal")
        self.assertEqual(target.data_source, "multimodal")
        # 多模态集合同时承载 Dense 与 BM25
        self.assertEqual(target.dense_collection, settings.milvus_multimodal_collection)
        self.assertEqual(target.hybrid_collection, settings.milvus_multimodal_collection)
        for field in (
            "modalities",
            "frame_ids",
            "frame_timestamps",
            "asr_segment_ids",
            "ocr_covered",
            "window_id",
        ):
            self.assertIn(field, target.output_fields)

    def test_invalid_data_source_rejected(self):
        for value in ["ocr", "asr+ocr", "", "  "]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ms.resolve_data_source(value)

    def test_non_string_data_source_rejected(self):
        with self.assertRaises(ValueError):
            ms.resolve_data_source(123)


class TestChunkId(unittest.TestCase):
    """可人工核验的稳定主键"""

    def test_format(self):
        self.assertEqual(ms.multimodal_chunk_id(COURSE_ID, 7), f"{COURSE_ID}:mm0007")

    def test_invalid_course_id(self):
        for value in ["", "a b", 'x" or 1==1']:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ms.multimodal_chunk_id(value, 0)

    def test_invalid_index(self):
        for value in [-1, True, "0"]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ms.multimodal_chunk_id(COURSE_ID, value)


class TestChunkValidation(unittest.TestCase):
    """入库前的结构校验"""

    def test_valid_chunk_passes(self):
        self.assertEqual(ms.validate_chunk_for_ingestion(make_chunk()), [])

    def test_empty_text_rejected(self):
        issues = ms.validate_chunk_for_ingestion(make_chunk(page_content="  "))
        self.assertTrue(any("文本为空" in item for item in issues))

    def test_text_too_long_rejected(self):
        issues = ms.validate_chunk_for_ingestion(
            make_chunk(page_content="a" * (ms.TEXT_MAX_LENGTH + 1))
        )
        self.assertTrue(any("超过上限" in item for item in issues))

    def test_missing_window_id_rejected(self):
        chunk = make_chunk()
        chunk["metadata"].pop("window_id")
        issues = ms.validate_chunk_for_ingestion(chunk)
        self.assertTrue(any("window_id" in item for item in issues))

    def test_frame_metadata_mismatch_rejected(self):
        chunk = make_chunk()
        chunk["metadata"]["frame_timestamps"] = [445.0, 450.0]
        issues = ms.validate_chunk_for_ingestion(chunk)
        self.assertTrue(any("数量不一致" in item for item in issues))

    def test_ocr_without_frames_rejected(self):
        chunk = make_chunk()
        chunk["metadata"]["frame_ids"] = []
        chunk["metadata"]["frame_timestamps"] = []
        issues = ms.validate_chunk_for_ingestion(chunk)
        self.assertTrue(any("没有任何 frame_ids" in item for item in issues))

    def test_frames_without_ocr_modality_rejected(self):
        chunk = make_chunk()
        chunk["metadata"]["modalities"] = "asr"
        issues = ms.validate_chunk_for_ingestion(chunk)
        self.assertTrue(any("未包含 ocr" in item for item in issues))

    def test_time_order_validated(self):
        chunk = make_chunk()
        chunk["metadata"]["start_time"] = 500.0
        chunk["metadata"]["end_time"] = 400.0
        issues = ms.validate_chunk_for_ingestion(chunk)
        self.assertTrue(any("end_time" in item for item in issues))


class TestRowBuilding(unittest.TestCase):
    """插入行构建"""

    def test_row_keeps_source_tracking(self):
        row = ms.build_multimodal_row(make_chunk(), "cid-1", [0.0] * 1024)

        self.assertEqual(row["id"], "cid-1")
        self.assertEqual(row["modalities"], "asr+ocr")
        self.assertEqual(row["frame_ids"], ["frame_0007"])
        self.assertEqual(row["frame_timestamps"], [445.0])
        self.assertEqual(row["asr_segment_ids"], ["seg_1"])
        self.assertTrue(row["ocr_covered"])
        self.assertEqual(row["window_id"], f"{COURSE_ID}:w0015")
        # 稀疏向量由 BM25 Function 生成，行里不应出现
        self.assertNotIn("sparse_vector", row)

    def test_vector_dimension_validated(self):
        with self.assertRaises(ValueError):
            ms.build_multimodal_row(make_chunk(), "cid-1", [0.0] * 3)

    def test_invalid_chunk_rejected(self):
        with self.assertRaises(ValueError):
            ms.build_multimodal_row(make_chunk(page_content=""), "cid-1", [0.0] * 1024)


class TestSchema(unittest.TestCase):
    """Schema 定义（离线构建，不创建远程集合）"""

    def _create(self):
        client = MagicMock()
        client.has_collection.return_value = False
        created = ms.create_multimodal_collection(client)
        schema = client.create_collection.call_args.kwargs["schema"]
        return created, client, schema.to_dict()

    def test_idempotent_when_collection_exists(self):
        client = MagicMock()
        client.has_collection.return_value = True

        self.assertFalse(ms.create_multimodal_collection(client))
        client.create_collection.assert_not_called()

    def test_primary_key_and_vectors(self):
        created, _, schema = self._create()
        self.assertTrue(created)

        fields = {field["name"]: field for field in schema["fields"]}
        self.assertIs(fields["id"]["type"], DataType.VARCHAR)
        self.assertTrue(fields["id"]["is_primary"])
        self.assertFalse(schema["auto_id"])

        self.assertIs(fields["vector"]["type"], DataType.FLOAT_VECTOR)
        self.assertEqual(fields["vector"]["params"]["dim"], 1024)
        self.assertIs(fields["sparse_vector"]["type"], DataType.SPARSE_FLOAT_VECTOR)

    def test_multimodal_source_fields_use_array(self):
        _, _, schema = self._create()
        fields = {field["name"]: field for field in schema["fields"]}

        for name in ("frame_ids", "asr_segment_ids"):
            self.assertIs(fields[name]["type"], DataType.ARRAY)
            self.assertIs(fields[name]["element_type"], DataType.VARCHAR)

        self.assertIs(fields["frame_timestamps"]["type"], DataType.ARRAY)
        self.assertIs(fields["frame_timestamps"]["element_type"], DataType.DOUBLE)
        self.assertIs(fields["ocr_covered"]["type"], DataType.BOOL)
        self.assertIs(fields["modalities"]["type"], DataType.VARCHAR)

    def test_bm25_function_defined(self):
        _, _, schema = self._create()
        functions = schema["functions"]
        self.assertEqual(len(functions), 1)
        self.assertEqual(functions[0]["input_field_names"], ["text"])
        self.assertEqual(functions[0]["output_field_names"], [ms.SPARSE_FIELD_NAME])


class TestFetchIdsFilter(unittest.TestCase):
    """VARCHAR 主键不能用 INT64 的过滤表达式"""

    def test_varchar_primary_key_filter(self):
        client = MagicMock()
        client.has_collection.return_value = True
        client.query.return_value = []

        ms.fetch_multimodal_chunk_ids(client)

        kwargs = client.query.call_args.kwargs
        self.assertEqual(kwargs["collection_name"], settings.milvus_multimodal_collection)
        self.assertEqual(kwargs["filter"], 'id != ""')


class TestIndexStatus(unittest.TestCase):
    """检索前的可用性检查"""

    def test_index_unavailable(self):
        client = MagicMock()
        client.has_collection.return_value = False

        self.assertEqual(
            ms.multimodal_index_status(client, COURSE_ID),
            ms.STATUS_INDEX_UNAVAILABLE,
        )

    def test_course_not_indexed(self):
        client = MagicMock()
        client.has_collection.return_value = True
        client.query.return_value = []

        self.assertEqual(
            ms.multimodal_index_status(client, COURSE_ID),
            ms.STATUS_COURSE_NOT_INDEXED,
        )

    def test_ok(self):
        client = MagicMock()
        client.has_collection.return_value = True
        client.query.return_value = [{"id": "jsonloader_real_001:mm0001"}]

        self.assertEqual(ms.multimodal_index_status(client, COURSE_ID), ms.STATUS_OK)

    def test_invalid_course_rejected_before_query(self):
        client = MagicMock()

        with self.assertRaises(ValueError):
            ms.multimodal_index_status(client, "bad id")

        client.has_collection.assert_not_called()


if __name__ == "__main__":
    unittest.main()
