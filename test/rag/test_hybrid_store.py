"""
混合检索 Collection（hybrid_store）单元测试

全部使用 Mock，不连接 Milvus、不调用 Embedding API、不写入任何数据。
"""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from pymilvus import DataType, FunctionType

from studylens.rag import hybrid_store as hs


def make_vector():
    return [0.0] * hs.VECTOR_DIMENSION


def make_source_record(chunk_id=1):
    return {
        "id": chunk_id,
        "vector": make_vector(),
        "text": "课程文本",
        "course_id": "c1",
        "source": "a.json",
        "start_time": 1.0,
        "end_time": 2.0,
    }


class TestCreateHybridCollection(unittest.TestCase):
    """Schema / 索引 / BM25 Function 配置"""

    def test_schema_contains_bm25_config(self):
        client = MagicMock()
        client.has_collection.return_value = False

        created = hs.create_hybrid_collection(client)

        self.assertTrue(created)

        kwargs = client.create_collection.call_args.kwargs
        self.assertEqual(kwargs["collection_name"], hs.HYBRID_COLLECTION_NAME)

        schema = kwargs["schema"]
        fields = {field.name: field for field in schema.fields}

        # 主键显式指定，保证能复用原始 Chunk ID
        self.assertTrue(fields["id"].is_primary)
        self.assertFalse(fields["id"].auto_id)

        # Dense 向量维度保持一致
        self.assertEqual(fields["vector"].params.get("dim"), hs.VECTOR_DIMENSION)

        # 稀疏向量字段
        self.assertEqual(
            fields[hs.SPARSE_FIELD_NAME].dtype,
            DataType.SPARSE_FLOAT_VECTOR,
        )

        # text 开启中文 analyzer
        self.assertTrue(fields["text"].params.get("enable_analyzer"))
        # pymilvus 会把 analyzer 配置序列化成 JSON 字符串
        self.assertEqual(
            json.loads(fields["text"].params.get("analyzer_params")),
            hs.ANALYZER_PARAMS,
        )

        # BM25 Function：text -> sparse_vector
        functions = schema.functions
        self.assertEqual(len(functions), 1)
        self.assertEqual(functions[0].type, FunctionType.BM25)
        self.assertEqual(list(functions[0].input_field_names), ["text"])
        self.assertEqual(
            list(functions[0].output_field_names),
            [hs.SPARSE_FIELD_NAME],
        )

        # 索引：Dense 用 COSINE，Sparse 用 BM25
        index_mock = client.prepare_index_params.return_value
        index_calls = index_mock.add_index.call_args_list
        self.assertEqual(index_calls[0].kwargs["metric_type"], "COSINE")
        self.assertEqual(
            index_calls[1].kwargs["index_type"],
            "SPARSE_INVERTED_INDEX",
        )
        self.assertEqual(index_calls[1].kwargs["metric_type"], "BM25")

    def test_idempotent_when_collection_exists(self):
        client = MagicMock()
        client.has_collection.return_value = True

        created = hs.create_hybrid_collection(client)

        self.assertFalse(created)
        client.create_collection.assert_not_called()


class TestFetchSourceChunks(unittest.TestCase):
    """只读读取旧 Collection"""

    def test_pagination(self):
        client = MagicMock()
        client.has_collection.return_value = True
        client.query.side_effect = [
            [{"id": 1}, {"id": 2}],
            [{"id": 3}],
        ]

        records = hs.fetch_source_chunks(client, batch_size=2)

        self.assertEqual([r["id"] for r in records], [1, 2, 3])
        self.assertEqual(client.query.call_count, 2)

        first = client.query.call_args_list[0].kwargs
        second = client.query.call_args_list[1].kwargs
        self.assertEqual(first["offset"], 0)
        self.assertEqual(first["limit"], 2)
        self.assertEqual(second["offset"], 2)
        # 查询字段必须包含 vector，迁移时直接复用旧向量
        self.assertIn("vector", first["output_fields"])

    def test_missing_collection_returns_empty(self):
        client = MagicMock()
        client.has_collection.return_value = False

        self.assertEqual(hs.fetch_source_chunks(client), [])
        client.query.assert_not_called()

    def test_invalid_batch_size(self):
        client = MagicMock()
        for value in [0, -1, "10", None, True]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    hs.fetch_source_chunks(client, batch_size=value)


class TestBuildHybridRow(unittest.TestCase):
    """旧记录 → 新集合插入行"""

    def test_valid_row(self):
        row = hs.build_hybrid_row(make_source_record(7))

        self.assertEqual(row["id"], 7)
        self.assertEqual(row["course_id"], "c1")
        # 稀疏向量由 BM25 Function 生成，插入时不能自带
        self.assertNotIn(hs.SPARSE_FIELD_NAME, row)

    def test_bad_vector_dimension(self):
        record = make_source_record()
        record["vector"] = [0.0] * 10

        with self.assertRaises(ValueError):
            hs.build_hybrid_row(record)

    def test_empty_text(self):
        record = make_source_record()
        record["text"] = ""

        with self.assertRaises(ValueError):
            hs.build_hybrid_row(record)

    def test_none_source_falls_back_to_empty_string(self):
        record = make_source_record()
        record["source"] = None

        self.assertEqual(hs.build_hybrid_row(record)["source"], "")


class TestFetchHybridIds(unittest.TestCase):
    """迁移幂等：读取已存在主键"""

    def test_returns_set(self):
        client = MagicMock()
        client.has_collection.return_value = True
        client.query.side_effect = [[{"id": 1}, {"id": 2}], []]

        self.assertEqual(hs.fetch_hybrid_chunk_ids(client, batch_size=2), {1, 2})

    def test_missing_collection(self):
        client = MagicMock()
        client.has_collection.return_value = False

        self.assertEqual(hs.fetch_hybrid_chunk_ids(client), set())


class TestWriteCourseChunks(unittest.TestCase):
    """统一写入入口：两个 Collection 使用同一批主键"""

    @patch("studylens.rag.hybrid_store.verify_course_sync", return_value={"consistent": True})
    @patch("studylens.rag.hybrid_store.fetch_course_chunk_ids", return_value=[])
    @patch("studylens.rag.hybrid_store.insert_hybrid_records")
    @patch("studylens.rag.hybrid_store.create_hybrid_collection")
    @patch("studylens.rag.hybrid_store.insert_records")
    @patch("studylens.rag.hybrid_store.create_course_collection")
    def test_same_ids_written_to_both_collections(
        self, mock_create_old, mock_insert_old, mock_create_hybrid,
        mock_insert_hybrid, mock_fetch, mock_verify,
    ):
        mock_insert_old.return_value = {"insert_count": 1, "ids": [123]}
        mock_insert_hybrid.return_value = {"insert_count": 1}

        records = [{
            "text": "课程文本",
            "vector": make_vector(),
            "metadata": {"source": "a.json", "start_time": 1.0, "end_time": 2.0},
        }]

        result = hs.write_course_chunks(MagicMock(), records, "c1")

        rows = mock_insert_hybrid.call_args[0][1]
        self.assertEqual(rows[0]["id"], 123)
        self.assertEqual(result["dense_inserted"], 1)
        self.assertEqual(result["hybrid_inserted"], 1)
        self.assertEqual(result["ids"], ["123"])
        mock_create_old.assert_called_once()
        mock_create_hybrid.assert_called_once()
        # 写入后必须做一致性校验
        mock_verify.assert_called_once()

    @patch("studylens.rag.hybrid_store.insert_hybrid_records")
    @patch("studylens.rag.hybrid_store.fetch_course_chunk_ids", return_value=[1, 2])
    def test_existing_data_rejected(self, mock_fetch, mock_insert_hybrid):
        records = [{
            "text": "课程文本",
            "vector": make_vector(),
            "metadata": {"source": "a.json", "start_time": 1.0, "end_time": 2.0},
        }]

        with self.assertRaises(ValueError):
            hs.write_course_chunks(MagicMock(), records, "c1")

        mock_insert_hybrid.assert_not_called()

    @patch("studylens.rag.hybrid_store.verify_course_sync", return_value={
        "consistent": False, "missing_ids": [2], "extra_ids": [],
    })
    @patch("studylens.rag.hybrid_store.fetch_course_chunk_ids", return_value=[])
    @patch("studylens.rag.hybrid_store.insert_hybrid_records")
    @patch("studylens.rag.hybrid_store.create_hybrid_collection")
    @patch("studylens.rag.hybrid_store.insert_records")
    @patch("studylens.rag.hybrid_store.create_course_collection")
    def test_verification_failure_raises_sync_error(
        self, mock_create_old, mock_insert_old, mock_create_hybrid,
        mock_insert_hybrid, mock_fetch, mock_verify,
    ):
        mock_insert_old.return_value = {"insert_count": 1, "ids": [123]}
        mock_insert_hybrid.return_value = {"insert_count": 1}

        records = [{
            "text": "课程文本",
            "vector": make_vector(),
            "metadata": {"source": "a.json", "start_time": 1.0, "end_time": 2.0},
        }]

        with self.assertRaises(hs.SyncError):
            hs.write_course_chunks(MagicMock(), records, "c1")

    @patch("studylens.rag.hybrid_store.insert_hybrid_records")
    @patch("studylens.rag.hybrid_store.create_hybrid_collection")
    @patch("studylens.rag.hybrid_store.insert_records")
    @patch("studylens.rag.hybrid_store.create_course_collection")
    @patch("studylens.rag.hybrid_store.fetch_course_chunk_ids", return_value=[])
    def test_hybrid_write_failure_raises_sync_error(
        self, mock_fetch, mock_create_old, mock_insert_old,
        mock_create_hybrid, mock_insert_hybrid,
    ):
        mock_insert_old.return_value = {"insert_count": 1, "ids": [123]}
        mock_insert_hybrid.side_effect = RuntimeError("新库不可写")

        records = [{
            "text": "课程文本",
            "vector": make_vector(),
            "metadata": {"source": "a.json", "start_time": 1.0, "end_time": 2.0},
        }]

        with self.assertRaises(hs.SyncError) as ctx:
            hs.write_course_chunks(MagicMock(), records, "c1")

        self.assertEqual(ctx.exception.course_id, "c1")

    @patch("studylens.rag.hybrid_store.fetch_course_chunk_ids", return_value=[])
    @patch("studylens.rag.hybrid_store.insert_records")
    @patch("studylens.rag.hybrid_store.create_course_collection")
    def test_id_count_mismatch_raises(self, mock_create_old, mock_insert_old, mock_fetch):
        mock_insert_old.return_value = {"insert_count": 1, "ids": []}

        records = [{
            "text": "课程文本",
            "vector": make_vector(),
            "metadata": {"source": "a.json", "start_time": 1.0, "end_time": 2.0},
        }]

        with self.assertRaises(hs.SyncError):
            hs.write_course_chunks(MagicMock(), records, "c1")

    def test_empty_records(self):
        result = hs.write_course_chunks(MagicMock(), [], "c1")

        self.assertEqual(result["dense_inserted"], 0)
        self.assertEqual(result["ids"], [])


class TestDeleteCourseChunks(unittest.TestCase):
    """统一删除入口"""

    def test_requires_confirm(self):
        with self.assertRaises(ValueError):
            hs.delete_course_chunks(MagicMock(), "c1")

    def test_deletes_from_both_collections(self):
        client = MagicMock()
        client.has_collection.return_value = True
        client.delete.side_effect = [{"delete_count": 3}, {"delete_count": 3}]

        result = hs.delete_course_chunks(client, "c1", confirm=True)

        self.assertEqual(result["dense_deleted"], 3)
        self.assertEqual(result["hybrid_deleted"], 3)
        self.assertEqual(client.delete.call_count, 2)
        for call in client.delete.call_args_list:
            self.assertEqual(call.kwargs["filter"], 'course_id == "c1"')

    def test_invalid_course_id_rejected(self):
        with self.assertRaises(ValueError):
            hs.delete_course_chunks(MagicMock(), "*", confirm=True)


if __name__ == "__main__":
    unittest.main()
