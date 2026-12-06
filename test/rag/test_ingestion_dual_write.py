"""
ingestion 双库写入单元测试

全部 Mock：不读取真实文件、不调用 Embedding、不连接 Milvus。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.rag import ingestion
from studylens.rag.hybrid_store import SyncError

COURSE_ID = "c_new"


def make_chunk(text):
    chunk = MagicMock()
    chunk.page_content = text
    chunk.metadata = {"source": "a.json", "start_time": 0.0, "end_time": 1.0}
    return chunk


class TestIngestionDualWrite(unittest.TestCase):
    @patch("studylens.rag.ingestion.write_course_chunks")
    @patch("studylens.rag.ingestion.hybrid_course_exists")
    @patch("studylens.rag.ingestion.course_exists")
    @patch("studylens.rag.ingestion.connect_milvus")
    @patch("studylens.rag.ingestion.embed_documents")
    @patch("studylens.rag.ingestion.process_documents")
    @patch("studylens.rag.ingestion.load_documents")
    def test_success_embeds_once_and_writes_both(
        self, mock_load, mock_process, mock_embed, mock_connect,
        mock_course_exists, mock_hybrid_exists, mock_write,
    ):
        mock_load.return_value = [MagicMock(), MagicMock()]
        mock_process.return_value = [make_chunk("t1"), make_chunk("t2")]
        mock_embed.return_value = [[0.1], [0.2]]
        mock_course_exists.return_value = False
        mock_hybrid_exists.return_value = False
        mock_write.return_value = {
            "dense_inserted": 2, "hybrid_inserted": 2, "ids": ["1", "2"],
        }

        client = MagicMock()
        mock_connect.return_value = client

        result = ingestion.ingest_course("x.json", COURSE_ID)

        # 同一批文本只做一次 Embedding
        mock_embed.assert_called_once_with(["t1", "t2"])

        # 交给统一入口写两库，records 与服务端一致
        _, records, cid = mock_write.call_args[0]
        self.assertEqual(cid, COURSE_ID)
        self.assertEqual([r["text"] for r in records], ["t1", "t2"])
        self.assertEqual(records[0]["vector"], [0.1])

        self.assertEqual(result["inserted_count"], 2)
        self.assertEqual(result["hybrid_inserted"], 2)
        self.assertEqual(result["sync_status"], "ok")
        client.close.assert_called_once()

    @patch("studylens.rag.ingestion.write_course_chunks")
    @patch("studylens.rag.ingestion.hybrid_course_exists")
    @patch("studylens.rag.ingestion.course_exists")
    @patch("studylens.rag.ingestion.connect_milvus")
    @patch("studylens.rag.ingestion.embed_documents")
    @patch("studylens.rag.ingestion.process_documents")
    @patch("studylens.rag.ingestion.load_documents")
    def test_duplicate_in_old_collection_rejected(
        self, mock_load, mock_process, mock_embed, mock_connect,
        mock_course_exists, mock_hybrid_exists, mock_write,
    ):
        mock_course_exists.return_value = True
        mock_hybrid_exists.return_value = False

        with self.assertRaises(ValueError):
            ingestion.ingest_course("x.json", COURSE_ID)

        # 任何库已存在都不允许重新 Embedding / 写入
        mock_embed.assert_not_called()
        mock_write.assert_not_called()

    @patch("studylens.rag.ingestion.write_course_chunks")
    @patch("studylens.rag.ingestion.hybrid_course_exists")
    @patch("studylens.rag.ingestion.course_exists")
    @patch("studylens.rag.ingestion.connect_milvus")
    @patch("studylens.rag.ingestion.embed_documents")
    @patch("studylens.rag.ingestion.process_documents")
    @patch("studylens.rag.ingestion.load_documents")
    def test_duplicate_in_hybrid_collection_rejected(
        self, mock_load, mock_process, mock_embed, mock_connect,
        mock_course_exists, mock_hybrid_exists, mock_write,
    ):
        mock_course_exists.return_value = False
        mock_hybrid_exists.return_value = True

        with self.assertRaises(ValueError):
            ingestion.ingest_course("x.json", COURSE_ID)

        mock_embed.assert_not_called()
        mock_write.assert_not_called()

    @patch("studylens.rag.ingestion.record_failure")
    @patch("studylens.rag.ingestion.write_course_chunks")
    @patch("studylens.rag.ingestion.hybrid_course_exists")
    @patch("studylens.rag.ingestion.course_exists")
    @patch("studylens.rag.ingestion.connect_milvus")
    @patch("studylens.rag.ingestion.embed_documents")
    @patch("studylens.rag.ingestion.process_documents")
    @patch("studylens.rag.ingestion.load_documents")
    def test_sync_error_recorded_and_raised(
        self, mock_load, mock_process, mock_embed, mock_connect,
        mock_course_exists, mock_hybrid_exists, mock_write, mock_record,
    ):
        mock_load.return_value = [MagicMock()]
        mock_process.return_value = [make_chunk("t1")]
        mock_embed.return_value = [[0.1]]
        mock_course_exists.return_value = False
        mock_hybrid_exists.return_value = False
        mock_write.side_effect = SyncError(COURSE_ID, "新库写入失败", {"step": "insert"})

        client = MagicMock()
        mock_connect.return_value = client

        with self.assertRaises(SyncError):
            ingestion.ingest_course("x.json", COURSE_ID)

        # 失败被记录为待修复，且没有删除旧数据
        mock_record.assert_called_once_with(
            COURSE_ID, "新库写入失败", {"step": "insert"}
        )
        client.close.assert_called_once()

    @patch("studylens.rag.ingestion.write_course_chunks")
    @patch("studylens.rag.ingestion.hybrid_course_exists")
    @patch("studylens.rag.ingestion.course_exists")
    @patch("studylens.rag.ingestion.connect_milvus")
    @patch("studylens.rag.ingestion.embed_documents")
    @patch("studylens.rag.ingestion.process_documents")
    @patch("studylens.rag.ingestion.load_documents")
    def test_text_vector_count_mismatch_stops_before_write(
        self, mock_load, mock_process, mock_embed, mock_connect,
        mock_course_exists, mock_hybrid_exists, mock_write,
    ):
        mock_load.return_value = [MagicMock()]
        mock_process.return_value = [make_chunk("t1"), make_chunk("t2")]
        mock_embed.return_value = [[0.1]]
        mock_course_exists.return_value = False
        mock_hybrid_exists.return_value = False

        with self.assertRaises(ValueError):
            ingestion.ingest_course("x.json", COURSE_ID)

        mock_write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
