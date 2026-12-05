"""
Retriever 课程检索测试

说明：
- 自动化用例全部使用 Mock，不会调用 Embedding API，也不会连接或修改 Milvus。
- 默认直接运行本文件执行单元测试；
  加 --manual 参数时执行真实课程检索（会调用一次真实 Embedding API）。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# 把项目 src 目录加入模块搜索路径，保证直接运行也能导入 studylens
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.rag.retriever import retrieve

REAL_COURSE_ID = "jsonloader_real_001"
QUESTION = "LangChain 中的 JSONLoader 是什么？"


def make_hit():
    """构造一条 Milvus 原始检索结果"""
    return {
        "id": 101,
        "distance": 0.87,
        "entity": {
            "text": "JSONLoader 用于把 JSON 数据加载为 Document。",
            "course_id": REAL_COURSE_ID,
            "source": "JSONLoader.json",
            "start_time": 1.0,
            "end_time": 9.0,
        },
    }


class TestRetrieveValidation(unittest.TestCase):
    """问题、课程 ID、top_k 的入参校验"""

    def test_empty_question_rejected(self):
        for value in ["", "   ", None, 123]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    retrieve(value, REAL_COURSE_ID)

    def test_invalid_course_id_rejected(self):
        for value in ["", "   ", "*", 'x" or 1 == 1', None]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    retrieve(QUESTION, value)

    def test_invalid_top_k_rejected(self):
        for value in [0, -1, "5", None, True]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    retrieve(QUESTION, REAL_COURSE_ID, top_k=value)

    @patch("studylens.rag.retriever.connect_milvus")
    @patch("studylens.rag.retriever.embed_query")
    def test_validation_happens_before_embedding_or_connection(
        self, mock_embed, mock_connect
    ):
        with self.assertRaises(ValueError):
            retrieve("", REAL_COURSE_ID)

        # 参数非法时不应调用 Embedding，也不应连接数据库
        mock_embed.assert_not_called()
        mock_connect.assert_not_called()


class TestRetrieveFlow(unittest.TestCase):
    """完整检索流程"""

    @patch("studylens.rag.retriever.connect_milvus")
    @patch("studylens.rag.retriever.embed_query")
    def test_retrieve_success(self, mock_embed, mock_connect):
        mock_embed.return_value = [0.0] * 1024

        client = MagicMock()
        client.search.return_value = [[make_hit()]]
        mock_connect.return_value = client

        results = retrieve(QUESTION, REAL_COURSE_ID, top_k=3)

        # 问题原样传给 embed_query
        mock_embed.assert_called_once_with(QUESTION)

        # 检索参数包含 top_k 与课程过滤条件
        kwargs = client.search.call_args.kwargs
        self.assertEqual(kwargs["limit"], 3)
        self.assertEqual(
            kwargs["filter"],
            f'course_id == "{REAL_COURSE_ID}"',
        )

        # 统一结果结构
        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0],
            {
                "id": 101,
                "text": "JSONLoader 用于把 JSON 数据加载为 Document。",
                "score": 0.87,
                "course_id": REAL_COURSE_ID,
                "source": "JSONLoader.json",
                "start_time": 1.0,
                "end_time": 9.0,
            },
        )

        # 检索结束后关闭连接
        client.close.assert_called_once()

    @patch("studylens.rag.retriever.connect_milvus")
    @patch("studylens.rag.retriever.embed_query")
    def test_retrieve_flat_hit_is_supported(self, mock_embed, mock_connect):
        """兼容部分版本直接平铺字段的结果结构"""
        mock_embed.return_value = [0.0] * 1024

        client = MagicMock()
        client.search.return_value = [[
            {
                "id": 7,
                "distance": 0.5,
                "text": "平铺结果",
                "course_id": REAL_COURSE_ID,
                "source": "JSONLoader.json",
                "start_time": 0.0,
                "end_time": 1.0,
            }
        ]]
        mock_connect.return_value = client

        results = retrieve(QUESTION, REAL_COURSE_ID)

        self.assertEqual(results[0]["id"], 7)
        self.assertEqual(results[0]["text"], "平铺结果")


class TestRetrieveEmptyResult(unittest.TestCase):
    """空结果处理"""

    @patch("studylens.rag.retriever.connect_milvus")
    @patch("studylens.rag.retriever.embed_query")
    def test_empty_results(self, mock_embed, mock_connect):
        mock_embed.return_value = [0.0] * 1024

        client = MagicMock()
        client.search.return_value = []
        mock_connect.return_value = client

        self.assertEqual(retrieve(QUESTION, REAL_COURSE_ID), [])

    @patch("studylens.rag.retriever.connect_milvus")
    @patch("studylens.rag.retriever.embed_query")
    def test_empty_hit_list(self, mock_embed, mock_connect):
        mock_embed.return_value = [0.0] * 1024

        client = MagicMock()
        client.search.return_value = [[]]
        mock_connect.return_value = client

        self.assertEqual(retrieve(QUESTION, REAL_COURSE_ID), [])


class TestRetrieveExceptionHandling(unittest.TestCase):
    """异常时仍能正确关闭连接"""

    @patch("studylens.rag.retriever.connect_milvus")
    @patch("studylens.rag.retriever.embed_query")
    def test_search_exception_closes_client(self, mock_embed, mock_connect):
        mock_embed.return_value = [0.0] * 1024

        client = MagicMock()
        client.search.side_effect = RuntimeError("检索失败")
        mock_connect.return_value = client

        with self.assertRaises(RuntimeError):
            retrieve(QUESTION, REAL_COURSE_ID)

        client.close.assert_called_once()

    @patch("studylens.rag.retriever.connect_milvus")
    @patch("studylens.rag.retriever.embed_query")
    def test_embedding_exception_does_not_connect(self, mock_embed, mock_connect):
        mock_embed.side_effect = RuntimeError("Embedding 服务不可用")

        with self.assertRaises(RuntimeError):
            retrieve(QUESTION, REAL_COURSE_ID)

        # 向量化失败时还没有连接数据库，不应尝试关闭
        mock_connect.assert_not_called()


def run_manual_check():
    """
    手动真实检索：会调用一次真实 Embedding API，并只读查询 Milvus。

    不写入、不删除任何数据。
    """
    print("问题：", QUESTION)
    print("课程：", REAL_COURSE_ID)

    results = retrieve(QUESTION, REAL_COURSE_ID, top_k=5)

    print(f"\n检索到 {len(results)} 条结果：")
    for i, record in enumerate(results, 1):
        print(f"\n第 {i} 条")
        print("相似度：", record["score"])
        print("时间：", record["start_time"], "-", record["end_time"])
        print("来源：", record["source"])
        print("文本：", record["text"])


if __name__ == "__main__":
    if "--manual" in sys.argv:
        run_manual_check()
    else:
        unittest.main(argv=[sys.argv[0]])
