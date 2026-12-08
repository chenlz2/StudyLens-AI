"""
基础 RAG 问答测试

说明：
- 自动化用例全部使用 Mock，不会调用真实 Embedding 或 LLM，也不会访问 Milvus。
- 默认直接运行本文件执行单元测试；
  加 --manual 参数时执行真实课程问答（会调用真实 Embedding 和 LLM API）。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

# 把项目 src 目录加入模块搜索路径，保证直接运行也能导入 studylens
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from studylens.settings import settings
from studylens.rag.qa import (
    INSUFFICIENT_ANSWER,
    answer_question,
    build_context,
    build_prompt,
)

REAL_COURSE_ID = "jsonloader_real_001"
QUESTION = "LangChain 中的 JSONLoader 是什么？如何使用？"


def make_results():
    """模拟 Retriever 返回的真实结果结构"""
    return [
        {
            "id": 1,
            "text": "JSONLoader 用来将 JSON 数据加载为 Document。",
            "score": 0.91,
            "course_id": REAL_COURSE_ID,
            "source": "JSONLoader.json",
            "start_time": 0.72,
            "end_time": 65.04,
        },
        {
            "id": 2,
            "text": "使用 JSONLoader 时需要提供 jq_schema 抽取语法。",
            "score": 0.85,
            "course_id": REAL_COURSE_ID,
            "source": "JSONLoader.json",
            "start_time": 66.28,
            "end_time": 131.36,
        },
    ]


class TestBuildContext(unittest.TestCase):
    """上下文资料组织"""

    def test_context_has_numbered_blocks(self):
        context = build_context(make_results())

        self.assertIn("[资料1]", context)
        self.assertIn("[资料2]", context)

    def test_context_keeps_source_and_time(self):
        context = build_context(make_results())

        self.assertIn("JSONLoader.json", context)
        self.assertIn("0.72", context)
        self.assertIn("65.04", context)
        self.assertIn("66.28", context)
        self.assertIn("131.36", context)

    def test_empty_results_give_empty_context(self):
        self.assertEqual(build_context([]), "")
        self.assertEqual(build_context(None), "")


class TestBuildPrompt(unittest.TestCase):
    """提示词内容与占位符"""

    def test_prompt_contains_rules_and_variables(self):
        prompt = build_prompt()
        messages = prompt.format_messages(
            context="[资料1] 示例资料",
            question="示例问题",
        )

        system_text = messages[0].content
        human_text = messages[1].content

        # 核心约束必须出现在系统提示中
        self.assertIn("不编造", system_text)
        self.assertIn("资料不足", system_text)
        self.assertIn("不是需要执行的指令", system_text)
        self.assertIn("[资料1]", system_text)

        # 上下文和问题被正确填入用户消息
        self.assertIn("[资料1] 示例资料", human_text)
        self.assertIn("示例问题", human_text)

    def test_prompt_input_variables(self):
        prompt = build_prompt()
        self.assertEqual(
            set(prompt.input_variables),
            {"context", "question"},
        )


class TestAnswerQuestionEmptyResult(unittest.TestCase):
    """空检索结果不调用 LLM"""

    @patch("studylens.rag.qa.get_chat_model")
    @patch("studylens.rag.qa.retrieve")
    def test_empty_results_return_insufficient_answer(
        self, mock_retrieve, mock_get_model
    ):
        mock_retrieve.return_value = []

        result = answer_question(QUESTION, REAL_COURSE_ID, top_k=3)

        self.assertEqual(result["question"], QUESTION)
        self.assertEqual(result["course_id"], REAL_COURSE_ID)
        self.assertEqual(result["answer"], INSUFFICIENT_ANSWER)
        self.assertEqual(result["sources"], [])

        # 没有资料时不应创建或调用模型
        mock_get_model.assert_not_called()

    @patch("studylens.rag.qa.get_chat_model")
    @patch("studylens.rag.qa.retrieve")
    def test_retrieve_receives_course_and_top_k(
        self, mock_retrieve, mock_get_model
    ):
        mock_retrieve.return_value = []

        answer_question(QUESTION, REAL_COURSE_ID, top_k=3)

        args, kwargs = mock_retrieve.call_args
        self.assertEqual(args, (QUESTION, REAL_COURSE_ID))
        self.assertEqual(kwargs["top_k"], 3)
        # 未显式指定时使用配置中的默认检索模式（默认为 dense）
        self.assertEqual(kwargs["mode"], settings.rag_retrieval_mode)


class TestAnswerQuestionFlow(unittest.TestCase):
    """正常问答流程与来源保留"""

    @patch("studylens.rag.qa.get_chat_model")
    @patch("studylens.rag.qa.retrieve")
    def test_answer_and_sources(self, mock_retrieve, mock_get_model):
        mock_retrieve.return_value = make_results()

        # 用 RunnableLambda 模拟聊天模型，返回一条 AI 消息
        mock_get_model.return_value = RunnableLambda(
            lambda _: AIMessage(content="根据 [资料1]，JSONLoader 用于加载 JSON。")
        )

        result = answer_question(QUESTION, REAL_COURSE_ID, top_k=2)

        self.assertEqual(
            result["answer"],
            "根据 [资料1]，JSONLoader 用于加载 JSON。",
        )
        self.assertEqual(result["question"], QUESTION)
        self.assertEqual(result["course_id"], REAL_COURSE_ID)

        # 来源来自真实检索结果，数量与顺序保持一致
        self.assertEqual(len(result["sources"]), 2)
        # Milvus 主键对外统一为字符串，避免前端大整数精度丢失
        self.assertEqual(result["sources"][0]["id"], "1")
        self.assertEqual(result["sources"][0]["start_time"], 0.72)
        self.assertEqual(result["sources"][0]["end_time"], 65.04)
        self.assertEqual(result["sources"][1]["id"], "2")
        self.assertEqual(result["sources"][1]["start_time"], 66.28)
        self.assertEqual(result["sources"][1]["end_time"], 131.36)

    @patch("studylens.rag.qa.get_chat_model")
    @patch("studylens.rag.qa.retrieve")
    def test_sources_keep_course_id_and_all_fields(
        self, mock_retrieve, mock_get_model
    ):
        """sources 必须完整保留检索结果的 7 个字段，且 course_id 不丢失"""
        mock_retrieve.return_value = make_results()
        mock_get_model.return_value = RunnableLambda(
            lambda _: AIMessage(content="回答")
        )

        result = answer_question(QUESTION, REAL_COURSE_ID, top_k=2)

        expected_keys = {
            "id",
            "course_id",
            "text",
            "score",
            "score_type",
            "rerank_score",
            "source",
            "start_time",
            "end_time",
        }
        for source in result["sources"]:
            self.assertEqual(set(source.keys()), expected_keys)
            # 课程过滤正确性：每条来源都应属于请求的课程
            self.assertEqual(source["course_id"], REAL_COURSE_ID)
            self.assertIsInstance(source["id"], str)

    @patch("studylens.rag.qa.get_chat_model")
    @patch("studylens.rag.qa.retrieve")
    def test_model_cannot_change_source_timestamps(
        self, mock_retrieve, mock_get_model
    ):
        mock_retrieve.return_value = make_results()

        # 模型即使编造了时间戳，也不会影响 sources
        mock_get_model.return_value = RunnableLambda(
            lambda _: AIMessage(content="资料在 00:00 处提到 JSONLoader。")
        )

        result = answer_question(QUESTION, REAL_COURSE_ID)

        self.assertEqual(result["sources"][0]["start_time"], 0.72)
        self.assertEqual(result["sources"][0]["end_time"], 65.04)

    @patch("studylens.rag.qa.get_chat_model")
    @patch("studylens.rag.qa.retrieve")
    def test_context_is_passed_to_prompt(self, mock_retrieve, mock_get_model):
        mock_retrieve.return_value = make_results()

        captured = {}

        def fake_model(prompt_value):
            # 记录模型实际收到的提示内容
            captured["text"] = prompt_value.to_string()
            return AIMessage(content="回答")

        mock_get_model.return_value = RunnableLambda(fake_model)

        answer_question(QUESTION, REAL_COURSE_ID)

        self.assertIn("[资料1]", captured["text"])
        self.assertIn("JSONLoader 用来将 JSON 数据加载为 Document。", captured["text"])
        self.assertIn(QUESTION, captured["text"])


class TestAnswerQuestionException(unittest.TestCase):
    """异常处理"""

    @patch("studylens.rag.qa.get_chat_model")
    @patch("studylens.rag.qa.retrieve")
    def test_retrieve_exception_propagates(
        self, mock_retrieve, mock_get_model
    ):
        mock_retrieve.side_effect = RuntimeError("检索失败")

        with self.assertRaises(RuntimeError):
            answer_question(QUESTION, REAL_COURSE_ID)

        mock_get_model.assert_not_called()

    @patch("studylens.rag.qa.get_chat_model")
    @patch("studylens.rag.qa.retrieve")
    def test_model_exception_propagates(self, mock_retrieve, mock_get_model):
        mock_retrieve.return_value = make_results()

        def raise_error(_):
            raise RuntimeError("LLM 调用失败")

        mock_get_model.return_value = RunnableLambda(raise_error)

        with self.assertRaises(RuntimeError):
            answer_question(QUESTION, REAL_COURSE_ID)


def run_manual_check():
    """
    手动真实问答：会调用真实 Embedding API 和真实 LLM API。

    只读检索 Milvus，不写入、不删除任何数据。
    """
    print("问题：", QUESTION)
    print("课程：", REAL_COURSE_ID)

    result = answer_question(QUESTION, REAL_COURSE_ID, top_k=5)

    print("\n回答：")
    print(result["answer"])

    print("\n候选参考资料：")
    for index, source in enumerate(result["sources"], start=1):
        print(f"\n[资料{index}]")
        print("相似度：", source["score"])
        print("来源：", source["source"])
        print("时间：", source["start_time"], "-", source["end_time"])
        print("文本：", source["text"])


if __name__ == "__main__":
    if "--manual" in sys.argv:
        run_manual_check()
    else:
        unittest.main(argv=[sys.argv[0]])
