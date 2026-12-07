"""
RAG 检索批量评估单元测试

通过注入 retrieve_fn 模拟检索结果，不调用真实 Embedding / LLM，
不连接 Milvus 或数据库，不产生任何写操作。
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.evaluation import evaluate_retrieval as er


def _fake_retrieve_ok(question, course_id, top_k=5):
    """模拟正常检索：返回 int 类型的 Milvus 主键（贴近真实结构）。"""
    return [
        {"id": 100, "text": "a", "score": 0.9, "course_id": course_id},
        {"id": 200, "text": "b", "score": 0.8, "course_id": course_id},
    ]


def _fake_retrieve_raise(question, course_id, top_k=5):
    raise RuntimeError("mock network failure")


class TestLoadDataset(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _write(self, obj):
        path = os.path.join(self.tmp.name, "ds.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
        return path

    def test_dict_with_version(self):
        path = self._write({"version": "2.0", "questions": [{"question_id": "q1"}]})
        version, questions = er.load_dataset(path)
        self.assertEqual(version, "2.0")
        self.assertEqual(len(questions), 1)

    def test_bare_list(self):
        path = self._write([{"question_id": "q1"}])
        version, questions = er.load_dataset(path)
        self.assertEqual(version, er.DEFAULT_DATASET_VERSION)
        self.assertEqual(len(questions), 1)

    def test_bad_format(self):
        path = self._write({"foo": "bar"})
        # 没有 questions 也算合法但空列表；字符串顶层才算错误
        with open(path, "w", encoding="utf-8") as f:
            f.write('"not a list or dict"')
        with self.assertRaises(ValueError):
            er.load_dataset(path)


class TestEvaluateQuestion(unittest.TestCase):
    def test_pending_question_not_retrieved(self):
        calls = []

        def spy(*a, **kw):
            calls.append(True)
            return _fake_retrieve_ok(*a, **kw)

        item = {
            "question_id": "q1",
            "course_id": "c1",
            "question": "待标注问题",
            "relevant_chunk_ids": [],
            "label_status": "pending",
        }
        r = er.evaluate_question(item, top_k=5, retrieve_fn=spy)
        self.assertEqual(calls, [])
        self.assertIsNone(r["recall"])
        self.assertIsNone(r["elapsed_ms"])
        self.assertEqual(r["retrieved_chunk_ids"], [])
        self.assertEqual(r["label_status"], "pending")

    def test_confirmed_question_retrieved_and_metrics(self):
        item = {
            "question_id": "q2",
            "course_id": "c2",
            "question": "已标注问题",
            "relevant_chunk_ids": [100],  # 用整数模拟人工从 Milvus 抄的 ID
            "label_status": "confirmed",
        }
        r = er.evaluate_question(item, top_k=5, retrieve_fn=_fake_retrieve_ok)
        # 返回的 ID 统一为字符串
        self.assertEqual(r["retrieved_chunk_ids"], ["100", "200"])
        self.assertEqual(r["relevant_chunk_ids"], ["100"])
        self.assertEqual(r["recall"], 1.0)
        self.assertEqual(r["precision"], 0.2)  # 命中 1 / K 5
        self.assertEqual(r["reciprocal_rank"], 1.0)
        self.assertIsInstance(r["elapsed_ms"], (int, float))
        self.assertIsNone(r["error"])

    def test_confirmed_question_with_error(self):
        item = {
            "question_id": "q3",
            "course_id": "c3",
            "question": "会抛异常的问题",
            "relevant_chunk_ids": [1],
            "label_status": "confirmed",
        }
        r = er.evaluate_question(item, top_k=5, retrieve_fn=_fake_retrieve_raise)
        self.assertIsNotNone(r["error"])
        self.assertIn("RuntimeError", r["error"])
        self.assertIsNone(r["recall"])
        self.assertEqual(r["retrieved_chunk_ids"], [])


class TestEvaluateDataset(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dataset_path = os.path.join(self.tmp.name, "ds.json")
        self.report_path = os.path.join(self.tmp.name, "report.json")
        dataset = {
            "version": "1.0",
            "questions": [
                {
                    "question_id": "q1",
                    "course_id": "c1",
                    "question": "已标注-命中",
                    "relevant_chunk_ids": [100],
                    "label_status": "confirmed",
                },
                {
                    "question_id": "q2",
                    "course_id": "c1",
                    "question": "待标注",
                    "relevant_chunk_ids": [],
                    "label_status": "pending",
                },
                {
                    "question_id": "q3",
                    "course_id": "c1",
                    "question": "已标注-无相关",
                    "relevant_chunk_ids": [],
                    "label_status": "confirmed",
                },
                {
                    "question_id": "q4",
                    "course_id": "c1",
                    "question": "已标注-异常",
                    "relevant_chunk_ids": [1],
                    "label_status": "confirmed",
                },
            ],
        }
        with open(self.dataset_path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, ensure_ascii=False)

    def _dispatcher(self, question, course_id, top_k=5):
        # q4 触发异常，其余正常返回
        if question.startswith("已标注-异常"):
            raise RuntimeError("boom")
        return _fake_retrieve_ok(question, course_id, top_k)

    def test_dataset_writes_valid_report(self):
        report = er.evaluate_dataset(
            self.dataset_path, top_k=5,
            output_path=self.report_path, retrieve_fn=self._dispatcher,
        )
        # 报告文件可被解析
        self.assertTrue(os.path.exists(self.report_path))
        with open(self.report_path, encoding="utf-8") as f:
            on_disk = json.load(f)
        self.assertIn("summary", on_disk)
        self.assertIn("results", on_disk)

        s = report["summary"]
        self.assertEqual(s["total_questions"], 4)
        self.assertEqual(s["confirmed_questions"], 3)
        self.assertEqual(s["pending_questions"], 1)
        self.assertEqual(s["evaluated_count"], 3)
        self.assertEqual(s["error_count"], 1)

        # 指标分母包含全部 confirmed（含失败题，失败按 0 计入，不静默剔除）：
        # q1 成功命中 → recall 1.0 / precision 0.2 / rr 1.0
        # q3 成功但无相关 → recall None(N/A) / precision 0.0 / rr 0.0
        # q4 检索失败 → 按 0 计入三个指标
        self.assertEqual(s["recall_not_applicable_count"], 1)
        self.assertAlmostEqual(s["recall_avg"], (1.0 + 0.0) / 2)  # 忽略 N/A，失败的 0 计入
        self.assertAlmostEqual(s["precision_avg"], (0.2 + 0.0 + 0.0) / 3)
        self.assertAlmostEqual(s["mrr"], (1.0 + 0.0 + 0.0) / 3)

        # 元数据字段齐全
        self.assertEqual(s["retrieval_mode"], "dense")
        self.assertEqual(s["embedding_model"], "text-embedding-v4")
        self.assertEqual(s["dataset_version"], "1.0")
        self.assertIsInstance(s["evaluated_at"], str)

        # 异常题出现在结果中，不被静默吞掉
        by_id = {r["question_id"]: r for r in report["results"]}
        self.assertIsNotNone(by_id["q4"]["error"])
        self.assertEqual(by_id["q2"]["label_status"], "pending")

    def test_invalid_top_k_raises(self):
        with self.assertRaises(ValueError):
            er.evaluate_dataset(self.dataset_path, top_k=0,
                                output_path=self.report_path,
                                retrieve_fn=_fake_retrieve_ok)
        with self.assertRaises(ValueError):
            er.evaluate_dataset(self.dataset_path, top_k=-1,
                                output_path=self.report_path,
                                retrieve_fn=_fake_retrieve_ok)

    def test_no_relevant_question_failed_still_na_recall(self):
        """无相关资料的题即使检索失败，Recall 仍应是 N/A，而不是 0 分。"""
        path = os.path.join(self.tmp.name, "ds_no_relevant.json")
        dataset = {
            "version": "1.0",
            "questions": [
                {
                    "question_id": "q1",
                    "course_id": "c1",
                    "question": "无相关且失败",
                    "relevant_chunk_ids": [],
                    "label_status": "confirmed",
                },
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, ensure_ascii=False)

        report = er.evaluate_dataset(
            path, top_k=5,
            output_path=self.report_path, retrieve_fn=_fake_retrieve_raise,
        )
        s = report["summary"]
        # 失败仍要被单独统计
        self.assertEqual(s["error_count"], 1)
        # Recall 无定义 → 不适用，不计入平均
        self.assertIsNone(s["recall_avg"])
        self.assertEqual(s["recall_not_applicable_count"], 1)
        # 失败仍按 0 计入 Precision / MRR
        self.assertEqual(s["precision_avg"], 0.0)
        self.assertEqual(s["mrr"], 0.0)


class TestRetrievalModes(unittest.TestCase):
    """三种检索模式的接入方式"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dataset_path = os.path.join(self.tmp.name, "ds.json")
        self.report_path = os.path.join(self.tmp.name, "report.json")

        dataset = {
            "version": "1.0",
            "questions": [
                {
                    "question_id": "q1",
                    "course_id": "c1",
                    "question": "已标注",
                    "relevant_chunk_ids": [100],
                    "label_status": "confirmed",
                },
            ],
        }
        with open(self.dataset_path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, ensure_ascii=False)

    @patch("studylens.evaluation.evaluate_retrieval.retrieve")
    def test_hybrid_mode_passes_parameters(self, mock_retrieve):
        mock_retrieve.return_value = [{"id": 100}]

        report = er.evaluate_dataset(
            self.dataset_path, top_k=5,
            output_path=self.report_path, mode="hybrid",
            candidates=20, rrf_k=40,
        )

        kwargs = mock_retrieve.call_args.kwargs
        self.assertEqual(kwargs["mode"], "hybrid")
        self.assertEqual(kwargs["candidates"], 20)
        self.assertEqual(kwargs["rrf_k"], 40)

        summary = report["summary"]
        self.assertEqual(summary["retrieval_mode"], "hybrid")
        self.assertEqual(summary["retrieval_params"], {"candidates": 20, "rrf_k": 40})

    @patch("studylens.evaluation.evaluate_retrieval.retrieve")
    def test_bm25_mode_has_no_embedding_model(self, mock_retrieve):
        mock_retrieve.return_value = [{"id": 100}]

        report = er.evaluate_dataset(
            self.dataset_path, top_k=5,
            output_path=self.report_path, mode="bm25",
        )

        kwargs = mock_retrieve.call_args.kwargs
        self.assertEqual(kwargs["mode"], "bm25")
        self.assertIsNone(report["summary"]["embedding_model"])
        self.assertIsNone(report["summary"]["retrieval_params"])

    @patch("studylens.evaluation.evaluate_retrieval.retrieve")
    def test_dense_mode_does_not_pass_mode_kwarg(self, mock_retrieve):
        """dense 直接复用原有 retrieve，保持基线调用方式不变。"""
        mock_retrieve.return_value = [{"id": 100}]

        er.evaluate_dataset(
            self.dataset_path, top_k=5,
            output_path=self.report_path, mode="dense",
        )

        kwargs = mock_retrieve.call_args.kwargs
        self.assertNotIn("mode", kwargs)

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            er.evaluate_dataset(
                self.dataset_path, top_k=5,
                output_path=self.report_path, mode="unknown",
            )

    def test_default_output_path_never_overwrites_baseline(self):
        dense_path = er._default_output_path("dense", 5)

        self.assertEqual(
            dense_path,
            os.path.join("data", "evaluation", "results", "dense_top5.json"),
        )
        self.assertNotIn("baseline_dense_top5", dense_path)
        self.assertEqual(
            er._default_output_path("hybrid", 5),
            os.path.join("data", "evaluation", "results", "hybrid_top5.json"),
        )
        self.assertEqual(
            er._default_output_path("hybrid_rerank", 5),
            os.path.join("data", "evaluation", "results", "hybrid_rerank_top5.json"),
        )


class TestHybridRerankEvaluation(unittest.TestCase):
    """hybrid_rerank 的分阶段耗时与 API 调用统计"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dataset_path = os.path.join(self.tmp.name, "ds.json")
        self.report_path = os.path.join(self.tmp.name, "report.json")

        dataset = {
            "version": "1.0",
            "questions": [
                {
                    "question_id": "q1",
                    "course_id": "c1",
                    "question": "已标注",
                    "relevant_chunk_ids": [100],
                    "label_status": "confirmed",
                },
            ],
        }
        with open(self.dataset_path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, ensure_ascii=False)

    def test_timings_and_api_calls_recorded(self):
        def fake_retrieve(question, course_id, top_k=5, **kwargs):
            kwargs["stats"].update({
                "embedding_calls": 1,
                "rerank_calls": 1,
                "recall_ms": 12.5,
                "rerank_ms": 345.6,
            })
            return [{"id": 100}]

        report = er.evaluate_dataset(
            self.dataset_path, top_k=5,
            output_path=self.report_path,
            mode="hybrid_rerank", retrieve_fn=fake_retrieve,
        )

        result = report["results"][0]
        self.assertEqual(result["api_calls"], 2)
        self.assertEqual(result["recall_ms"], 12.5)
        self.assertEqual(result["rerank_ms"], 345.6)

        summary = report["summary"]
        self.assertEqual(summary["retrieval_mode"], "hybrid_rerank")
        self.assertEqual(summary["api_calls"], 2)
        self.assertEqual(summary["recall_avg_ms"], 12.5)
        self.assertEqual(summary["rerank_avg_ms"], 345.6)
        self.assertIsInstance(summary["total_avg_ms"], float)
        self.assertEqual(
            summary["retrieval_params"], {"candidates": 10, "rrf_k": 60},
        )

    def test_candidate_recall_recorded(self):
        """RRF 候选召回率用于区分“候选不足”与“排序不佳”"""

        def fake_retrieve(question, course_id, top_k=5, **kwargs):
            kwargs["stats"].update({
                "embedding_calls": 1,
                "rerank_calls": 1,
                "recall_ms": 10.0,
                "rerank_ms": 20.0,
                # 候选 10 条，命中 1 条（relevant 共 2 条）
                "candidate_ids": [100, 900, 901, 902, 903, 904, 905, 906, 907, 908],
            })
            return [{"id": 900}]

        report = er.evaluate_dataset(
            self.dataset_path, top_k=5,
            output_path=self.report_path,
            mode="hybrid_rerank", retrieve_fn=fake_retrieve,
        )

        result = report["results"][0]
        # 候选里有相关资料（100），但最终 top1 是 900 → 属于“排序不佳”
        self.assertEqual(result["candidate_recall"], 1.0)
        self.assertEqual(result["recall"], 0.0)
        self.assertEqual(len(result["candidate_chunk_ids"]), 10)
        self.assertEqual(report["summary"]["candidate_recall_avg"], 1.0)

    def test_candidate_recall_from_last_stats(self):
        """闭包式的默认检索函数通过 last_stats 暴露候选主键"""

        def fake_retrieve(question, course_id, top_k=5):
            return [{"id": 900}]

        fake_retrieve.last_stats = {
            "embedding_calls": 1,
            "rerank_calls": 1,
            "candidate_ids": [900, 100, 901],
        }

        report = er.evaluate_dataset(
            self.dataset_path, top_k=5,
            output_path=self.report_path,
            mode="hybrid_rerank", retrieve_fn=fake_retrieve,
        )

        result = report["results"][0]
        self.assertEqual(result["candidate_recall"], 1.0)
        self.assertEqual(result["candidate_chunk_ids"], ["900", "100", "901"])
        self.assertEqual(result["api_calls"], 2)

    @patch("studylens.evaluation.evaluate_retrieval.retrieve")
    def test_mode_parameter_passed_to_retriever(self, mock_retrieve):
        def side_effect(question, course_id, top_k=5, **kwargs):
            kwargs["stats"].update({
                "embedding_calls": 1,
                "rerank_calls": 1,
                "recall_ms": 1.0,
                "rerank_ms": 2.0,
            })
            return [{"id": 100}]

        mock_retrieve.side_effect = side_effect

        report = er.evaluate_dataset(
            self.dataset_path, top_k=5,
            output_path=self.report_path, mode="hybrid_rerank",
            candidates=20, rrf_k=40,
        )

        kwargs = mock_retrieve.call_args.kwargs
        self.assertEqual(kwargs["mode"], "hybrid_rerank")
        self.assertEqual(kwargs["candidates"], 20)
        self.assertEqual(kwargs["rrf_k"], 40)
        self.assertIn("stats", kwargs)
        self.assertEqual(report["results"][0]["api_calls"], 2)


if __name__ == "__main__":
    unittest.main()
