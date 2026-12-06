"""
RAG 检索批量评估（基线，仅向量检索）

复用 studylens.rag.retriever.retrieve()，不修改现有 RAG 核心逻辑。

评估口径：
- 只评估 label_status == "confirmed" 的问题；pending 问题只统计、不检索。
- 每条结果记录实际返回的 Chunk ID、指标、耗时和异常信息，失败不静默忽略。
- 所有 Chunk ID 统一转成字符串，避免大整数精度问题，也方便后续混合检索
  阶段复用同一批标注。

运行方式见本文件 main() 的 argparse 说明；真实评估会调用 Embedding API
并只读查询 Milvus，需先启动服务。
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone

from studylens.rag.embedding import MODEL_NAME as EMBEDDING_MODEL
from studylens.rag.retriever import retrieve

from studylens.evaluation import metrics

# 本阶段检索模式：纯向量检索。后续混合检索阶段会改为 "hybrid" 等。
RETRIEVAL_MODE = "vector"

# 数据集版本：用于区分不同批次的人工标注。
DEFAULT_DATASET_VERSION = "1.0"

# 标注状态常量
LABEL_CONFIRMED = "confirmed"
LABEL_PENDING = "pending"


def load_dataset(dataset_path):
    """
    读取评估数据集。

    支持两种结构：
    1. {"version": "1.0", "questions": [...]}
    2. 直接是问题列表 [...]
    """
    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        questions = data.get("questions", [])
        version = data.get("version", DEFAULT_DATASET_VERSION)
    elif isinstance(data, list):
        questions = data
        version = DEFAULT_DATASET_VERSION
    else:
        raise ValueError("数据集格式错误：应为列表或包含 questions 的对象")

    return version, questions


def _normalize_item(item):
    """把单条问题规范成统一结构，缺失字段给默认值。"""
    return {
        "question_id": item.get("question_id"),
        "course_id": item.get("course_id"),
        "question": item.get("question"),
        "relevant_chunk_ids": list(item.get("relevant_chunk_ids") or []),
        "label_status": item.get("label_status", LABEL_PENDING),
    }


def evaluate_question(item, top_k, retrieve_fn=retrieve):
    """
    评估单个问题，返回逐题结果字典。

    检索异常会被记录到 error 字段，不会静默吞掉，也不会中断整批评估。
    """
    question = _normalize_item(item)
    result = {
        "question_id": question["question_id"],
        "course_id": question["course_id"],
        "question": question["question"],
        "label_status": question["label_status"],
        "top_k": top_k,
        "retrieved_chunk_ids": [],
        "relevant_chunk_ids": [str(cid) for cid in question["relevant_chunk_ids"]],
        "recall": None,
        "precision": None,
        "reciprocal_rank": None,
        "elapsed_ms": None,
        "error": None,
    }

    # 未确认标注的问题不检索，避免在未核实标签上产生误导性指标
    if question["label_status"] != LABEL_CONFIRMED:
        return result

    started = time.perf_counter()
    try:
        raw_results = retrieve_fn(
            question["question"],
            question["course_id"],
            top_k=top_k,
        )
    except Exception as exc:  # 单题失败不影响其余题目
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return result

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

    # 统一转成字符串 Chunk ID，避免大整数精度问题
    retrieved_ids = []
    for record in raw_results or []:
        cid = record.get("id") if isinstance(record, dict) else record
        if cid is None:
            continue
        retrieved_ids.append(str(cid))

    relevant = question["relevant_chunk_ids"]

    result["retrieved_chunk_ids"] = retrieved_ids
    result["recall"] = metrics.recall_at_k(retrieved_ids, relevant, top_k)
    result["precision"] = metrics.precision_at_k(retrieved_ids, relevant, top_k)
    result["reciprocal_rank"] = metrics.reciprocal_rank(retrieved_ids, relevant)
    result["elapsed_ms"] = elapsed_ms
    return result


def _build_summary(dataset_path, version, questions, results, top_k):
    confirmed = [q for q in questions if q.get("label_status") == LABEL_CONFIRMED]
    pending = [q for q in questions if q.get("label_status") != LABEL_CONFIRMED]

    evaluated = [r for r in results if r["label_status"] == LABEL_CONFIRMED]
    errors = [r for r in evaluated if r["error"] is not None]

    # 检索失败的题目按 0 分计入指标分母，避免只汇总成功题目导致指标虚高、产生误导。
    # 失败同时被单独统计（error_count / 逐题 error 字段），不会被静默忽略。
    # 例外：若该题本身没有相关资料（relevant_chunk_ids 为空），Recall 无论成败都为
    # 不适用（None），因为“召回率”在无相关资料时无定义，失败也不应被当成 0 分。
    recalls, precisions, rrs = [], [], []
    for r in evaluated:
        has_relevant = bool(r["relevant_chunk_ids"])
        if r["error"] is not None:
            recalls.append(0.0 if has_relevant else None)
            precisions.append(0.0)
            rrs.append(0.0)
        else:
            recalls.append(r["recall"])          # 成功但无相关 → None（不适用）
            precisions.append(r["precision"])    # 成功时始终是 float
            rrs.append(r["reciprocal_rank"])     # 成功时始终是 float

    not_applicable = sum(1 for v in recalls if v is None)
    recall_avg = metrics.average_recall(recalls)  # 忽略 None，失败的 0 正常计入平均
    precision_avg = (sum(precisions) / len(precisions)) if precisions else None
    mrr = (sum(rrs) / len(rrs)) if rrs else 0.0

    return {
        "retrieval_mode": RETRIEVAL_MODE,
        "embedding_model": EMBEDDING_MODEL,
        "dataset_version": version,
        "dataset_path": os.path.abspath(dataset_path),
        "top_k": top_k,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "total_questions": len(questions),
        "confirmed_questions": len(confirmed),
        "pending_questions": len(pending),
        "evaluated_count": len(evaluated),
        "error_count": len(errors),
        "recall_avg": recall_avg,
        "recall_not_applicable_count": not_applicable,
        "precision_avg": precision_avg,
        "mrr": mrr,
    }


def evaluate_dataset(dataset_path, top_k=5, output_path=None, retrieve_fn=retrieve):
    """
    批量评估数据集并保存 JSON 报告。

    Args:
        dataset_path: 数据集 JSON 路径
        top_k: 检索 Top-K，默认 5
        output_path: 报告输出路径，默认 data/evaluation/report.json
        retrieve_fn: 检索函数，默认复用真实 retrieve()；测试时可注入 Mock

    Returns:
        dict: 完整评估报告
    """
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k 必须是大于 0 的整数")

    version, questions = load_dataset(dataset_path)

    results = [evaluate_question(item, top_k, retrieve_fn=retrieve_fn) for item in questions]
    summary = _build_summary(dataset_path, version, questions, results, top_k)

    report = {"summary": summary, "results": results}

    if output_path is None:
        output_path = os.path.join("data", "evaluation", "report.json")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report


def main():
    parser = argparse.ArgumentParser(description="StudyLens-AI RAG 检索基线评估")
    parser.add_argument(
        "--dataset",
        default=os.path.join("data", "evaluation", "dataset.json"),
        help="评估数据集路径，默认 data/evaluation/dataset.json",
    )
    parser.add_argument("--top-k", type=int, default=5, help="检索 Top-K，默认 5")
    parser.add_argument(
        "--output",
        default=None,
        help="评估报告输出路径，默认 data/evaluation/report.json",
    )
    args = parser.parse_args()

    report = evaluate_dataset(args.dataset, top_k=args.top_k, output_path=args.output)

    summary = report["summary"]
    print("=== RAG 检索评估完成 ===")
    print(f"检索模式     : {summary['retrieval_mode']}")
    print(f"Embedding 模型: {summary['embedding_model']}")
    print(f"数据集版本   : {summary['dataset_version']}")
    print(f"Top-K        : {summary['top_k']}")
    print(f"题目总数     : {summary['total_questions']} "
          f"(已确认 {summary['confirmed_questions']} / "
          f"待标注 {summary['pending_questions']})")
    print(f"实际评估     : {summary['evaluated_count']} (异常 {summary['error_count']})")
    print(f"Recall@{summary['top_k']} 平均  : {summary['recall_avg']} "
          f"(不适用 {summary['recall_not_applicable_count']} 题)")
    print(f"Precision@{summary['top_k']} 平均: {summary['precision_avg']}")
    print(f"MRR          : {summary['mrr']}")
    print(f"报告已保存   : {os.path.abspath(args.output or os.path.join('data', 'evaluation', 'report.json'))}")


if __name__ == "__main__":
    main()
