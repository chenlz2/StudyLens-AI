"""
RAG 检索批量评估（支持 dense / bm25 / hybrid 三种模式）

复用 studylens.rag.retriever.retrieve()，不修改现有 RAG 核心逻辑。

评估口径：
- 只评估 label_status == "confirmed" 的问题；pending 问题只统计、不检索。
- 每条结果记录实际返回的 Chunk ID、指标、耗时和异常信息，失败不静默忽略。
- 所有 Chunk ID 统一转成字符串，避免大整数精度问题，混合检索阶段复用同一批标注。
- 不同模式分别输出报告，默认写到 data/evaluation/results/{mode}_top{k}.json，
  不会覆盖已有的 baseline_dense_top5.json。

运行方式见本文件 main() 的 argparse 说明；真实评估会调用 Embedding API
并只读查询 Milvus，需先启动服务。
"""
import argparse
import inspect
import json
import os
import time
from datetime import datetime, timezone

from studylens.rag.embedding import MODEL_NAME as EMBEDDING_MODEL
from studylens.rag.hybrid_retriever import (
    DEFAULT_CANDIDATES,
    DEFAULT_RRF_K,
    VALID_MODES,
)
from studylens.rag.retriever import retrieve

from studylens.evaluation import metrics

# 默认检索模式：dense（保持与已有基线一致，混合检索暂不作为默认）
RETRIEVAL_MODE = "dense"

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


def _accepts_stats(func):
    """判断检索函数是否接受 stats 参数（默认闭包接受，测试注入的简单函数可能不接受）。"""
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False

    return "stats" in parameters or any(
        param.kind is param.VAR_KEYWORD for param in parameters.values()
    )


def _record_stats(result, retrieve_fn, stats=None):
    """
    回填耗时与 API 调用次数。

    优先使用本次调用传入的 stats；没有时退回 last_stats；
    测试注入的普通函数两者都没有，则保持 0 / None。
    """
    if not stats:
        stats = getattr(retrieve_fn, "last_stats", None) or {}

    result["recall_ms"] = stats.get("recall_ms")
    result["rerank_ms"] = stats.get("rerank_ms")
    result["api_calls"] = (
        int(stats.get("embedding_calls", 0))
        + int(stats.get("rerank_calls", 0))
    )

    # 返回实际使用的 stats，供调用方读取候选主键等信息
    return stats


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
        # 拆分耗时：召回（向量化 + 检索）与 Rerank 分开记录
        "recall_ms": None,
        "rerank_ms": None,
        # 本题的 Embedding + Rerank 调用次数（BM25 为 0）
        "api_calls": 0,
        # hybrid_rerank 的 RRF 候选（Top-N）及其召回率，用于区分“候选没召回”与“排序不佳”
        "candidate_chunk_ids": [],
        "candidate_recall": None,
        "error": None,
    }

    # 未确认标注的问题不检索，避免在未核实标签上产生误导性指标
    if question["label_status"] != LABEL_CONFIRMED:
        return result

    started = time.perf_counter()
    stats = {}
    try:
        if _accepts_stats(retrieve_fn):
            raw_results = retrieve_fn(
                question["question"],
                question["course_id"],
                top_k=top_k,
                stats=stats,
            )
        else:
            raw_results = retrieve_fn(
                question["question"],
                question["course_id"],
                top_k=top_k,
            )
    except Exception as exc:  # 单题失败不影响其余题目
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
        _record_stats(result, retrieve_fn, stats)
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
    stats = _record_stats(result, retrieve_fn, stats)

    # 如果检索函数回填了 RRF 候选，额外统计候选召回率
    candidate_ids = stats.get("candidate_ids") if stats else None
    if candidate_ids:
        result["candidate_chunk_ids"] = [str(cid) for cid in candidate_ids]
        result["candidate_recall"] = metrics.recall_at_k(
            result["candidate_chunk_ids"], relevant, len(candidate_ids),
        )

    return result


def _build_summary(
    dataset_path, version, questions, results, top_k,
    mode=RETRIEVAL_MODE, candidates=DEFAULT_CANDIDATES, rrf_k=DEFAULT_RRF_K,
):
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

    # API 调用与分阶段耗时汇总（仅统计有值的题目，失败题调用次数仍计入总数）
    api_calls = sum(int(r.get("api_calls") or 0) for r in evaluated)
    recall_times = [
        r["recall_ms"] for r in evaluated if r.get("recall_ms") is not None
    ]
    rerank_times = [
        r["rerank_ms"] for r in evaluated if r.get("rerank_ms") is not None
    ]
    total_times = [
        r["elapsed_ms"] for r in evaluated if r.get("elapsed_ms") is not None
    ]

    recall_avg_ms = (
        round(sum(recall_times) / len(recall_times), 2) if recall_times else None
    )
    rerank_avg_ms = (
        round(sum(rerank_times) / len(rerank_times), 2) if rerank_times else None
    )
    total_avg_ms = (
        round(sum(total_times) / len(total_times), 2) if total_times else None
    )

    candidate_recalls = [
        r["candidate_recall"] for r in evaluated
        if r.get("candidate_recall") is not None
    ]
    candidate_recall_avg = (
        round(sum(candidate_recalls) / len(candidate_recalls), 4)
        if candidate_recalls else None
    )

    return {
        "retrieval_mode": mode,
        # bm25 模式不调用 Embedding，这里显式置空，避免误读
        "embedding_model": EMBEDDING_MODEL if mode != "bm25" else None,
        # 仅 hybrid 模式记录融合参数，方便复现
        "retrieval_params": (
            {"candidates": candidates, "rrf_k": rrf_k}
            if mode in ("hybrid", "hybrid_rerank") else None
        ),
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
        # API 调用与分阶段耗时：失败题的 0 调用也如实计入
        "api_calls": api_calls,
        "recall_avg_ms": recall_avg_ms,
        "rerank_avg_ms": rerank_avg_ms,
        "total_avg_ms": total_avg_ms,
        # 仅 hybrid_rerank 有意义：RRF 候选集的召回率
        "candidate_recall_avg": candidate_recall_avg,
    }


def _default_output_path(mode, top_k):
    """
    默认报告路径：按模式区分文件名，避免不同实验互相覆盖。

    dense 模式输出 dense_top5.json，不会覆盖已有的 baseline_dense_top5.json。
    """
    return os.path.join("data", "evaluation", "results", f"{mode}_top{top_k}.json")


def _default_retrieve(mode, candidates, rrf_k):
    """
    按模式构造默认检索函数。

    - dense / bm25 / hybrid / hybrid_rerank：把模式参数绑定进闭包，
      保持 evaluate_question 的调用签名不变；
    - 每次调用后把耗时与 API 次数挂到 _retrieve.last_stats，
      供 evaluate_question 记录到逐题结果里。
    """
    def _retrieve(question, course_id, top_k=5):
        stats = {}
        try:
            if mode == "dense":
                return retrieve(question, course_id, top_k=top_k, stats=stats)

            return retrieve(
                question,
                course_id,
                top_k=top_k,
                mode=mode,
                candidates=candidates,
                rrf_k=rrf_k,
                stats=stats,
            )
        finally:
            _retrieve.last_stats = stats

    _retrieve.last_stats = {}
    return _retrieve


def evaluate_dataset(
    dataset_path,
    top_k=5,
    output_path=None,
    retrieve_fn=None,
    mode=RETRIEVAL_MODE,
    candidates=DEFAULT_CANDIDATES,
    rrf_k=DEFAULT_RRF_K,
):
    """
    批量评估数据集并保存 JSON 报告。

    Args:
        dataset_path: 数据集 JSON 路径
        top_k: 检索 Top-K，默认 5
        output_path: 报告输出路径，默认 data/evaluation/results/{mode}_top{k}.json
        retrieve_fn: 检索函数，默认按模式复用真实 retrieve()；测试时可注入 Mock
        mode: 检索模式，dense / bm25 / hybrid
        candidates: hybrid 模式每一路的候选数量
        rrf_k: hybrid 模式 RRF 的平滑参数

    Returns:
        dict: 完整评估报告
    """
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k 必须是大于 0 的整数")

    if mode not in VALID_MODES:
        raise ValueError(f"不支持的检索模式：{mode!r}，可选 {VALID_MODES}")

    version, questions = load_dataset(dataset_path)

    if retrieve_fn is None:
        retrieve_fn = _default_retrieve(mode, candidates, rrf_k)

    results = [evaluate_question(item, top_k, retrieve_fn=retrieve_fn) for item in questions]
    summary = _build_summary(
        dataset_path, version, questions, results, top_k,
        mode=mode, candidates=candidates, rrf_k=rrf_k,
    )

    report = {"summary": summary, "results": results}

    if output_path is None:
        output_path = _default_output_path(mode, top_k)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report


def main():
    parser = argparse.ArgumentParser(
        description="StudyLens-AI RAG 检索评估（dense / bm25 / hybrid / hybrid_rerank）"
    )
    parser.add_argument(
        "--dataset",
        default=os.path.join("data", "evaluation", "dataset.json"),
        help="评估数据集路径，默认 data/evaluation/dataset.json",
    )
    parser.add_argument("--top-k", type=int, default=5, help="检索 Top-K，默认 5")
    parser.add_argument(
        "--mode",
        choices=list(VALID_MODES),
        default=RETRIEVAL_MODE,
        help="检索模式，默认 dense",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=DEFAULT_CANDIDATES,
        help=f"hybrid 每一路候选数量，默认 {DEFAULT_CANDIDATES}",
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=DEFAULT_RRF_K,
        help=f"hybrid RRF 平滑参数，默认 {DEFAULT_RRF_K}",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="评估报告输出路径，默认 data/evaluation/results/{mode}_top{k}.json",
    )
    args = parser.parse_args()

    report = evaluate_dataset(
        args.dataset,
        top_k=args.top_k,
        output_path=args.output,
        mode=args.mode,
        candidates=args.candidates,
        rrf_k=args.rrf_k,
    )

    summary = report["summary"]
    output_path = args.output or _default_output_path(args.mode, args.top_k)

    print("=== RAG 检索评估完成 ===")
    print(f"检索模式     : {summary['retrieval_mode']}")
    print(f"Embedding 模型: {summary['embedding_model']}")
    if summary["retrieval_params"]:
        print(f"融合参数     : {summary['retrieval_params']}")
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
    print(f"API 调用     : {summary['api_calls']} 次（失败 {summary['error_count']} 题）")
    print(f"召回耗时均值 : {summary['recall_avg_ms']} ms")
    print(f"Rerank 耗时  : {summary['rerank_avg_ms']} ms")
    print(f"总耗时均值   : {summary['total_avg_ms']} ms")
    print(f"报告已保存   : {os.path.abspath(output_path)}")


if __name__ == "__main__":
    main()
