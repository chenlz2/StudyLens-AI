"""
多模态对照评估（P4.1）

四组实验，只改变「数据来源 × 检索模式」，其余参数完全一致：
    A: ASR-only     + Dense
    B: ASR+OCR      + Dense
    C: ASR-only     + Hybrid Rerank
    D: ASR+OCR      + Hybrid Rerank

公平性说明：
- Embedding 模型、Top-K、候选数量、RRF 参数、评估问题全部相同；
- 同一问题的向量只计算一次，四组实验复用（--plan 可先核对请求次数）；
- ASR-only 为 24 个切片、ASR+OCR 融合后为 41 个切片，切片粒度同时发生变化，
  因此 A/B（或 C/D）的差异是「整套融合方案」的差异，不能全部归因于 OCR。

用法：
    # 只打印实验矩阵与预算，不调用任何外部服务
    python scripts/evaluate_multimodal.py --plan

    # 真实执行四组实验（需要 Embedding / Reranker 与 Milvus）
    python scripts/evaluate_multimodal.py --experiments all
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from studylens.evaluation.evaluate_retrieval import evaluate_dataset  # noqa: E402
from studylens.evaluation.multimodal import (  # noqa: E402
    build_dataset_view,
    load_multimodal_dataset,
    summarize_results,
)
from studylens.rag.embedding import embed_query  # noqa: E402
from studylens.rag.hybrid_retriever import (  # noqa: E402
    DEFAULT_CANDIDATES,
    DEFAULT_RRF_K,
)
from studylens.rag.retriever import retrieve  # noqa: E402

DEFAULT_DATASET = ROOT / "data" / "evaluation" / "multimodal_dataset.json"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "evaluation" / "results" / "multimodal"

# 实验矩阵：只允许改动数据来源与检索模式
EXPERIMENTS = {
    "A": {"data_source": "asr", "mode": "dense", "label": "ASR-only + Dense"},
    "B": {"data_source": "multimodal", "mode": "dense", "label": "ASR+OCR + Dense"},
    "C": {"data_source": "asr", "mode": "hybrid_rerank", "label": "ASR-only + Hybrid Rerank"},
    "D": {"data_source": "multimodal", "mode": "hybrid_rerank", "label": "ASR+OCR + Hybrid Rerank"},
}


class QueryEmbeddingBudget:
    """查询向量预算：发送前拦截超额请求，失败也计入"""

    def __init__(self, limit):
        if limit <= 0:
            raise ValueError("查询 Embedding 上限必须大于 0")
        self.limit = limit
        self.used = 0

    def embed(self, text):
        if self.used >= self.limit:
            raise RuntimeError(
                f"查询 Embedding 已达授权上限 {self.limit} 次，已拦截本次请求"
            )
        self.used += 1
        return embed_query(text, max_retries=0)


def embed_questions(questions, budget, retry_per_question=1):
    """每题最多重试一次；失败仍计入预算，超限在发送前被拦截"""
    vectors = {}
    for item in questions:
        attempts = 0
        while True:
            try:
                vectors[item["question"]] = budget.embed(item["question"])
                break
            except Exception:
                attempts += 1
                if attempts > retry_per_question:
                    raise
    return vectors


def make_retrieve_fn(data_source, mode, vectors):
    """构造带数据来源与向量缓存的检索函数（签名与 evaluate_question 兼容）"""

    def _retrieve(question, course_id, top_k=5):
        stats = {}
        try:
            return retrieve(
                question,
                course_id,
                top_k=top_k,
                mode=mode,
                stats=stats,
                data_source=data_source,
                query_vector=vectors.get(question),
            )
        finally:
            _retrieve.last_stats = stats

    _retrieve.last_stats = {}
    return _retrieve


def estimate_budget(experiments, question_count):
    """按实验矩阵估算请求次数（不调用任何服务）"""
    dense_runs = 0
    rerank_runs = 0
    for name in experiments:
        if EXPERIMENTS[name]["mode"] == "hybrid_rerank":
            rerank_runs += 1
        else:
            dense_runs += 1

    return {
        "questions": question_count,
        # 问题向量只算一次，四组实验复用
        "query_embedding_requests": question_count,
        "rerank_requests": rerank_runs * question_count,
        "llm_requests": 0,
        "experiments": list(experiments),
        "dense_experiments": dense_runs,
    }


def run_experiment(name, questions, dataset_path, top_k, candidates, rrf_k, vectors, output_dir):
    """执行单组实验，并把分类别指标合并进报告"""
    config = EXPERIMENTS[name]
    data_source = config["data_source"]

    view = build_dataset_view(questions, data_source)
    view_path = output_dir / f"{data_source}_dataset_view.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(view_path, "w", encoding="utf-8") as handle:
        json.dump({"version": "multimodal-1.0", "questions": view}, handle, ensure_ascii=False, indent=2)

    output_path = output_dir / f"{name.lower()}_top{top_k}.json"
    retrieve_fn = make_retrieve_fn(data_source, config["mode"], vectors)

    report = evaluate_dataset(
        str(view_path),
        top_k=top_k,
        output_path=str(output_path),
        retrieve_fn=retrieve_fn,
        mode=config["mode"],
        candidates=candidates,
        rrf_k=rrf_k,
    )

    report["experiment"] = {
        "name": name,
        "label": config["label"],
        "data_source": data_source,
        "retrieval_mode": config["mode"],
        "top_k": top_k,
        "candidates": candidates,
        "rrf_k": rrf_k,
        "dataset": str(dataset_path),
        "fairness_note": (
            "ASR-only 为 24 个切片，融合后为 41 个切片；"
            "切片粒度同时变化，差异属于整体融合方案差异，不能全部归因于 OCR"
        ),
        "llm_used": False,
    }
    report["modality_summary"] = summarize_results(
        report["results"], questions, data_source, top_k
    )

    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    return report


def main():
    parser = argparse.ArgumentParser(description="多模态检索对照评估（A/B/C/D）")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="多模态评估数据集路径")
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=list(EXPERIMENTS) + ["all"],
        default=["all"],
        help="要执行的实验，默认全部",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidates", type=int, default=DEFAULT_CANDIDATES)
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--max-query-embeddings",
        type=int,
        default=13,
        help="查询 Embedding 请求上限（含失败），默认 13（12 题 + 1 次重试）",
    )
    parser.add_argument("--plan", action="store_true", help="只打印实验矩阵与预算，不调用外部服务")
    args = parser.parse_args()

    experiments = list(EXPERIMENTS) if "all" in args.experiments else args.experiments
    _, questions = load_multimodal_dataset(args.dataset)
    budget = estimate_budget(experiments, len(questions))

    if args.plan:
        print(json.dumps({
            "experiments": {name: EXPERIMENTS[name] for name in experiments},
            "budget": budget,
            "fairness": [
                "Embedding 模型 / Top-K / 候选数 / RRF 参数 / 评估问题完全一致",
                "同一问题向量只计算一次，四组实验复用",
                "ASR-only 24 切片 vs 融合 41 切片，粒度变化与 OCR 文本同时存在",
                "未调用 LLM，本轮不输出答案准确率或幻觉率",
            ],
        }, ensure_ascii=False, indent=2))
        return

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 问题向量只算一次，四组实验复用；关闭 SDK 重试，预算在发送前拦截
    query_budget = QueryEmbeddingBudget(args.max_query_embeddings)
    vectors = embed_questions(questions, query_budget)
    print(f"查询向量完成：{len(vectors)} 条，请求 {query_budget.used}/{query_budget.limit} 次")
    budget["query_embedding_requests_used"] = query_budget.used

    reports = {}
    for name in experiments:
        reports[name] = run_experiment(
            name, questions, args.dataset, args.top_k,
            args.candidates, args.rrf_k, vectors, output_dir,
        )
        summary = reports[name]["modality_summary"]["overall"]
        print(f"[{name}] recall_avg={summary['recall_avg']} mrr={summary['mrr']}")

    with open(output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump({
            "budget": budget,
            "experiments": {
                name: {
                    "label": EXPERIMENTS[name]["label"],
                    "overall": reports[name]["modality_summary"]["overall"],
                    "categories": reports[name]["modality_summary"]["categories"],
                    "screen_dependent_hit_rate": reports[name]["modality_summary"]["screen_dependent_hit_rate"],
                }
                for name in reports
            },
        }, handle, ensure_ascii=False, indent=2)

    print(f"评估结果已保存：{output_dir}")


if __name__ == "__main__":
    main()
