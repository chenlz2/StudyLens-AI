"""
多模态检索评估（P4.1）

只做检索层指标，不涉及 LLM 生成，因此不输出答案准确率或幻觉率。
复用 evaluation.metrics 的 Chunk 级指标，额外按题目类别拆分：

- screen_dependent：画面依赖或画面增强问题；
- course_knowledge：普通课程知识问题；
- unanswerable：资料中不存在答案的问题，单独统计，不混入普通 Recall 平均。

两套集合（asr / multimodal）各有一套相关 Chunk 标注，绝不共用主键。
"""
CATEGORY_SCREEN_DEPENDENT = "screen_dependent"
CATEGORY_COURSE_KNOWLEDGE = "course_knowledge"
CATEGORY_UNANSWERABLE = "unanswerable"

CATEGORIES = (
    CATEGORY_SCREEN_DEPENDENT,
    CATEGORY_COURSE_KNOWLEDGE,
    CATEGORY_UNANSWERABLE,
)

DATA_SOURCE_KEYS = ("asr", "multimodal")


def load_multimodal_dataset(dataset_path):
    """读取多模态评估数据集，返回 (version, questions)"""
    import json

    with open(dataset_path, encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        raise ValueError("数据集格式错误：应为包含 questions 列表的对象")

    return data.get("version", "1.0"), data["questions"]


def relevant_ids_for(question, data_source):
    """
    读取指定数据来源的相关 Chunk 标注。

    标注结构：question["relevant_chunk_ids"] = {"asr": [...], "multimodal": [...]}
    - 某个来源下没有相关证据时返回空列表，对应 Recall 记为 N/A；
    - 不同集合的主键不同，禁止互相复用。
    """
    mapping = question.get("relevant_chunk_ids") or {}
    if not isinstance(mapping, dict):
        raise ValueError("relevant_chunk_ids 必须是按数据来源分组的字典")

    unknown = set(mapping) - set(DATA_SOURCE_KEYS)
    if unknown:
        raise ValueError(f"未知的数据来源标注：{sorted(unknown)}")

    return [str(value) for value in (mapping.get(data_source) or [])]


def build_dataset_view(questions, data_source):
    """
    生成单套集合的评估视图（兼容 evaluate_retrieval 的扁平相关 Chunk 字段）。

    answerable 由该来源下是否存在相关证据决定：
    画面依赖问题在 ASR 集合中通常为空，此时 Recall 记为 N/A，不伪造相关 Chunk。
    """
    view = []
    for question in questions:
        relevant = relevant_ids_for(question, data_source)
        view.append({
            "question_id": question.get("question_id"),
            "course_id": question.get("course_id"),
            "question": question.get("question"),
            "category": question.get("category"),
            "data_source": data_source,
            "relevant_chunk_ids": relevant,
            "answerable": bool(relevant),
            "label_status": question.get("label_status", "confirmed"),
        })
    return view


def _average(values):
    valid = [value for value in values if value is not None]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 4)


def _summarize_entries(entries):
    """
    对一组题目计算检索指标。

    无相关证据的题目（含无答案题）Recall 记为 N/A；
    Precision / MRR 也只统计有相关证据的题目，
    避免把「本来就无处可召回」的题目当成 0 分拉低整体指标。
    """
    if not entries:
        return {
            "question_count": 0,
            "recall_avg": None,
            "precision_avg": None,
            "mrr": None,
            "evidence_hit_rate": None,
            "retrieval_nonempty_count": 0,
            "error_count": 0,
        }

    answerable = [entry for entry in entries if entry["answerable"]]
    recalls = [entry["recall"] for entry in answerable]
    precisions = [
        entry["precision"] for entry in answerable if entry["precision"] is not None
    ]
    rrs = [
        entry["reciprocal_rank"] for entry in answerable
        if entry["reciprocal_rank"] is not None
    ]
    hits = [entry["evidence_hit"] for entry in answerable]

    return {
        "question_count": len(entries),
        "answerable_count": len(answerable),
        "not_applicable_count": sum(1 for value in recalls if value is None),
        "recall_avg": _average(recalls),
        "precision_avg": (
            round(sum(precisions) / len(precisions), 4) if precisions else None
        ),
        "mrr": round(sum(rrs) / len(rrs), 4) if rrs else None,
        "evidence_hit_rate": _average(hits),
        "retrieval_nonempty_count": sum(
            1 for entry in entries if entry["retrieved_ids"]
        ),
        "error_count": sum(1 for entry in entries if entry["error"]),
    }


def summarize_results(results, questions, data_source, k):
    """
    汇总一次评估的检索指标。

    Args:
        results: evaluate_retrieval 输出的逐题结果（按 question_id 关联）
        questions: 原始数据集问题（含按来源分组的相关标注）
        data_source: asr / multimodal
        k: Top-K

    Returns:
        dict：整体与分类别的指标，另含画面依赖问题可回答性
    """
    if data_source not in DATA_SOURCE_KEYS:
        raise ValueError(f"不支持的数据来源：{data_source!r}")

    by_id = {result.get("question_id"): result for result in results or []}
    entries = []

    for question in questions:
        question_id = question.get("question_id")
        result = by_id.get(question_id) or {}
        relevant = relevant_ids_for(question, data_source)
        retrieved = [str(value) for value in (result.get("retrieved_chunk_ids") or [])]
        hit = bool(set(retrieved[:k]) & set(relevant)) if relevant else None

        entries.append({
            "question_id": question_id,
            "category": question.get("category"),
            "answerable": bool(relevant),
            "relevant_ids": relevant,
            "retrieved_ids": retrieved,
            "recall": result.get("recall") if relevant else None,
            "precision": result.get("precision"),
            "reciprocal_rank": result.get("reciprocal_rank"),
            "evidence_hit": hit,
            "error": result.get("error"),
        })

    categories = {}
    for category in CATEGORIES:
        categories[category] = _summarize_entries(
            [entry for entry in entries if entry["category"] == category]
        )

    screen_dependent = [
        entry for entry in entries if entry["category"] == CATEGORY_SCREEN_DEPENDENT
    ]
    answerable_screen = [entry for entry in screen_dependent if entry["answerable"]]

    return {
        "data_source": data_source,
        "top_k": k,
        "total_questions": len(entries),
        "answerable_questions": sum(1 for entry in entries if entry["answerable"]),
        # 无答案问题单独统计，不参与 Recall 平均
        "unanswerable_questions": sum(
            1 for entry in entries if entry["category"] == CATEGORY_UNANSWERABLE
        ),
        "overall": _summarize_entries(entries),
        "categories": categories,
        # 画面依赖问题的可回答性：该来源下是否存在标准答案所需证据
        "screen_dependent_count": len(screen_dependent),
        "screen_dependent_answerable_count": len(answerable_screen),
        "screen_dependent_answerable_rate": (
            round(len(answerable_screen) / len(screen_dependent), 4)
            if screen_dependent else None
        ),
        "screen_dependent_hit_rate": _average(
            [entry["evidence_hit"] for entry in answerable_screen]
        ),
        "entries": entries,
    }
