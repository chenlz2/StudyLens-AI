"""
DashScope 文本重排序（Rerank）

模型选型：qwen3-rerank（百炼官方推荐，替代即将下线的 gte-rerank 系列）
- 单次最多 500 个文档，单条文档最长 4000 tokens，请求最大约 30000 tokens；
- 支持中英等 100+ 语种，适合中文课程文本 + 英文专业术语；
- 价格 0.5 元/百万 tokens（华北2·北京，官方原价）。

接口：DashScope 原生 HTTP
    POST https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank
    {"model": "qwen3-rerank",
     "input": {"query": "...", "documents": ["...", "..."]},
     "parameters": {"top_n": 5, "return_documents": false}}

返回：
    {"output": {"results": [{"index": 0, "relevance_score": 0.93}, ...]},
     "usage": {"total_tokens": 123}}

注意：relevance_score 只在本次请求内可比，不能跨请求当绝对分数用。
本模块不记录、不打印 API Key，也不新增任何依赖（复用已有 requests）。
"""
import os

import requests

# 默认模型与接口地址，可通过环境变量覆盖
MODEL_NAME = os.getenv("DASHSCOPE_RERANK_MODEL", "qwen3-rerank")
DEFAULT_ENDPOINT = os.getenv(
    "DASHSCOPE_RERANK_URL",
    "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
)

# 默认返回条数与超时（秒）
DEFAULT_TOP_N = 5
DEFAULT_TIMEOUT = 20

# 问答检索场景的排序指令（qwen3-rerank 支持 instruct）
QA_INSTRUCT = (
    "Given a web search query, retrieve relevant passages that answer the query."
)


class RerankError(RuntimeError):
    """Rerank 调用或结果解析失败。异常信息中不包含 API Key。"""


def _get_api_key():
    """读取百炼 API Key；缺失时给出明确错误，不打印任何密钥内容。"""
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RerankError("没有找到 DASHSCOPE_API_KEY，无法调用 Rerank API")
    return api_key


def _validate_inputs(question, documents, top_n):
    """入参校验，全部在发请求之前完成。"""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Rerank 的查询问题不能为空")

    if not isinstance(documents, list):
        raise ValueError("documents 必须是列表")

    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n <= 0:
        raise ValueError("top_n 必须是大于 0 的整数")


def _filter_by_course(documents, course_id):
    """
    只保留同一课程的候选，避免跨课程知识片段混入。

    course_id 为 None 时不额外过滤（检索层已按课程过滤）。
    """
    if course_id is None:
        return list(documents)

    return [
        doc for doc in documents
        if isinstance(doc, dict) and doc.get("course_id") == course_id
    ]


def _build_payload(question, texts, top_n, model):
    """构造 DashScope 原生格式请求体。"""
    return {
        "model": model,
        "input": {
            "query": question,
            "documents": texts,
        },
        "parameters": {
            # 不需要返回原文，减少网络传输，原文我们本地已有
            "return_documents": False,
            "top_n": top_n,
            "instruct": QA_INSTRUCT,
        },
    }


def _post(endpoint, payload, api_key, timeout):
    """发送请求并把常见异常统一转换为 RerankError。"""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(
            endpoint,
            json=payload,
            headers=headers,
            timeout=timeout,
        )
    except requests.Timeout as exc:
        raise RerankError(f"Rerank 请求超时（{timeout}s）") from exc
    except requests.RequestException as exc:
        # 只暴露异常类型，不输出请求头
        raise RerankError(f"Rerank 请求失败：{type(exc).__name__}") from exc

    if response.status_code != 200:
        message = ""
        try:
            body = response.json()
            message = body.get("message") or body.get("code") or ""
        except ValueError:
            message = response.text[:200]

        raise RerankError(f"Rerank 接口返回 HTTP {response.status_code}：{message}")

    try:
        return response.json()
    except ValueError as exc:
        raise RerankError("Rerank 返回内容不是合法 JSON") from exc


def _merge_results(documents, results):
    """
    把 API 返回的 index/relevance_score 合并回原始文档。

    处理无效索引、越界索引与重复索引；保留原始召回分数，只新增 rerank_score。
    """
    merged = []
    seen = set()

    for item in results:
        index = item.get("index")

        # 无效/越界索引直接跳过，不让脏数据进入结果
        if not isinstance(index, int) or isinstance(index, bool):
            continue
        if index < 0 or index >= len(documents):
            continue

        # 重复索引只取第一次出现
        if index in seen:
            continue

        score = item.get("relevance_score")
        if not isinstance(score, (int, float)):
            continue

        seen.add(index)

        document = dict(documents[index])
        # 原始召回分数保留在 score；另存一份 recall_score 语义更明确
        document["recall_score"] = document.get("score")
        document["rerank_score"] = float(score)
        merged.append(document)

    # 按 rerank 分数降序，保证返回顺序稳定
    merged.sort(key=lambda doc: doc["rerank_score"], reverse=True)
    return merged


def rerank_documents(
    question,
    documents,
    top_n=DEFAULT_TOP_N,
    course_id=None,
    model=None,
    endpoint=None,
    timeout=DEFAULT_TIMEOUT,
):
    """
    对候选文档做二次排序。

    Args:
        question: 用户问题
        documents: 检索结果列表，每条是 dict，至少包含 text
        top_n: 返回条数（大于候选数时返回全部）
        course_id: 只允许该课程的候选参与排序，防止跨课程混入
        model / endpoint / timeout: 便于测试与配置覆盖

    Returns:
        list[dict]：按 rerank_score 降序；保留原字段与 score，
        新增 recall_score（原始召回分）和 rerank_score（重排分）

    Raises:
        ValueError: 入参非法
        RerankError: 网络、超时、接口报错或结果全部无效
    """
    _validate_inputs(question, documents, top_n)

    # 空候选直接返回，不发起网络请求
    candidates = _filter_by_course(documents, course_id)
    if not candidates:
        return []

    texts = []
    for position, document in enumerate(candidates):
        text = document.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"第 {position} 条候选文档缺少有效文本")
        texts.append(text)

    # 文档数超过接口上限时截断，避免整体请求失败
    max_documents = 500
    if len(texts) > max_documents:
        candidates = candidates[:max_documents]
        texts = texts[:max_documents]

    payload = _build_payload(
        question,
        texts,
        min(top_n, len(texts)),
        model or MODEL_NAME,
    )

    data = _post(endpoint or DEFAULT_ENDPOINT, payload, _get_api_key(), timeout)

    try:
        results = data["output"]["results"]
    except (KeyError, TypeError) as exc:
        raise RerankError("Rerank 返回结构不符合预期") from exc

    if not isinstance(results, list) or not results:
        raise RerankError("Rerank 返回结果为空")

    merged = _merge_results(candidates, results)
    if not merged:
        raise RerankError("Rerank 返回的索引全部无效")

    return merged[:top_n]
