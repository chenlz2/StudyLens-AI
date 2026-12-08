"""
Agent 状态定义与执行预算

约束：
- 状态只保存基础可序列化类型，便于 LangGraph Checkpointer 序列化；
- Evidence 以 dict 形式存放，需要时用 evidence_from_dict 还原；
- 预算常量集中在此，节点函数只引用，不各自硬编码。
"""
from dataclasses import asdict
from typing import TypedDict

from pydantic import BaseModel, Field

from studylens.evidence import Evidence

# ===== 执行预算：防止无限循环与无界工具调用 =====

# 证据不足时最多补充检索轮数
MAX_SUPPLEMENT_ROUNDS = 2
# 单次任务累计工具调用上限
MAX_TOOL_CALLS = 8
# 候选证据条数上限，避免上下文无限增长
MAX_EVIDENCE = 20
# create_agent 内部「模型推理-工具调用」循环上限
# 注：LangGraph 的 recursion_limit 统计的是超步数，一次工具往返占 2 步，
# 真正的工具次数由 ToolCallLimitMiddleware(MAX_TOOL_CALLS) 硬限制，
# 模型调用次数由 ModelCallLimitMiddleware(AGENT_MODEL_CALL_LIMIT) 限制，
# recursion_limit 只作为最后兜底，因此给足余量避免正常循环被误杀。
AGENT_RECURSION_LIMIT = 32
# create_agent 内部模型调用次数上限，由 ModelCallLimitMiddleware 强制执行
AGENT_MODEL_CALL_LIMIT = 6
# LangGraph 图执行步数上限
GRAPH_RECURSION_LIMIT = 30
# 任务关键词被证据文本覆盖的最低比例，低于该值视为证据不足
MIN_EVIDENCE_COVERAGE = 0.25


class TaskPlan(BaseModel):
    """Planner 的结构化输出：只做规划，不给答案"""

    intent: str = Field(
        default="qa",
        description="任务类型，qa=直接问答，explain=知识解释，summary=知识点总结",
    )
    queries: list[str] = Field(
        default_factory=list,
        description="按重要性排序的检索子问题，每个子问题应可独立检索",
    )


class AgentState(TypedDict, total=False):
    """LangGraph 工作流状态"""

    # 用户任务原文与课程范围（课程范围由服务端固定，模型不可改）
    task: str
    course_id: str
    mode: str

    # 任务规划
    intent: str
    plan: list[str]
    # 实际执行过的检索问题（含补充检索）
    queries: list[str]

    # 候选证据与验证结果
    evidence: list[dict]
    verification: dict

    # 预算计数：请求次数 / 实际执行次数 / 执行失败次数 / 被拦截次数
    retries: int
    tool_calls: int
    tool_executions: int
    tool_failures: int
    tool_blocked: int
    # 工具执行事件（按发生顺序记录，execute 阶段即写入，不依赖 invoke 正常返回）
    tool_events: list[dict]

    # 执行状态：failed / insufficient / partial / completed
    execution_failed: bool
    status: str

    # 输出
    answer: str
    citations: list[dict]
    citation_status: str
    errors: list[str]
    finished: bool


def evidence_to_dict(evidence):
    """Evidence → 可序列化 dict（Checkpointer 与 API 共用）"""

    return asdict(evidence)


def evidence_from_dict(data):
    """dict → Evidence，未知字段直接忽略，避免旧存档导致崩溃"""

    allowed = set(Evidence.__dataclass_fields__)
    return Evidence(**{key: value for key, value in data.items() if key in allowed})


def merge_evidence(existing, incoming):
    """
    合并候选证据：按 chunk_id 去重，保留先出现的顺序，并重排编号。

    编号重排是必要的：上下文中的 [资料N] 必须与最终 evidence 顺序一致。
    """

    merged = []
    seen = set()

    for item in list(existing) + list(incoming):
        key = item.get("chunk_id") or id(item)
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
        if len(merged) >= MAX_EVIDENCE:
            break

    for rank, item in enumerate(merged, start=1):
        item["rank"] = rank

    return merged
