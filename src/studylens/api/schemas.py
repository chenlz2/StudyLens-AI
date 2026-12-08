"""
API 请求与响应模型

校验规则尽量复用业务层已有的课程 ID 规则，避免两套标准。
"""
from datetime import datetime
from typing import Annotated, Any, Dict, List, Optional

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from studylens.rag.vector_store import build_course_filter
from studylens.settings import DATA_SOURCES, RETRIEVAL_MODES

# top_k 上限，避免一次请求返回过多片段
MAX_TOP_K = 20


def _validate_course_id(value):
    """复用业务层的课程 ID 安全校验：空值、非法字符、通配符都会被拒绝"""
    value = value.strip()
    build_course_filter(value)
    return value


# QA 与 Agent 请求共享同一套课程 ID 规则，避免两处标准漂移
CourseId = Annotated[
    str,
    Field(min_length=1, max_length=128, description="课程 ID"),
    AfterValidator(_validate_course_id),
]


class QARequest(BaseModel):
    """课程问答请求"""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="用户问题",
    )
    course_id: CourseId
    top_k: int = Field(
        default=5,
        ge=1,
        le=MAX_TOP_K,
        description="返回的相关片段数量",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):
        """拒绝纯空白问题"""
        value = value.strip()
        if not value:
            raise ValueError("问题不能为空")
        return value


class SourceItem(BaseModel):
    """检索来源，字段与 Retriever 返回结构保持一致"""

    # Milvus INT64 主键以字符串返回，避免 JavaScript Number 精度丢失
    id: Optional[str] = None
    # 来源所属课程，便于前端校验课程过滤结果
    course_id: Optional[str] = None
    text: Optional[str] = None
    score: Optional[float] = None
    # 分数类型：cosine / bm25 / rrf，避免把不同量纲的分数统一当相似度
    score_type: Optional[str] = None
    # hybrid_rerank 模式下的重排分数（原始召回分仍在 score）
    rerank_score: Optional[float] = None
    source: Optional[str] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None

    @field_validator("id", mode="before")
    @classmethod
    def coerce_id_to_str(cls, value):
        """业务层仍返回 int，这里统一转为字符串，兼容旧数据"""
        if value is None:
            return None
        return str(value)


class QAResponse(BaseModel):
    """课程问答响应"""

    question: str
    answer: str
    course_id: str
    # 本次实际使用的检索模式，避免新增字段被响应模型过滤
    retrieval_mode: Optional[str] = None
    sources: List[SourceItem] = Field(default_factory=list)


# ========== 课程问答 V2：证据与引用 ==========


class QAAnswerRequest(QARequest):
    """V2 问答请求，额外允许显式指定检索模式"""

    mode: Optional[str] = Field(
        default=None,
        description="检索模式：dense / bm25 / hybrid / hybrid_rerank",
    )

    @field_validator("mode")
    @classmethod
    def validate_mode(cls, value):
        """非法模式在请求层直接拒绝，不进入检索流程"""
        if value is None:
            return None

        mode = value.strip().lower()
        if mode not in RETRIEVAL_MODES:
            raise ValueError(
                f"不支持的检索模式：{value!r}，可选 {' / '.join(RETRIEVAL_MODES)}"
            )
        return mode


class EvidenceItem(BaseModel):
    """检索候选证据，不等于答案引用"""

    model_config = ConfigDict(from_attributes=True)

    # 与上下文 [资料N] 对应的序号
    rank: int
    chunk_id: Optional[str] = None
    course_id: Optional[str] = None
    text: Optional[str] = None
    source: Optional[str] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    # 召回分数，含义由 score_type 决定
    recall_score: Optional[float] = None
    # 重排分数，仅 hybrid_rerank 模式有值
    rerank_score: Optional[float] = None
    score_type: Optional[str] = None
    retrieval_mode: Optional[str] = None


class CitationItem(BaseModel):
    """回答中真正引用到的证据"""

    model_config = ConfigDict(from_attributes=True)

    evidence_index: int
    chunk_id: Optional[str] = None
    course_id: Optional[str] = None
    source: Optional[str] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    recall_score: Optional[float] = None
    rerank_score: Optional[float] = None
    score_type: Optional[str] = None


class RetrievalStats(BaseModel):
    """检索可观测信息，便于评估与排查"""

    recall_ms: Optional[float] = None
    rerank_ms: Optional[float] = None
    total_ms: Optional[float] = None
    embedding_calls: int = 0
    rerank_calls: int = 0


class QAAnswerResponse(BaseModel):
    """V2 问答响应：候选证据与有效引用的显式区分"""

    question: str
    answer: str
    course_id: str
    retrieval_mode: str
    # insufficient / no_citation / cited
    citation_status: str
    insufficient: bool = False
    evidence: List[EvidenceItem] = Field(default_factory=list)
    citations: List[CitationItem] = Field(default_factory=list)
    retrieval: RetrievalStats = Field(default_factory=RetrievalStats)


# ========== Agent 学习任务 ==========


class AgentRunRequest(BaseModel):
    """复杂学习任务请求"""

    task: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="学习任务，如知识解释、知识点总结",
    )
    course_id: CourseId
    mode: Optional[str] = Field(
        default=None,
        description="检索模式：dense / bm25 / hybrid / hybrid_rerank",
    )
    thread_id: Optional[str] = Field(
        default=None,
        max_length=64,
        description="会话标识；相同 thread_id 复用同一份会话状态",
    )
    # 学习技能：显式指定时按该技能的步骤与证据约束执行；不传则保持原有行为
    skill: Optional[str] = Field(
        default=None,
        max_length=64,
        description="学习技能名：course-summary / interview-preparation / quiz-generation",
    )

    @field_validator("task")
    @classmethod
    def validate_task(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("学习任务不能为空")
        return value

    @field_validator("mode")
    @classmethod
    def validate_mode(cls, value):
        if value is None:
            return None

        mode = value.strip().lower()
        if mode not in RETRIEVAL_MODES:
            raise ValueError(
                f"不支持的检索模式：{value!r}，可选 {' / '.join(RETRIEVAL_MODES)}"
            )
        return mode

    @field_validator("thread_id")
    @classmethod
    def validate_thread_id(cls, value):
        if value is None:
            return None
        value = value.strip()
        return value or None


class VerificationInfo(BaseModel):
    """证据验证与引用审计结果"""

    evidence_count: int = 0
    # 通过课程与文本校验、可被引用的证据编号
    citable_indices: List[int] = Field(default_factory=list)
    # 被拒绝的证据及原因（课程不匹配、文本为空）
    rejected: List[Dict[str, Any]] = Field(default_factory=list)
    # 任务关键词被证据覆盖的比例
    coverage: float = 0.0
    sufficient: bool = False
    reason: Optional[str] = None
    citation_count: int = 0
    # 回答中编号越界或证据不可引用的标记
    invalid_citations: List[int] = Field(default_factory=list)
    # 引用编号有效但内容不支持的句子
    unsupported_claims: List[Dict[str, Any]] = Field(default_factory=list)


class AgentRunResponse(BaseModel):
    """Agent 任务响应：规划、证据、引用与执行预算全部可见"""

    thread_id: str
    task: str
    course_id: str
    retrieval_mode: str
    answer: str
    # insufficient / no_citation / cited / failed
    citation_status: str
    # 整体执行结果：completed / partial / insufficient / failed
    status: str = "completed"
    evidence: List[EvidenceItem] = Field(default_factory=list)
    citations: List[CitationItem] = Field(default_factory=list)
    plan: List[str] = Field(default_factory=list)
    queries: List[str] = Field(default_factory=list)
    verification: VerificationInfo = Field(default_factory=VerificationInfo)
    retries: int = 0
    # 模型请求的工具调用次数（含被 Middleware 拦截的）
    tool_calls: int = 0
    # 真正执行的工具次数
    tool_executions: int = 0
    # 工具执行但业务失败（或工具抛错）的次数
    tool_failures: int = 0
    # 被 Middleware 在执行前拦截的次数
    tool_blocked: int = 0
    errors: List[str] = Field(default_factory=list)
    finished: bool = False
    # 本次任务实际使用的学习技能（未使用为 None）
    skill: Optional[str] = None


class SkillInfo(BaseModel):
    """一个可加载的学习技能"""

    name: str
    description: str
    triggers: List[str] = Field(default_factory=list)


# ========== DeepAgents 复杂学习任务（实验性） ==========


class DeepAgentRunRequest(BaseModel):
    """DeepAgents 复杂学习任务请求"""

    task: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="学习任务：整理核心知识点、代码示例、面试题与视频时间戳",
    )
    course_id: CourseId
    mode: Optional[str] = Field(
        default=None,
        description="检索模式：dense / bm25 / hybrid / hybrid_rerank",
    )
    # 数据来源与检索模式是两个独立维度，不合并成一个参数
    data_source: Optional[str] = Field(
        default=None,
        description="检索数据来源：asr（默认）/ multimodal（ASR+OCR）",
    )

    @field_validator("task")
    @classmethod
    def validate_task(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("学习任务不能为空")
        return value

    @field_validator("mode")
    @classmethod
    def validate_mode(cls, value):
        if value is None:
            return None

        mode = value.strip().lower()
        if mode not in RETRIEVAL_MODES:
            raise ValueError(
                f"不支持的检索模式：{value!r}，可选 {' / '.join(RETRIEVAL_MODES)}"
            )
        return mode

    @field_validator("data_source")
    @classmethod
    def validate_data_source(cls, value):
        if value is None:
            return None

        source = value.strip().lower()
        if source not in DATA_SOURCES:
            raise ValueError(
                f"不支持的数据来源：{value!r}，可选 {' / '.join(DATA_SOURCES)}"
            )
        return source


class DeepAgentEvidenceItem(EvidenceItem):
    """DeepAgents 证据：额外保留多模态来源，便于追溯到真实画面帧"""

    modalities: List[str] = Field(default_factory=list)
    frame_ids: List[str] = Field(default_factory=list)
    frame_timestamps: List[float] = Field(default_factory=list)
    ocr_covered: bool = False
    window_id: Optional[str] = None


class DeepAgentCitationItem(CitationItem):
    """DeepAgents 引用：与证据同源，同样保留画面追踪字段"""

    modalities: List[str] = Field(default_factory=list)
    frame_ids: List[str] = Field(default_factory=list)
    frame_timestamps: List[float] = Field(default_factory=list)
    ocr_covered: bool = False
    window_id: Optional[str] = None


class DeepAgentBudgetInfo(BaseModel):
    """执行预算与耗时：检索工具按角色拆分，证据读取独立计量"""

    tool_calls: int = 0
    tool_blocked: int = 0
    main_tool_calls: int = 0
    main_tool_blocked: int = 0
    main_tool_limit: int = 0
    subagent_tool_calls: int = 0
    subagent_tool_blocked: int = 0
    subagent_tool_limit: int = 0
    evidence_reads: int = 0
    evidence_read_limit: int = 0
    task_delegation_limit: int = 0
    tool_executions: int = 0
    tool_failures: int = 0
    timeout_s: float = 0.0
    elapsed_ms: Optional[float] = None
    model_call_limit_main: int = 0
    model_call_limit_subagent: int = 0


class DeepAgentRunResponse(BaseModel):
    """DeepAgents 学习任务响应：报告 + 证据 + 引用 + 预算 + 执行状态"""

    task: str
    course_id: str
    retrieval_mode: str
    # asr / multimodal：实际使用的数据来源
    data_source: str
    answer: str
    # completed / partial / insufficient / failed / budget_exhausted / index_unavailable
    status: str
    # cited / no_citation / insufficient / failed
    citation_status: str
    evidence: List[DeepAgentEvidenceItem] = Field(default_factory=list)
    citations: List[DeepAgentCitationItem] = Field(default_factory=list)
    # 编号越界或证据不可引用的 [资料N]
    invalid_citations: List[int] = Field(default_factory=list)
    # 框架 write_todos 留下的任务清单
    todos: List[Dict[str, Any]] = Field(default_factory=list)
    budget: DeepAgentBudgetInfo = Field(default_factory=DeepAgentBudgetInfo)
    errors: List[str] = Field(default_factory=list)
    finished: bool = False


# ========== 课程管理 ==========

class CourseResponse(BaseModel):
    """课程详情，字段与 courses 表一一对应"""

    model_config = ConfigDict(from_attributes=True)

    id: int
    course_id: str
    name: str
    video_path: str
    video_duration: Optional[float]
    status: str
    chunk_count: int
    created_at: datetime
    updated_at: datetime


class CourseListResponse(BaseModel):
    """分页课程列表"""

    items: List[CourseResponse]
    total: int
    page: int
    page_size: int


class CourseUpdateRequest(BaseModel):
    """允许修改的课程字段，目前仅课程名称"""

    name: str = Field(..., min_length=1, max_length=255)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("课程名称不能为空")
        return value


class TaskResponse(BaseModel):
    """处理任务记录"""

    model_config = ConfigDict(from_attributes=True)

    id: int
    status: str
    stage: Optional[str]
    error: Optional[str]
    created_at: datetime
    started_at: Optional[datetime]
    finished_at: Optional[datetime]


class TaskDetailResponse(TaskResponse):
    """任务详情，额外携带业务课程 ID"""

    course_id: str


class UploadResponse(BaseModel):
    """上传受理响应（HTTP 202）"""

    course_id: str
    task_id: int
    status: str
