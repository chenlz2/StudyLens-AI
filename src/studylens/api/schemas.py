"""
API 请求与响应模型

校验规则尽量复用业务层已有的课程 ID 规则，避免两套标准。
"""
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from studylens.rag.vector_store import build_course_filter
from studylens.settings import RETRIEVAL_MODES

# top_k 上限，避免一次请求返回过多片段
MAX_TOP_K = 20


class QARequest(BaseModel):
    """课程问答请求"""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="用户问题",
    )
    course_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="课程 ID",
    )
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

    @field_validator("course_id")
    @classmethod
    def validate_course_id(cls, value):
        """复用业务层的课程 ID 安全校验"""
        value = value.strip()
        build_course_filter(value)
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
