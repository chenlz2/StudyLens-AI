"""
检索证据（Evidence）与答案引用（Citation）

职责区分：
- Evidence：检索阶段召回、并送入 LLM 上下文的候选证据；
- Citation：模型回答中显式编号引用、且能对应到候选证据的有效引用。

重要约束：召回不等于引用。只有回答里出现 [资料N] 且 N 在候选范围内，
才算该证据被真正引用，避免把全部召回资料当成答案依据。
"""
import re
from dataclasses import dataclass
from typing import Optional, Tuple

# 与 qa.build_context 的编号格式保持一致：[资料1]、[资料 1]
CITATION_PATTERN = re.compile(r"\[资料\s*(\d+)\]")


def _split_modalities(value) -> Tuple[str, ...]:
    """
    归一化模态字段。

    Milvus 里存储为 "asr+ocr" 字符串，本地 Mock 也可能给列表；
    这里统一成元组，避免调用方各自判断类型。
    """
    if value is None:
        return ()
    if isinstance(value, str):
        return tuple(part for part in value.split("+") if part)
    if isinstance(value, (list, tuple)):
        return tuple(str(part) for part in value if part)
    return (str(value),)


@dataclass(frozen=True)
class Evidence:
    """单条检索候选证据，字段与 retriever 返回结构对齐"""

    # Milvus 主键统一转字符串，避免前端大整数精度丢失
    chunk_id: Optional[str]
    course_id: Optional[str]
    text: Optional[str]
    source: Optional[str]
    start_time: Optional[float]
    end_time: Optional[float]
    # 召回分数：随模式变化，含义由 score_type 决定（cosine / bm25 / rrf）
    recall_score: Optional[float] = None
    # 重排分数：仅 hybrid_rerank 模式有值，只在本次请求内可比
    rerank_score: Optional[float] = None
    score_type: Optional[str] = None
    retrieval_mode: str = "dense"
    # 在本次检索结果中的序号，与上下文中的 [资料N] 一一对应
    rank: int = 0
    # 多模态来源信息：仅 multimodal 数据来源有值；ASR 来源保持默认空值
    modalities: Tuple[str, ...] = ()
    frame_ids: Tuple[str, ...] = ()
    frame_timestamps: Tuple[float, ...] = ()
    ocr_covered: bool = False
    window_id: Optional[str] = None

    @classmethod
    def from_record(cls, record, mode="dense", rank=0):
        """把 retriever 返回的 dict 转为 Evidence，不做任何检索逻辑"""

        chunk_id = record.get("id")

        return cls(
            chunk_id=str(chunk_id) if chunk_id is not None else None,
            course_id=record.get("course_id"),
            text=record.get("text"),
            source=record.get("source"),
            start_time=record.get("start_time"),
            end_time=record.get("end_time"),
            recall_score=record.get("score"),
            rerank_score=record.get("rerank_score"),
            # dense 结果不带 score_type，按余弦相似度解释（与 V1 行为一致）
            score_type=record.get("score_type", "cosine"),
            retrieval_mode=mode,
            rank=rank,
            modalities=_split_modalities(record.get("modalities")),
            frame_ids=tuple(record.get("frame_ids") or ()),
            frame_timestamps=tuple(record.get("frame_timestamps") or ()),
            ocr_covered=bool(record.get("ocr_covered")),
            window_id=record.get("window_id"),
        )

    def to_context_dict(self):
        """转成 build_context 需要的字段结构，保证 V1 上下文格式不变"""

        return {
            "text": self.text,
            "source": self.source,
            "start_time": self.start_time,
            "end_time": self.end_time,
        }


@dataclass(frozen=True)
class Citation:
    """回答中真正引用到的证据（引用内容即对应 Evidence）"""

    # 对应上下文中的 [资料N]
    evidence_index: int
    chunk_id: Optional[str]
    course_id: Optional[str]
    source: Optional[str]
    start_time: Optional[float]
    end_time: Optional[float]
    recall_score: Optional[float]
    rerank_score: Optional[float]
    score_type: Optional[str]
    # 多模态来源信息随引用一并传递，保证引用可追溯到真实画面帧
    modalities: Tuple[str, ...] = ()
    frame_ids: Tuple[str, ...] = ()
    frame_timestamps: Tuple[float, ...] = ()
    ocr_covered: bool = False
    window_id: Optional[str] = None

    @classmethod
    def from_evidence(cls, evidence, evidence_index):
        return cls(
            evidence_index=evidence_index,
            chunk_id=evidence.chunk_id,
            course_id=evidence.course_id,
            source=evidence.source,
            start_time=evidence.start_time,
            end_time=evidence.end_time,
            recall_score=evidence.recall_score,
            rerank_score=evidence.rerank_score,
            score_type=evidence.score_type,
            modalities=evidence.modalities,
            frame_ids=evidence.frame_ids,
            frame_timestamps=evidence.frame_timestamps,
            ocr_covered=evidence.ocr_covered,
            window_id=evidence.window_id,
        )


def extract_citations(answer, evidence):
    """
    从模型回答中提取有效引用。

    规则：
    - 只承认形如 [资料N] 的显式编号；
    - N 必须落在候选证据范围内，越界编号直接忽略；
    - 同一编号重复出现只保留一条，按首次出现顺序返回。
    """

    if not answer or not evidence:
        return []

    citations = []
    seen = set()

    for match in CITATION_PATTERN.finditer(answer):
        index = int(match.group(1))

        # 越界编号说明模型引用了不存在的资料，不能当作有效引用
        if index < 1 or index > len(evidence):
            continue

        if index in seen:
            continue
        seen.add(index)

        citations.append(
            Citation.from_evidence(evidence[index - 1], index)
        )

    return citations
