"""
ASR + OCR 多模态学习上下文融合（P4）

流程：
    原始 ASR segments + OCR 采样帧
    → 时间窗口对齐（语音锚定分组）
    → OCR 文本轻量归一化 / 去重
    → LearningContext（保留来源追踪）
    → LangChain Document
    → 复用现有 chunker 合并切片

约束：
- 只读本地 ASR JSON 与 OCR manifest，不调用任何外部 API；
- 不覆盖原始 ASR / OCR 识别结果，LearningContext 保留原始来源字段；
- OCR 只在真实采样时间戳上生效，不推断画面内容在整段时间内持续存在；
- 没有 OCR 采样的窗口保持纯 ASR，不标记为多模态；
- 不做 LLM 清洗，不硬编码课程术语替换，不修正无法确认的错字。
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document

from studylens.rag.chunker import process_documents
from studylens.rag.document_loader import load_documents
from studylens.settings import current_settings

# 默认参数（与 settings.py 中的可配置项保持一致）
DEFAULT_WINDOW_SECONDS = 30.0
DEFAULT_GAP_THRESHOLD = 5.0

# 画面内容行标记：真实采样时间戳，避免被误读为整段持续存在
_SCREEN_MARKER = "[画面 @{ts:.2f}s] "
_SCREEN_MARKER_RE = re.compile(r"\[画面 @(\d+(?:\.\d+)?)s\]")

OCR_OK_STATUSES = ("ok", "empty")


@dataclass
class LearningContext:
    """一个时间窗口的多模态学习上下文（ASR / OCR 可单独或同时存在）"""

    course_id: str
    source: str
    start_time: float
    end_time: float
    speech_text: str = ""
    screen_text: str = ""
    asr_segment_ids: list = field(default_factory=list)
    ocr_frame_ids: list = field(default_factory=list)
    ocr_frame_timestamps: list = field(default_factory=list)
    ocr_covered: bool = False
    asr_source: str | None = None
    ocr_source: str | None = None
    video_fingerprint: str | None = None
    window_id: str = ""
    # OCR 文本处理统计（用于验收核对，不影响识别结果本身）
    ocr_raw_chars: int = 0
    ocr_normalized_chars: int = 0
    ocr_dedup_removed: int = 0
    ocr_blank_removed: int = 0

    @property
    def modalities(self) -> list:
        """按实际内容判定模态，避免空文本被标记为 OCR 覆盖"""
        mods = []
        if self.speech_text:
            mods.append("asr")
        if self.screen_text:
            mods.append("ocr")
        return mods

    def to_dict(self):
        """转为可 JSON 序列化的字典（时间保留 3 位小数）"""
        return {
            "course_id": self.course_id,
            "source": self.source,
            "start_time": round(self.start_time, 3),
            "end_time": round(self.end_time, 3),
            "speech_text": self.speech_text,
            "screen_text": self.screen_text,
            "modalities": self.modalities,
            "asr_segment_ids": list(self.asr_segment_ids),
            "ocr_frame_ids": list(self.ocr_frame_ids),
            "ocr_frame_timestamps": [round(t, 3) for t in self.ocr_frame_timestamps],
            "ocr_covered": self.ocr_covered,
            "asr_source": self.asr_source,
            "ocr_source": self.ocr_source,
            "video_fingerprint": self.video_fingerprint,
            "window_id": self.window_id,
            "ocr_raw_chars": self.ocr_raw_chars,
            "ocr_normalized_chars": self.ocr_normalized_chars,
            "ocr_dedup_removed": self.ocr_dedup_removed,
            "ocr_blank_removed": self.ocr_blank_removed,
        }


# ==============================
# 读取本地数据
# ==============================

def load_asr_segments(transcript_path) -> list:
    """复用 document_loader 读取 ASR segments，保留原始 id / 时间 / 文本"""
    documents = load_documents(Path(transcript_path))
    segments = []
    for doc in documents:
        meta = doc.metadata
        segments.append({
            "id": meta.get("segment_id"),
            "start": float(meta.get("start_time") or 0.0),
            "end": float(meta.get("end_time") or 0.0),
            "text": (doc.page_content or "").strip(),
        })
    return segments


def transcript_duration(transcript_path) -> float:
    """读取转录 JSON 中的真实视频时长，用于计算 OCR 覆盖比例"""
    with open(transcript_path, encoding="utf-8") as handle:
        data = json.load(handle)
    try:
        return float(data.get("duration") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def load_ocr_frames(manifest_path) -> tuple:
    """
    读取 OCR manifest，过滤失败帧并去重。

    返回 (frames, meta)：
    - 只保留 status=ok/empty 且时间戳有效的帧；
    - 相同 frame_id 或相同时间戳只保留第一条（重复采样保护）；
    - meta 记录 manifest 来源、视频指纹与被剔除的重复帧数量。
    """
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)

    frames = []
    seen_ids = set()
    seen_timestamps = set()
    duplicate_removed = 0
    failed_skipped = 0

    for frame in manifest.get("frames", []):
        if frame.get("status") not in OCR_OK_STATUSES:
            failed_skipped += 1
            continue
        frame_id = frame.get("frame_id")
        try:
            timestamp = float(frame.get("timestamp"))
        except (TypeError, ValueError):
            failed_skipped += 1
            continue
        if frame_id in seen_ids or round(timestamp, 3) in seen_timestamps:
            duplicate_removed += 1
            continue
        seen_ids.add(frame_id)
        seen_timestamps.add(round(timestamp, 3))
        frames.append({
            "frame_id": frame_id,
            "timestamp": timestamp,
            "blocks": frame.get("blocks") or [],
            "text": frame.get("text") or "",
        })

    meta = {
        "ocr_source": str(Path(manifest_path)),
        "video_fingerprint": manifest.get("video_fingerprint"),
        "duplicate_frames_removed": duplicate_removed,
        "failed_frames_skipped": failed_skipped,
    }
    return frames, meta


# ==============================
# OCR 文本轻量归一化 / 去重
# ==============================

def _clean_line(text) -> str:
    """
    清理控制字符与首尾空白。

    只做可解释的最小处理：保留大小写、路径、参数名、标点与代码标识符，
    不做同义词替换、不纠正不确定的错字、不改变全半角。
    """
    if not isinstance(text, str):
        return ""
    chars = []
    for ch in text:
        if ch == "\t":
            chars.append(" ")
        elif ch.isprintable():
            chars.append(ch)
    return "".join(chars).strip()


def normalize_frame_lines(frame, min_confidence=0.0) -> tuple:
    """
    把单帧 OCR 结果转成去空、去控制字符的文本行。

    返回 (lines, stats)：
    - lines: [(timestamp, text)]，保持识别顺序；
    - stats: raw_chars / blank_removed / low_confidence_removed。
    confidence 过滤阈值可配置，过滤掉的原始数据仍保留在 manifest 中。
    """
    timestamp = frame["timestamp"]
    blocks = frame.get("blocks") or []
    raw_text = frame.get("text") or ""

    lines = []
    raw_chars = 0
    blank_removed = 0
    low_confidence_removed = 0

    if blocks:
        for block in blocks:
            raw = block.get("text") if isinstance(block, dict) else str(block)
            raw_chars += len(raw or "")
            score = block.get("score") if isinstance(block, dict) else None
            if min_confidence and isinstance(score, (int, float)) and score < min_confidence:
                low_confidence_removed += 1
                continue
            cleaned = _clean_line(raw)
            if not cleaned:
                blank_removed += 1
                continue
            lines.append((timestamp, cleaned))
    else:
        # 无 blocks 时退回使用整段文本，保证兼容旧服务返回
        raw_chars = len(raw_text)
        for raw_line in raw_text.splitlines():
            cleaned = _clean_line(raw_line)
            if not cleaned:
                blank_removed += 1
                continue
            lines.append((timestamp, cleaned))

    stats = {
        "raw_chars": raw_chars,
        "blank_removed": blank_removed,
        "low_confidence_removed": low_confidence_removed,
    }
    return lines, stats


# ==============================
# 时间窗口对齐
# ==============================

def build_windows(segments, window_seconds=DEFAULT_WINDOW_SECONDS,
                  gap_threshold=DEFAULT_GAP_THRESHOLD) -> list:
    """
    把原始 ASR segments 分组成语音窗口。

    规则（可解释、可配置）：
    - 按开始时间排序后顺序累积；
    - 与上一段间隔超过 gap_threshold 时断开（尊重语音停顿）；
    - 窗口时长超过 window_seconds 时断开（控制上下文长度）；
    - 窗口边界始终落在真实 segment 边界，不对文本二次切分。
    """
    windows = []
    current = None
    seen_ids = set()

    for segment in sorted(segments, key=lambda s: (s["start"], s["end"])):
        if segment["end"] < segment["start"]:
            # 时间倒序属于脏数据，跳过但不改写原始值
            continue
        if segment.get("id") is not None:
            if segment["id"] in seen_ids:
                continue
            seen_ids.add(segment["id"])

        if current is None:
            current = {
                "start": segment["start"],
                "end": segment["end"],
                "segments": [segment],
            }
            continue

        gap = segment["start"] - current["end"]
        span = segment["end"] - current["start"]
        if gap > gap_threshold or span > window_seconds:
            windows.append(current)
            current = {
                "start": segment["start"],
                "end": segment["end"],
                "segments": [segment],
            }
        else:
            current["segments"].append(segment)
            current["end"] = max(current["end"], segment["end"])

    if current is not None:
        windows.append(current)
    return windows


def _assign_ocr_frames(windows, frames, gap_threshold=DEFAULT_GAP_THRESHOLD) -> list:
    """
    把每个 OCR 帧按真实时间戳分配到唯一窗口。

    - 窗口按开始时间升序匹配 start <= ts <= end，命中第一个即停止；
    - 落在无语音间隙的帧收集后合并为纯 OCR 窗口（start=end=真实时间），
      不把画面内容扩展成一段持续时间；
    - 同一帧绝不会进入多个窗口。
    """
    for window in windows:
        window["frames"] = []

    orphans = []
    for frame in sorted(frames, key=lambda f: (f["timestamp"], str(f["frame_id"]))):
        target = None
        for window in windows:
            if window["start"] <= frame["timestamp"] <= window["end"]:
                target = window
                break
        if target is not None:
            target["frames"].append(frame)
        else:
            orphans.append(frame)

    # 相邻孤儿帧合并成一个纯 OCR 窗口
    group = []
    for frame in orphans:
        if group and frame["timestamp"] - group[-1]["timestamp"] > gap_threshold:
            windows.append(_ocr_only_window(group))
            group = []
        group.append(frame)
    if group:
        windows.append(_ocr_only_window(group))

    windows.sort(key=lambda w: (w["start"], w["end"]))
    return windows


def _ocr_only_window(frames) -> dict:
    """无语音覆盖的采样帧：窗口时间等于真实采样时间范围"""
    timestamps = [frame["timestamp"] for frame in frames]
    return {
        "start": min(timestamps),
        "end": max(timestamps),
        "segments": [],
        "frames": frames,
    }


# ==============================
# LearningContext 构建
# ==============================

def build_learning_contexts(
    course_id,
    transcript_path,
    ocr_manifest_path=None,
    window_seconds=None,
    gap_threshold=None,
    ocr_min_confidence=None,
) -> tuple:
    """
    构建整门课程的 LearningContext 列表。

    返回 (contexts, meta)：
    - contexts: LearningContext 列表，按时间升序；
    - meta: 数据来源与覆盖统计信息（用于验收报告）。
    """
    settings = current_settings()
    window_seconds = (settings.fusion_window_seconds
                      if window_seconds is None else window_seconds)
    gap_threshold = (settings.fusion_gap_threshold
                     if gap_threshold is None else gap_threshold)
    if ocr_min_confidence is None:
        ocr_min_confidence = settings.ocr_min_confidence

    transcript_path = Path(transcript_path)
    segments = load_asr_segments(transcript_path)
    windows = build_windows(segments, window_seconds, gap_threshold)

    frames = []
    ocr_meta = {
        "ocr_source": None,
        "video_fingerprint": None,
        "duplicate_frames_removed": 0,
        "failed_frames_skipped": 0,
    }
    if ocr_manifest_path:
        frames, ocr_meta = load_ocr_frames(ocr_manifest_path)

    windows = _assign_ocr_frames(windows, frames, gap_threshold)

    contexts = []
    for index, window in enumerate(windows):
        speech_parts = []
        segment_ids = []
        for segment in window["segments"]:
            segment_ids.append(segment["id"])
            if segment["text"]:
                speech_parts.append(segment["text"])

        # 同一窗口内跨帧去重：相同文本只保留首次出现，避免画面静止时无限重复
        screen_lines = []
        seen_lines = set()
        raw_chars = 0
        normalized_chars = 0
        dedup_removed = 0
        blank_removed = 0
        frame_ids = []
        frame_timestamps = []
        for frame in window["frames"]:
            frame_ids.append(frame["frame_id"])
            frame_timestamps.append(frame["timestamp"])
            lines, stats = normalize_frame_lines(frame, ocr_min_confidence)
            raw_chars += stats["raw_chars"]
            blank_removed += stats["blank_removed"]
            for timestamp, text in lines:
                if text in seen_lines:
                    dedup_removed += 1
                    continue
                seen_lines.add(text)
                normalized_chars += len(text)
                screen_lines.append((timestamp, text))

        screen_text = "\n".join(
            _SCREEN_MARKER.format(ts=ts) + text for ts, text in screen_lines
        )

        contexts.append(LearningContext(
            course_id=course_id,
            source=transcript_path.name,
            start_time=window["start"],
            end_time=window["end"],
            speech_text="\n".join(speech_parts),
            screen_text=screen_text,
            asr_segment_ids=segment_ids,
            ocr_frame_ids=frame_ids,
            ocr_frame_timestamps=frame_timestamps,
            ocr_covered=bool(window["frames"]),
            asr_source=str(transcript_path),
            ocr_source=ocr_meta["ocr_source"],
            video_fingerprint=ocr_meta["video_fingerprint"],
            window_id=f"{course_id}:w{index:04d}",
            ocr_raw_chars=raw_chars,
            ocr_normalized_chars=normalized_chars,
            ocr_dedup_removed=dedup_removed,
            ocr_blank_removed=blank_removed,
        ))

    meta = {
        "course_id": course_id,
        "transcript_path": str(transcript_path),
        "duration": transcript_duration(transcript_path),
        **ocr_meta,
    }
    return contexts, meta


def summarize_contexts(contexts, duration=0.0) -> dict:
    """
    汇总融合结果，区分纯 ASR / 纯 OCR / 融合窗口。

    OCR 覆盖比例按真实采样帧的跨度计算，并明确 full_coverage 是否成立，
    避免把局部采样当成整门课程的多模态识别。
    """
    pure_asr = 0
    pure_ocr = 0
    fused = 0
    empty = 0
    raw_chars = 0
    normalized_chars = 0
    dedup_removed = 0
    blank_removed = 0
    frame_ids = []
    timestamps = []

    for context in contexts:
        has_speech = bool(context.speech_text)
        has_screen = bool(context.screen_text)
        if has_speech and has_screen:
            fused += 1
        elif has_speech:
            pure_asr += 1
        elif has_screen:
            pure_ocr += 1
        else:
            empty += 1
        raw_chars += context.ocr_raw_chars
        normalized_chars += context.ocr_normalized_chars
        dedup_removed += context.ocr_dedup_removed
        blank_removed += context.ocr_blank_removed
        frame_ids.extend(context.ocr_frame_ids)
        timestamps.extend(context.ocr_frame_timestamps)

    first_ts = min(timestamps) if timestamps else None
    last_ts = max(timestamps) if timestamps else None
    span = (last_ts - first_ts) if timestamps else 0.0
    ratio = (span / duration) if duration else 0.0

    return {
        "total_contexts": len(contexts),
        "pure_asr": pure_asr,
        "pure_ocr": pure_ocr,
        "fused": fused,
        "empty": empty,
        "ocr_covered_windows": sum(1 for c in contexts if c.ocr_covered),
        "ocr_raw_chars": raw_chars,
        "ocr_normalized_chars": normalized_chars,
        "ocr_dedup_removed": dedup_removed,
        "ocr_blank_removed": blank_removed,
        "ocr_frame_count": len(frame_ids),
        "ocr_first_timestamp": first_ts,
        "ocr_last_timestamp": last_ts,
        "ocr_span_seconds": round(span, 3),
        "duration_seconds": round(duration, 3),
        "ocr_span_ratio": round(ratio, 4),
        # 只有采样跨度几乎覆盖全片时才视为完整多模态覆盖
        "full_coverage": bool(duration and ratio >= 0.99),
    }


# ==============================
# LangChain Document 转换与切片
# ==============================

def context_to_document(context) -> Document | None:
    """把一个 LearningContext 转成 LangChain Document；空内容返回 None"""
    sections = []
    if context.speech_text:
        sections.append("【语音内容】\n" + context.speech_text)
    if context.screen_text:
        sections.append("【画面内容】\n" + context.screen_text)
    if not sections:
        return None

    metadata = {
        "course_id": context.course_id,
        "source": context.source,
        "start_time": round(context.start_time, 3),
        "end_time": round(context.end_time, 3),
        "modalities": "+".join(context.modalities),
        "segment_ids": list(context.asr_segment_ids),
        "frame_ids": list(context.ocr_frame_ids),
        "frame_timestamps": [round(t, 3) for t in context.ocr_frame_timestamps],
        "ocr_covered": context.ocr_covered,
        "asr_source": context.asr_source,
        "ocr_source": context.ocr_source,
        "video_fingerprint": context.video_fingerprint,
        "context_id": context.window_id,
    }
    return Document(page_content="\n\n".join(sections), metadata=metadata)


def to_documents(contexts) -> list:
    """批量转换，跳过没有任何内容的窗口"""
    documents = []
    for context in contexts:
        document = context_to_document(context)
        if document is not None:
            documents.append(document)
    return documents


def prune_chunk_frame_metadata(chunk) -> Document:
    """
    按 chunk 实际包含的画面行裁剪 frame 元数据。

    RecursiveCharacterTextSplitter 会把合并后的整段 metadata 复制给每个切片，
    这里只保留文本中真实出现的画面时间戳，避免切片声称包含不属于它的画面证据。
    """
    present = {round(float(value), 2)
               for value in _SCREEN_MARKER_RE.findall(chunk.page_content)}
    metadata = chunk.metadata
    frame_ids = list(metadata.get("frame_ids") or [])
    timestamps = list(metadata.get("frame_timestamps") or [])

    kept_ids = []
    kept_timestamps = []
    for frame_id, timestamp in zip(frame_ids, timestamps):
        try:
            key = round(float(timestamp), 2)
        except (TypeError, ValueError):
            continue
        if key in present:
            kept_ids.append(frame_id)
            kept_timestamps.append(timestamp)

    metadata["frame_ids"] = kept_ids
    metadata["frame_timestamps"] = kept_timestamps
    metadata["ocr_covered"] = bool(kept_ids)
    has_speech = "【语音内容】" in chunk.page_content
    metadata["modalities"] = "+".join(
        name for name, exists in (("asr", has_speech), ("ocr", bool(kept_ids))) if exists
    )
    return chunk


def build_chunks(contexts, chunk_size=500, chunk_overlap=50) -> list:
    """复用现有 chunker 合并切片，并裁剪画面元数据"""
    documents = to_documents(contexts)
    chunks = process_documents(documents, chunk_size, chunk_overlap)
    return [prune_chunk_frame_metadata(chunk) for chunk in chunks]
