"""
自动化视频处理与批量知识入库 Pipeline

串联：视频校验/元数据 → 音频提取 → 语音识别 → 转录保存 → 向量化入库。

说明：
- 串行处理，不引入多线程/多进程。
- 课程重复检查只是“入库前的最佳努力预检查”，
  不等同于数据库层面的事务性幂等保证。
- 不自动删除原始视频或中间文件。
"""
import hashlib
import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path

from studylens.asr.transcriber import transcribe_audio
from studylens.media.audio import extract_audio
from studylens.media.metadata import get_video_metadata
from studylens.paths import PROJECT_ROOT
from studylens.rag.ingestion import course_exists, ingest_course
from studylens.rag.vector_store import build_course_filter, connect_milvus

# 支持的视频后缀
SUPPORTED_VIDEO_SUFFIXES = {
    ".mp4", ".mkv", ".avi", ".mov", ".flv", ".webm", ".m4v",
}

# 默认输出根目录
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "output"

# 转录语言与缓存版本，参与缓存匹配
TRANSCRIPT_LANGUAGE = "zh"
PIPELINE_VERSION = "1"

logger = logging.getLogger(__name__)


def _notify_stage(callback, stage):
    """可选阶段回调；回调自身异常只记录日志，不中断视频处理"""
    if callback is None:
        return
    try:
        callback(stage)
    except Exception:
        logger.warning("阶段回调执行失败：%s", stage, exc_info=True)


def generate_course_id(video_path):
    """
    生成稳定且避免同名冲突的课程 ID。

    规则：文件名（净化后） + 绝对路径 SHA1 前 10 位。
    同一路径重复处理得到相同 ID，不同目录下的同名文件不会冲突。
    """
    video_path = Path(video_path).resolve()

    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", video_path.stem).strip("_").lower()
    if not stem:
        stem = "course"

    digest = hashlib.sha1(str(video_path).encode("utf-8")).hexdigest()[:10]

    return f"{stem}_{digest}"


def process_video(
    video_path,
    course_id=None,
    output_dir=None,
    reuse_cache=True,
    dry_run=False,
    stage_callback=None,
):
    """
    处理单个视频并完成入库。

    Args:
        video_path: 视频文件路径
        course_id: 可选，不传则自动生成稳定 ID
        output_dir: 输出根目录，默认 data/output
        reuse_cache: 是否复用匹配的音频/转录缓存
        dry_run: 只返回处理计划，不执行 ffprobe/ffmpeg/转录/入库
        stage_callback: 可选回调，在 metadata/audio/transcribe/ingest
            各阶段开始时以阶段名为参数调用，用于外部记录真实阶段

    Returns:
        dict: 课程 ID、状态、各阶段耗时、输出路径、Chunk 与入库数量等
    """

    video_path = Path(video_path)
    course_id = course_id or generate_course_id(video_path)

    result = {
        "course_id": course_id,
        "status": "pending",
        "stage": "validate",
        "video_path": str(video_path),
        "audio_path": None,
        "transcript_path": None,
        "transcript_json_path": None,
        "stage_durations": {},
        "duration_seconds": 0.0,
        "reused_audio": False,
        "reused_transcript": False,
        "document_count": None,
        "chunk_count": None,
        "inserted_count": None,
        "warning": None,
        "error": None,
    }

    paths = None
    status_payload = None
    current_stage = "validate"
    started_at = time.perf_counter()

    try:
        # ① 先校验课程 ID，避免非法字符影响后续状态文件路径
        build_course_filter(course_id)

        if not video_path.is_file():
            raise FileNotFoundError(f"视频文件不存在：{video_path}")

        if video_path.suffix.lower() not in SUPPORTED_VIDEO_SUFFIXES:
            raise ValueError(f"不支持的视频格式：{video_path.suffix}")

        paths = _build_paths(course_id, output_dir)
        result["audio_path"] = str(paths["audio"])
        result["transcript_path"] = str(paths["transcript_txt"])
        result["transcript_json_path"] = str(paths["transcript_json"])

        # ② dry-run 只展示计划，不调用任何处理能力
        if dry_run:
            result["status"] = "dry_run"
            result["stage"] = "plan"
            return result

        # 记录“已开始”状态，便于失败后排查
        status_payload = _new_status(course_id, video_path, "running", current_stage)
        _write_json(paths["status"], status_payload)

        # ③ 入库前检查课程是否已存在；已存在则跳过，不删除也不覆盖
        if _course_already_ingested(course_id):
            result["status"] = "skipped_existing"
            result["stage"] = "check_existing"
            status_payload.update(
                status="skipped_existing",
                stage="check_existing",
                updated_at=_now(),
            )
            _write_json(paths["status"], status_payload)
            return result

        # ④ 提取视频元数据
        current_stage = "metadata"
        _notify_stage(stage_callback, current_stage)
        start = time.perf_counter()
        metadata = get_video_metadata(video_path)
        result["stage_durations"]["metadata"] = round(time.perf_counter() - start, 3)
        status_payload.update(stage="metadata", updated_at=_now())
        _write_json(paths["status"], status_payload)

        # ⑤ 读取缓存清单，并判断是否与当前视频、当前配置匹配
        video_fingerprint = _video_fingerprint(video_path)
        config_fingerprint = _current_pipeline_config()
        manifest = _read_json(paths["cache"])

        cache_matches = (
            reuse_cache
            and bool(manifest)
            and manifest.get("video") == video_fingerprint
            and manifest.get("config") == config_fingerprint
        )

        audio_reusable = cache_matches and paths["audio"].is_file()
        transcript_reusable = cache_matches and _transcript_is_valid(
            paths["transcript_json"]
        )

        # ⑥ 音频提取（有效缓存可直接复用）
        current_stage = "audio"
        _notify_stage(stage_callback, current_stage)
        if audio_reusable:
            result["reused_audio"] = True
        else:
            start = time.perf_counter()
            extract_audio(video_path, paths["audio"])
            result["stage_durations"]["audio"] = round(time.perf_counter() - start, 3)

        # ⑦ 语音识别（有效缓存可直接复用）
        current_stage = "transcribe"
        _notify_stage(stage_callback, current_stage)
        if transcript_reusable:
            result["reused_transcript"] = True
            json_path = paths["transcript_json"]
        else:
            start = time.perf_counter()
            transcription = transcribe_audio(paths["audio"], paths["transcript_txt"])
            result["stage_durations"]["transcribe"] = round(
                time.perf_counter() - start, 3
            )
            # 兼容 transcribe_audio 返回的 json_path
            json_path = Path(transcription.get("json_path", paths["transcript_json"]))

        # ⑧ 写入或刷新缓存清单（记录当前视频指纹与处理配置）
        manifest = {
            "course_id": course_id,
            "video": video_fingerprint,
            "config": config_fingerprint,
            "audio": {"path": str(paths["audio"])},
            "transcript": {
                "txt_path": str(paths["transcript_txt"]),
                "json_path": str(json_path),
            },
            "updated_at": _now(),
        }
        _write_json(paths["cache"], manifest)

        status_payload.update(
            stage="transcribe_done",
            updated_at=_now(),
            video_metadata=metadata,
            audio_path=str(paths["audio"]),
            transcript_json_path=str(json_path),
            reused_audio=result["reused_audio"],
            reused_transcript=result["reused_transcript"],
        )
        _write_json(paths["status"], status_payload)

        # ⑨ 调用已有入库函数：加载、切片、Embedding、写入 Milvus
        current_stage = "ingest"
        _notify_stage(stage_callback, current_stage)
        start = time.perf_counter()
        ingest_result = ingest_course(json_path, course_id)
        result["stage_durations"]["ingest"] = round(time.perf_counter() - start, 3)

        result["document_count"] = ingest_result.get("document_count")
        result["chunk_count"] = ingest_result.get("chunk_count")
        result["inserted_count"] = ingest_result.get("inserted_count")

        # ⑩ 部分入库时明确标记，不删除也不覆盖已有数据
        if (
            result["chunk_count"] is not None
            and result["inserted_count"] is not None
            and result["inserted_count"] < result["chunk_count"]
        ):
            result["status"] = "partial"
            result["warning"] = (
                f"仅成功插入 {result['inserted_count']}/{result['chunk_count']} 条，"
                "已有数据未做删除或覆盖，请人工核查"
            )
        else:
            result["status"] = "completed"

        result["stage"] = "done"
        result["duration_seconds"] = round(time.perf_counter() - started_at, 3)

        status_payload.update(
            status=result["status"],
            stage="done",
            updated_at=_now(),
            duration_seconds=result["duration_seconds"],
            stage_durations=result["stage_durations"],
            document_count=result["document_count"],
            chunk_count=result["chunk_count"],
            inserted_count=result["inserted_count"],
            warning=result["warning"],
        )
        _write_json(paths["status"], status_payload)

        return result

    except Exception as exc:
        # 单个视频失败只记录状态，不影响调用方继续处理其他视频
        result["status"] = "failed"
        result["stage"] = current_stage
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["duration_seconds"] = round(time.perf_counter() - started_at, 3)

        if paths is not None:
            status_payload = status_payload or _new_status(
                course_id, video_path, "failed", current_stage
            )
            status_payload.update(
                status="failed",
                stage=current_stage,
                updated_at=_now(),
                duration_seconds=result["duration_seconds"],
                error=result["error"],
            )
            _write_json(paths["status"], status_payload)

        return result


def process_directory(
    directory,
    limit=None,
    output_dir=None,
    reuse_cache=True,
    dry_run=False,
):
    """
    批量处理目录中的视频，默认串行执行。

    单个视频失败会记录在 results 中，不中断其他视频。
    limit 用于限制本次处理的数量。
    """

    directory = Path(directory)

    if not directory.is_dir():
        raise NotADirectoryError(f"目录不存在：{directory}")

    if limit is not None and (
        not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0
    ):
        raise ValueError("limit 必须是大于 0 的整数或 None")

    # ① 扫描支持的视频文件并按文件名排序，保证执行顺序稳定
    video_files = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_VIDEO_SUFFIXES
    )

    # ② 限制数量
    if limit is not None:
        video_files = video_files[:limit]

    results = []
    summary = {
        "completed": 0,
        "partial": 0,
        "skipped_existing": 0,
        "failed": 0,
        "dry_run": 0,
    }

    # ③ 串行处理，每个视频独立捕获异常
    for video_path in video_files:
        try:
            result = process_video(
                video_path,
                output_dir=output_dir,
                reuse_cache=reuse_cache,
                dry_run=dry_run,
            )
        except Exception as exc:
            # process_video 自身已兜底，这里是额外保护
            result = {
                "course_id": generate_course_id(video_path),
                "status": "failed",
                "video_path": str(video_path),
                "error": f"{type(exc).__name__}: {exc}",
            }

        results.append(result)

        status = result.get("status")
        if status in summary:
            summary[status] += 1

    return {
        "directory": str(directory),
        "dry_run": dry_run,
        "total": len(results),
        "results": results,
        "summary": summary,
    }


def _build_paths(course_id, output_dir=None):
    """构建音频、转录、缓存和状态文件路径"""

    output_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR

    return {
        "audio": output_dir / "audio" / f"{course_id}.wav",
        "transcript_txt": output_dir / "transcripts" / f"{course_id}.txt",
        "transcript_json": output_dir / "transcripts" / f"{course_id}.json",
        "cache": output_dir / "pipeline" / f"{course_id}.cache.json",
        "status": output_dir / "pipeline" / f"{course_id}.status.json",
    }


def _video_fingerprint(video_path):
    """视频指纹：路径、大小、修改时间，用于判断缓存是否仍匹配"""
    stat = Path(video_path).stat()

    return {
        "path": str(Path(video_path).resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _current_pipeline_config():
    """当前处理配置指纹，配置变化后旧缓存不再复用"""
    # 延迟导入，避免 Pipeline 导入时触发不必要的配置副作用
    from studylens.runtime_env import COMPUTE_TYPE, DEVICE, WHISPER_MODEL

    return {
        "whisper_model": WHISPER_MODEL,
        "device": DEVICE,
        "compute_type": COMPUTE_TYPE,
        "language": TRANSCRIPT_LANGUAGE,
        "pipeline_version": PIPELINE_VERSION,
    }


def _transcript_is_valid(json_path):
    """检查转录 JSON 是否存在且结构有效"""
    data = _read_json(json_path)

    return bool(data) and isinstance(data.get("segments"), list)


def _course_already_ingested(course_id):
    """只读检查课程是否已入库，检查后立即关闭连接"""
    client = connect_milvus()
    try:
        return course_exists(client, course_id)
    finally:
        client.close()


def _read_json(path):
    """读取 JSON，文件不存在或内容损坏时返回空字典"""
    path = Path(path)

    if not path.is_file():
        return {}

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _write_json(path, payload):
    """写入 JSON，自动创建父目录"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)


def _now():
    """当前时间字符串"""
    return datetime.now().isoformat(timespec="seconds")


def _new_status(course_id, video_path, status, stage):
    """创建处理状态记录"""
    return {
        "course_id": course_id,
        "video_path": str(video_path),
        "status": status,
        "stage": stage,
        "started_at": _now(),
        "updated_at": _now(),
        "error": None,
    }
