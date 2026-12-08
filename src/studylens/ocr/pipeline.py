"""
视频画面 OCR 处理与持久化

流程：采样 → 去重 → 逐帧 OCR → 写入 JSON → 本地缓存复用。

缓存设计：
data/ocr/<video_fingerprint>/<config_hash>/
    frame_0000_0.00s.jpg
    ocr.json

- video_fingerprint 覆盖视频内容变化；
- config_hash 覆盖采样/去重/OCR 配置变化；
- 任一变化都会落到新目录，不会误用旧结果；
- 相同配置重复运行时复用 status=ok/empty 的画面，仅重试失败画面。
"""
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from studylens.media.frames import (
    extract_frames,
    save_frame_image,
    video_fingerprint,
)
from studylens.ocr.client import OCRClient
from studylens.paths import DATA_DIR
from studylens.settings import current_settings

SCHEMA_VERSION = "1.0"
OCR_ROOT = DATA_DIR / "ocr"


def _config_payload(interval, start, end, max_frames,
                    mad_threshold, hash_threshold, ocr_config):
    return {
        "interval": interval,
        "start": start,
        "end": end,
        "max_frames": max_frames,
        "mad_threshold": mad_threshold,
        "hash_threshold": hash_threshold,
        "ocr": ocr_config,
    }


def config_fingerprint(config):
    """配置指纹：任一参数变化都会重新采样与识别"""

    raw = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _atomic_write(path, payload):
    """先写临时文件再替换，避免中断留下半个 JSON"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    temp.replace(path)


def _load_manifest(path):
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return None


def _ocr_config(client):
    return {
        "url": client.base_url,
        "endpoint": client.endpoint,
        "style": client.style,
        "timeout": client.timeout,
        "max_retries": client.max_retries,
    }


def run_video_ocr(
    video_path,
    interval=None,
    start=0.0,
    end=None,
    max_frames=None,
    mad_threshold=None,
    hash_threshold=None,
    ocr_client=None,
    force=False,
    output_root=None,
    progress=None,
):
    """
    执行"采样 → 去重 → OCR → 缓存"，返回 manifest dict。

    单帧失败只记录 status=failed，不会丢弃已完成结果；
    再次运行时会自动只重试失败帧。
    """

    settings = current_settings()
    interval = settings.frame_sample_interval if interval is None else interval
    max_frames = settings.frame_max_count if max_frames is None else max_frames
    mad_threshold = (settings.frame_dedup_threshold
                     if mad_threshold is None else mad_threshold)
    hash_threshold = (settings.frame_dedup_hash_threshold
                      if hash_threshold is None else hash_threshold)

    video = Path(video_path)
    client = ocr_client or OCRClient()

    config = _config_payload(
        interval, start, end, max_frames,
        mad_threshold, hash_threshold, _ocr_config(client),
    )

    fingerprint = video_fingerprint(video)
    config_hash = config_fingerprint(config)
    root = Path(output_root) if output_root else OCR_ROOT
    cache_dir = root / fingerprint / config_hash
    manifest_path = cache_dir / "ocr.json"

    started = time.perf_counter()
    stats = {
        "sampled": 0,
        "kept": 0,
        "duplicates": 0,
        "ocr_requests": 0,
        "ocr_ok": 0,
        "ocr_failed": 0,
        "cache_hits": 0,
        "elapsed_ms": 0.0,
    }

    manifest = None if force else _load_manifest(manifest_path)

    if manifest is None:
        sampled = extract_frames(
            video,
            cache_dir,
            interval=interval,
            start=start,
            end=end,
            max_frames=max_frames,
            mad_threshold=mad_threshold,
            hash_threshold=hash_threshold,
        )
        stats["sampled"] = sampled.stats["sampled"]
        stats["kept"] = sampled.stats["kept"]
        stats["duplicates"] = sampled.stats["duplicates"]

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "source": str(video.resolve()),
            "video_fingerprint": fingerprint,
            "sampling_interval": interval,
            "config": config,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "frames": [
                {
                    "frame_id": frame.frame_id,
                    "timestamp": frame.timestamp,
                    "image_path": frame.image_path.name,
                    "text": "",
                    "blocks": [],
                    "status": "pending",
                    "error": None,
                    "attempts": 0,
                    "ocr_ms": 0.0,
                }
                for frame in sampled.frames
            ],
            "stats": stats,
        }
    else:
        stats["sampled"] = manifest.get("stats", {}).get("sampled", 0)
        stats["kept"] = manifest.get("stats", {}).get("kept", 0)
        stats["duplicates"] = manifest.get("stats", {}).get("duplicates", 0)

    # stats 只描述本次运行；cumulative 记录跨运行累计，避免缓存命中把历史请求数清零
    cumulative = _load_cumulative(manifest)

    for frame in manifest["frames"]:
        if frame["status"] in ("ok", "empty") and not force:
            stats["cache_hits"] += 1
            cumulative["cache_hits"] += 1
            continue

        image_path = cache_dir / frame["image_path"]
        if not image_path.exists():
            # 缓存目录被清理时，按真实时间戳重新取图
            save_frame_image(video, frame["timestamp"], image_path)

        if progress is not None:
            progress(frame, len(manifest["frames"]))

        result = client.recognize(image_path)
        stats["ocr_requests"] += 1
        cumulative["ocr_requests"] += 1
        frame.update({
            "text": result.text,
            "blocks": result.blocks,
            "status": result.status,
            "error": result.error,
            "attempts": result.attempts,
            "ocr_ms": result.elapsed_ms,
        })

        if result.status in ("ok", "empty"):
            stats["ocr_ok"] += 1
            cumulative["ocr_ok"] += 1
        else:
            stats["ocr_failed"] += 1
            cumulative["ocr_failed"] += 1

        # 每帧落盘，避免中途失败丢已完成结果
        stats["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
        manifest["stats"] = stats
        manifest["cumulative"] = cumulative
        _atomic_write(manifest_path, manifest)

    stats["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
    cumulative["runs"] += 1
    cumulative["updated_at"] = datetime.now(timezone.utc).isoformat()
    manifest["stats"] = stats
    manifest["cumulative"] = cumulative
    _atomic_write(manifest_path, manifest)
    manifest["manifest_path"] = str(manifest_path)

    return manifest


def _initial_cumulative():
    """累计统计初始值（跨运行保留）"""
    return {
        "ocr_requests": 0,
        "ocr_ok": 0,
        "ocr_failed": 0,
        "cache_hits": 0,
        "runs": 0,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": None,
    }


def _load_cumulative(manifest):
    """
    读取累计统计。

    旧 manifest 没有 cumulative 字段时，用其 stats 兜底近似历史累计，
    保证升级前的识别记录不被清零。
    """
    existing = manifest.get("cumulative")
    if isinstance(existing, dict):
        return dict(existing)

    cumulative = _initial_cumulative()
    stats = manifest.get("stats") or {}
    for key in ("ocr_requests", "ocr_ok", "ocr_failed", "cache_hits"):
        cumulative[key] = int(stats.get(key) or 0)
    cumulative["created_at"] = manifest.get("created_at") or cumulative["created_at"]
    cumulative["seeded_from_stats"] = True
    return cumulative
