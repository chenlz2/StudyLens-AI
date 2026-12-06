"""
视频上传的安全存储辅助

- 文件名与 course_id 均由服务端生成，不信任客户端路径
- 分块写入（UploadFile 底层为 SpooledTemporaryFile，大文件自动落磁盘）
- 校验失败/数据库失败时清理本次产生的目录，清理失败会记录日志
"""
import logging
import os
import re
import shutil
import uuid
from pathlib import Path

from fastapi import HTTPException

from studylens.paths import PROJECT_ROOT

logger = logging.getLogger(__name__)

# 新增上传视频与已有课程视频的授权根目录（测试可替换为临时目录）
UPLOAD_ROOT = PROJECT_ROOT / "data" / "uploads"
VIDEO_INPUT_ROOT = PROJECT_ROOT / "data" / "input"

# 每次读取 1 MiB，避免一次性把整个视频读入内存
CHUNK_SIZE = 1024 * 1024

DEFAULT_MAX_UPLOAD_MB = 500


def max_upload_bytes():
    """上传大小上限，可通过 UPLOAD_MAX_MB 配置，默认 500 MiB"""
    return int(os.getenv("UPLOAD_MAX_MB", str(DEFAULT_MAX_UPLOAD_MB))) * 1024 * 1024


def new_course_id():
    """服务端生成唯一课程 ID，字符集符合 build_course_filter 白名单"""
    return f"c{uuid.uuid4().hex[:16]}"


def safe_display_name(raw_filename, course_id):
    """从原始文件名提取展示用课程名，去掉路径与控制字符"""
    base = (raw_filename or "").replace("\\", "/").split("/")[-1]
    stem = Path(base).stem
    stem = re.sub(r"[\x00-\x1f\x7f]+", "", stem).strip()
    return stem[:120] or course_id


def cleanup_course_dir(course_dir):
    """失败补偿：删除本次上传目录；失败时记录日志，保留现场便于人工清理"""
    try:
        shutil.rmtree(course_dir, ignore_errors=False)
        return True
    except FileNotFoundError:
        return True
    except OSError:
        logger.warning("上传目录自动清理失败，请人工检查：%s", course_dir)
        return False


def save_upload_file(upload_file, course_id):
    """
    校验扩展名并分块保存上传视频。

    返回 (课程目录, 视频路径, 字节数)；
    空文件、超限、格式不支持时抛出 HTTPException 并清理临时文件。
    """
    # 延迟导入，避免 API 启动时加载 Pipeline 的 ASR 依赖
    from studylens.pipeline import SUPPORTED_VIDEO_SUFFIXES

    suffix = Path(upload_file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_VIDEO_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的视频格式：{suffix or '未知扩展名'}",
        )

    course_dir = UPLOAD_ROOT / course_id
    course_dir.mkdir(parents=True, exist_ok=True)
    # 服务端生成文件名，独占目录 + xb 模式防止覆盖已有文件
    target = course_dir / f"{course_id}{suffix}"

    limit = max_upload_bytes()
    size = 0
    try:
        with open(target, "xb") as out:
            while True:
                chunk = upload_file.file.read(CHUNK_SIZE)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit:
                    raise HTTPException(
                        status_code=413,
                        detail=f"视频超过大小上限（{limit // 1024 // 1024} MiB）",
                    )
                out.write(chunk)
    except Exception:
        cleanup_course_dir(course_dir)
        raise

    if size == 0:
        cleanup_course_dir(course_dir)
        raise HTTPException(status_code=400, detail="上传文件为空")

    return course_dir, target, size


def resolve_authorized_video(video_path):
    """
    视频播放授权：只允许访问 data/input 与 data/uploads 内的真实文件。

    resolve 后做前缀判断，防止路径穿越与任意文件读取。
    """
    path = Path(video_path).resolve()

    for root in (VIDEO_INPUT_ROOT, UPLOAD_ROOT):
        root = Path(root).resolve()
        if path.is_relative_to(root):
            if not path.is_file():
                raise HTTPException(status_code=404, detail="视频文件不存在")
            return path

    raise HTTPException(status_code=403, detail="无权访问该视频路径")
