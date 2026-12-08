"""
视频关键帧采样与相似画面去重

职责：
- 按固定间隔用 FFmpeg 抽取画面，保留真实视频时间戳；
- 用轻量、可解释的方式判断画面重复，避免整段 PPT/代码静止时重复 OCR。

为什么不引入 Pillow：
当前环境未安装 Pillow，而 FFmpeg 可以直接输出 64x64 灰度原始像素。
去重只需要像素级统计，用标准库即可完成，避免为此新增依赖。

去重规则（两个条件同时满足才判定重复）：
1. 8x8 dHash 汉明距离 <= hash_threshold（结构相似）；
2. 64x64 灰度平均绝对差 <= mad_threshold（整体差异小）。
同时使用两个条件，是为了避免编程课程中"局部代码改动"被过度去重。
"""
import hashlib
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from studylens.media.metadata import get_video_metadata

# 去重使用的灰度图尺寸，64x64 足以判断结构，又不至于放大噪声
SIGNATURE_SIZE = 64


@dataclass
class FrameSample:
    """单个采样画面及其去重信息"""

    frame_id: str
    timestamp: float
    image_path: Path | None
    signature: bytes
    dhash: int
    duplicate_of: str | None = None
    is_duplicate: bool = False


@dataclass
class SamplingResult:
    """采样结果：保留帧 + 全部采样记录 + 统计"""

    frames: list[FrameSample] = field(default_factory=list)
    samples: list[FrameSample] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    video: dict = field(default_factory=dict)


def _run_ffmpeg(args, timeout=120):
    """执行 ffmpeg/ffprobe 并返回 stdout bytes，异常统一转为 RuntimeError"""

    try:
        completed = subprocess.run(
            args,
            capture_output=True,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("未找到 FFmpeg，请确认已安装并加入 PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"FFmpeg 执行超时：{args[-1]}") from exc

    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="ignore")[:400]
        raise RuntimeError(f"FFmpeg 执行失败：{detail}")

    return completed.stdout


def sample_timestamps(duration, interval, start=0.0, end=None, max_frames=20):
    """
    计算采样时间点。

    - timestamp 始终是视频内的真实秒数，而不是图片序号推算值；
    - end 为空表示到视频结尾；
    - 起点晚于终点、时长为 0 等情况返回空列表。
    """

    if duration <= 0 or interval <= 0 or max_frames <= 0:
        return []

    begin = max(0.0, float(start or 0.0))
    stop = duration if end is None else min(float(end), duration)

    if begin >= stop:
        return []

    timestamps = []
    current = begin
    # 允许 50ms 误差，避免浮点累积导致最后一帧丢失
    while current <= stop - 0.05 and len(timestamps) < max_frames:
        timestamps.append(round(current, 3))
        current += interval

    return timestamps


def extract_gray(video_path: Path, timestamp: float, size=SIGNATURE_SIZE):
    """抽取指定时间点的灰度原始像素，用于去重"""

    data = _run_ffmpeg([
        "ffmpeg",
        "-v", "error",
        "-ss", f"{timestamp:.3f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-vf", f"scale={size}:{size}",
        "-pix_fmt", "gray",
        "-f", "rawvideo",
        "pipe:1",
    ])

    expected = size * size
    if len(data) < expected:
        raise RuntimeError(
            f"抽取画面失败：时间点 {timestamp}s 只得到 {len(data)} 字节"
        )

    return data[:expected]


def dhash64(signature: bytes, size=SIGNATURE_SIZE):
    """把灰度图转成 64 位 dHash（8x8 网格，横向相邻比较）"""

    cell = size // 8
    values = []
    for row in range(8):
        for col in range(8):
            total = 0
            for y in range(row * cell, (row + 1) * cell):
                offset = y * size
                total += sum(signature[offset + col * cell: offset + (col + 1) * cell])
            values.append(total / (cell * cell))

    bits = 0
    for row in range(8):
        for col in range(7):
            left = values[row * 8 + col]
            right = values[row * 8 + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)

    return bits


def hamming_distance(left: int, right: int):
    """两个 64 位哈希的汉明距离"""

    return bin(left ^ right).count("1")


def mean_abs_diff(left: bytes, right: bytes):
    """两张灰度图的平均绝对差（0-255）"""

    if len(left) != len(right):
        return 255.0
    if not left:
        return 255.0
    return sum(abs(a - b) for a, b in zip(left, right)) / len(left)


def is_duplicate(left: FrameSample, right: FrameSample,
                 mad_threshold=6.0, hash_threshold=6):
    """同时满足结构相似与整体差异小，才判定为重复"""

    if hamming_distance(left.dhash, right.dhash) > hash_threshold:
        return False
    return mean_abs_diff(left.signature, right.signature) <= mad_threshold


def save_frame_image(video_path: Path, timestamp: float, image_path: Path):
    """保存该时间点的清晰画面（JPEG），供 OCR 使用"""

    image_path.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg([
        "ffmpeg",
        "-v", "error",
        "-ss", f"{timestamp:.3f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-q:v", "2",
        "-y",
        str(image_path),
    ])


def video_fingerprint(video_path: Path, sample_bytes=1024 * 1024):
    """
    视频指纹：文件大小 + 首 1MB 内容的 sha1。

    只取头部而不是整文件哈希，兼顾"能识别视频变化"与"长视频不慢"。
    """

    digest = hashlib.sha1()
    stat = video_path.stat()
    digest.update(str(stat.st_size).encode())
    with open(video_path, "rb") as handle:
        digest.update(handle.read(sample_bytes))
    return digest.hexdigest()[:16]


def extract_frames(
    video_path,
    output_dir,
    interval=5.0,
    start=0.0,
    end=None,
    max_frames=20,
    mad_threshold=6.0,
    hash_threshold=6,
):
    """
    采样 + 去重，返回 SamplingResult。

    重复帧不会写图片文件，但仍保留采样记录（duplicate_of 指向首帧），
    便于解释"为什么这一帧没有被 OCR"。
    """

    video = Path(video_path)
    if not video.exists() or not video.is_file():
        raise FileNotFoundError(f"视频不存在：{video}")
    if video.stat().st_size == 0:
        raise ValueError(f"视频为空文件：{video}")

    metadata = get_video_metadata(video)
    duration = float(metadata["duration"])
    timestamps = sample_timestamps(duration, interval, start, end, max_frames)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result = SamplingResult(video={
        "path": str(video),
        "duration": duration,
        "width": metadata["width"],
        "height": metadata["height"],
    })

    kept: list[FrameSample] = []

    for index, timestamp in enumerate(timestamps):
        frame_id = f"frame_{index:04d}"
        signature = extract_gray(video, timestamp)
        sample = FrameSample(
            frame_id=frame_id,
            timestamp=timestamp,
            image_path=None,
            signature=signature,
            dhash=dhash64(signature),
        )

        duplicate_of = None
        for previous in kept:
            if is_duplicate(previous, sample, mad_threshold, hash_threshold):
                duplicate_of = previous.frame_id
                break

        if duplicate_of is not None:
            sample.duplicate_of = duplicate_of
            sample.is_duplicate = True
            result.samples.append(sample)
            continue

        image_path = output_dir / f"{frame_id}_{timestamp:.2f}s.jpg"
        save_frame_image(video, timestamp, image_path)
        sample.image_path = image_path
        kept.append(sample)
        result.samples.append(sample)

    result.frames = kept
    result.stats = {
        "sampled": len(timestamps),
        "kept": len(kept),
        "duplicates": len(timestamps) - len(kept),
    }

    return result
