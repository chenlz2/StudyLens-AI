import subprocess
from pathlib import Path


def extract_audio(video_path, audio_path):
    # 1将路径转换为path对象
    video_path = Path(video_path)
    audio_path = Path(audio_path)
    # 2判断视频是否存在
    if not video_path.exists():
        raise FileNotFoundError(f"视频文件不存在：{video_path}")
    # 3创建输出目录
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    # 4构建ffmmpeg命令
    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(video_path),
        "-vn",
        "-acodec", "pcm_s16le",
        str(audio_path)
    ]
    # 5执行ffmmpeg命令
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )
    # 6判断ffmmpeg命令是否执行成功
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    return audio_path
