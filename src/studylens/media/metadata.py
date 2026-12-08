import subprocess
from pathlib import Path
import json


# import os
# print("当前工作目录：", os.getcwd())
# project_root=Path(__file__).resolve().parent.parent.parent.parent

def get_video_metadata(video_path: Path) -> dict:
    # FFprobe 获取信息
    # 判断执行是否成功
    # JSON 解析
    # 识别视频流和音频流
    # 提取元数据

    # project_root = Path(__file__).resolve().parents[3]
    # video_path=project_root/"data/input/JSONLoader.mp4"
    # print(video_path)
    cmd = [
        "ffprobe",
        "-v", "error",  # 不要打印普通日志，只显示错误日志
        "-show_format",  # 告诉我视频文件的整体信息
        "-show_streams",  # 告诉我视频流和音频流的信息
        "-of", "json",  # 以JSON格式输出
        str(video_path)
    ]  # ["ffprobe", "-version"]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )
    # 2. 增加 FFprobe 执行失败判断
    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    data = json.loads(result.stdout)
    # print(type(data)) 字典
    video_stream = None
    audio_stream = None

    # 遍历所有流，找到视频流和音频流
    for stream in data["streams"]:
        if stream.get("codec_type") == "video":
            video_stream = stream

        elif stream.get("codec_type") == "audio":
            audio_stream = stream

    # print(video_stream)
    # print(audio_stream)

    # 判断是否存在视频流
    if video_stream is None:
        raise ValueError("该文件不存在视频流")

    # 确认存在视频流后，再获取属性
    width = video_stream["width"]
    height = video_stream["height"]
    # 获取视频时长
    duration = float(data["format"]["duration"])
    # 文件大小
    size = int(data["format"]["size"])
    # 判断是否存在音频流
    has_audio = audio_stream is not None

    if has_audio:
        audio_sample_rate = int(audio_stream["sample_rate"])
        audio_channels = audio_stream["channels"]
    else:
        audio_sample_rate = None
        audio_channels = None

    # print("视频宽度:",width)
    # print("视频高度:",height)
    # print("音频采样率:",audio_sample_rate)
    # print("音频声道数:",audio_channels)

    # print("正常输出:",result.stdout)
    # print("错误输出:",result.stderr)
    # print("退出状态码:",result.returncode)

    # 构建metadata字典
    metadata = {
        "duration": duration,
        "width": width,
        "height": height,
        "size": size,
        "has_audio": has_audio,
        "audio_sample_rate": audio_sample_rate,
        "audio_channels": audio_channels
    }

    return metadata
