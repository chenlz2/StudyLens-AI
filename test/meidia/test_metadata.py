from studylens.media.medata import get_video_metadata
from pathlib import Path
from studylens.paths import INPUT_DIR

# 调用函数测试
project_root = INPUT_DIR

video_path = project_root / "JSONLoader.mp4"

metadata = get_video_metadata(video_path)

print(metadata)
print("视频时长：", metadata["duration"])
print("视频分辨率：", metadata["width"], "x", metadata["height"])
print("是否有音频：", metadata["has_audio"])
print("视频是否存在：", video_path.exists())
