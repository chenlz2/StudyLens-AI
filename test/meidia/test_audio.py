
from studylens.paths import PROJECT_ROOT
from studylens.media.audio import extract_audio

video_path = PROJECT_ROOT / "data/input/JSONLoader.mp4"
audio_path = PROJECT_ROOT / "data/output/audio/JSONLoader.wav"

result=extract_audio(video_path, audio_path)
print('输出路径',result)
print('音频是否存在',result.exists())
print('音频大小',result.stat().st_size,'字节')
