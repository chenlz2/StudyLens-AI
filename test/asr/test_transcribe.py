import os

dll_dir = r"E:\tools\faster-whisper-libs-v2\cuBLAS.and.cuDNN_CUDA12_win_v2"

os.environ["PATH"] = dll_dir + os.pathsep + os.environ["PATH"]

dll_handle = os.add_dll_directory(dll_dir)

from studylens.paths import PROJECT_ROOT

os.environ["HF_HOME"] = "E:/models/huggingface"
from faster_whisper import WhisperModel

audio_path = PROJECT_ROOT / "data/output/audio/JSONLoader.wav"
output_path = PROJECT_ROOT / "data/output/transcripts/JSONLoader.txt"

if not audio_path.exists():
    raise FileNotFoundError(f"音频文件不存在：{audio_path}")

model = WhisperModel(
    "small",
    device="cuda",
    compute_type="float16",
)

# 执行语音识别
# segments   每段识别文字、开始时间和结束时间 info   整段音频的识别信息
segments, info = model.transcribe(
    str(audio_path),  # 告诉模型识别哪个音频文件。
    language="zh",
    beam_size=5,
)

# 5. 创建输出目录
output_path.parent.mkdir(parents=True, exist_ok=True)


# 6. 时间格式转换
def format_timestamp(seconds):
    seconds = int(seconds)
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    seconds = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


# 7.遍历识别结果并保存

segment_count = 0
# 上下文管理器
with open(output_path, "w", encoding="utf-8") as f:
    for segment in segments:
        text = segment.text.strip()
        start = format_timestamp(segment.start)
        end = format_timestamp(segment.end)
        line = f"[{start} - {end}] {text}"
        print(line)
        f.write(line + "\n")
        segment_count += 1

print("\n========== 识别完成 ==========")
print("识别语言：", info.language)
print("音频时长：", info.duration)
print("识别片段数：", segment_count)
print("输出文件：", output_path)
print("文件是否存在：", output_path.exists())
