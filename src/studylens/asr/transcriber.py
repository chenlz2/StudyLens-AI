
import json
from pathlib import Path

from studylens.asr.model_manager import get_whisper_model


def format_timestamp(seconds):
    seconds = int(seconds)
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    seconds = seconds % 60

    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def transcribe_audio(audio_path, output_path):

    audio_path = Path(audio_path)
    output_path = Path(output_path)

    if not audio_path.exists():
        raise FileNotFoundError(f"音频文件不存在：{audio_path}")

    # 获取 Whisper 模型
    model = get_whisper_model()

    # 执行语音识别
    segments, info = model.transcribe(
        str(audio_path),
        language="zh",
        beam_size=5,
    )

    # 创建输出目录
    output_path.parent.mkdir(parents=True, exist_ok=True)

    json_path = output_path.with_suffix(".json")

    # 创建空列表，保存结构化片段
    segment_list = []

    # 遍历一次 segments
    with open(output_path, "w", encoding="utf-8") as f:

        for index, segment in enumerate(segments):

            text = segment.text.strip()

            start = format_timestamp(segment.start)
            end = format_timestamp(segment.end)

            line = f"[{start} - {end}] {text}"

            # 保存 TXT
            f.write(line + "\n")

            # 保存当前片段的数据
            segment_list.append({
                "id": index,
                "start": segment.start,
                "end": segment.end,
                "text": text,
            })

    # 组织 JSON 数据（循环结束后执行）
    transcription_data = {
        "video_name": audio_path.stem,
        "language": info.language,
        "duration": info.duration,
        "segment_count": len(segment_list),
        "segments": segment_list,
    }

    # 一次性写入 JSON
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            transcription_data,
            f,
            ensure_ascii=False,
            indent=4,
        )

    # 返回结果
    return {
        "language": info.language,
        "duration": info.duration,
        "segment_count": len(segment_list),
        "output_path": output_path,
        "json_path": json_path,
        "segments": segment_list,
    }
