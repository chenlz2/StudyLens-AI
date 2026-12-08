"""
视频关键帧 + OCR 命令行入口

示例：
    python scripts/run_video_ocr.py --video data/input/JSONLoader.mp4 \
        --start 60 --end 150 --interval 7.5 --max-frames 20

未配置 OCR_SERVICE_URL 时会明确报错并退出，不会静默跳过识别。
"""
import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from studylens.ocr.client import OCRServiceNotConfigured  # noqa: E402
from studylens.ocr.pipeline import run_video_ocr  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=None)
    parser.add_argument("--interval", type=float, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    try:
        manifest = run_video_ocr(
            args.video,
            interval=args.interval,
            start=args.start,
            end=args.end,
            max_frames=args.max_frames,
            force=args.force,
            output_root=args.output_root,
        )
    except OCRServiceNotConfigured as exc:
        print(f"OCR 服务未就绪：{exc}")
        return 2
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"处理失败：{exc}")
        return 1

    stats = manifest["stats"]
    print("== 处理统计 ==")
    print(json.dumps(stats, ensure_ascii=False))

    for frame in manifest["frames"][:5]:
        text = (frame.get("text") or "").replace("\n", " / ")[:80]
        print(
            f"{frame['frame_id']} t={frame['timestamp']:.2f}s "
            f"status={frame['status']} text={text}"
        )

    print("manifest:", manifest.get("manifest_path"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
