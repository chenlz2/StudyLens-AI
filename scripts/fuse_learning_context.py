"""
ASR + OCR 融合验收命令行入口（P4）

示例：
    python scripts/fuse_learning_context.py \
        --transcript data/output/transcripts/JSONLoader.json \
        --ocr-manifest data/ocr/<fingerprint>/<config>/ocr.json \
        --course-id jsonloader_real_001

只读取本地 ASR JSON 与 OCR manifest，不调用任何外部 API，
不写入 Milvus / MySQL；结果保存到 data/fusion/<course_id>/（已被忽略）。
"""
import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from studylens.paths import DATA_DIR  # noqa: E402
from studylens.rag.fusion import (  # noqa: E402
    build_chunks,
    build_learning_contexts,
    summarize_contexts,
)


def _dump(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--transcript", required=True)
    parser.add_argument("--ocr-manifest", default=None)
    parser.add_argument("--course-id", required=True)
    parser.add_argument("--output-root", default=str(DATA_DIR / "fusion"))
    parser.add_argument("--window-seconds", type=float, default=None)
    parser.add_argument("--gap-threshold", type=float, default=None)
    parser.add_argument("--min-confidence", type=float, default=None)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=50)
    args = parser.parse_args()

    contexts, meta = build_learning_contexts(
        args.course_id,
        args.transcript,
        ocr_manifest_path=args.ocr_manifest,
        window_seconds=args.window_seconds,
        gap_threshold=args.gap_threshold,
        ocr_min_confidence=args.min_confidence,
    )
    chunks = build_chunks(contexts, args.chunk_size, args.chunk_overlap)
    summary = summarize_contexts(contexts, meta["duration"])

    output_dir = os.path.join(args.output_root, args.course_id)
    _dump(os.path.join(output_dir, "learning_contexts.json"),
          [context.to_dict() for context in contexts])
    _dump(os.path.join(output_dir, "fusion_chunks.json"),
          [{"page_content": chunk.page_content, "metadata": chunk.metadata}
           for chunk in chunks])
    _dump(os.path.join(output_dir, "summary.json"), {"meta": meta, "summary": summary})

    print("== 融合统计 ==")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n== 数据来源 ==")
    print(json.dumps(meta, ensure_ascii=False, indent=2))

    fused = [c for c in contexts if c.speech_text and c.screen_text]
    print(f"\n== 融合窗口示例（共 {len(fused)} 个，展示前 3 个） ==")
    for context in fused[:3]:
        print("-" * 60)
        print(f"{context.window_id} [{context.start_time:.2f}s - {context.end_time:.2f}s] "
              f"segments={context.asr_segment_ids} frames={context.ocr_frame_ids}")
        print(f"语音: {context.speech_text[:120]}")
        print(f"画面: {context.screen_text[:200]}")

    print("\n== Document / Chunk ==")
    print(f"contexts={len(contexts)} chunks={len(chunks)}")
    print("output:", output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
