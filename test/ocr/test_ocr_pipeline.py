"""OCR 处理与缓存测试（离线，本地生成视频 + 假 OCR 客户端）"""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.ocr.client import OCRResult
from studylens.ocr.pipeline import run_video_ocr

FFMPEG = shutil.which("ffmpeg")


class FakeOCRClient:
    """按帧返回可控结果，并记录调用次数"""

    base_url = "http://fake-ocr"
    endpoint = "/ocr"
    style = "multipart"
    timeout = 5
    max_retries = 1

    def __init__(self, fail_ids=()):
        self.fail_ids = set(fail_ids)
        self.calls = []

    def recognize(self, image_path):
        name = Path(image_path).name
        self.calls.append(name)
        if any(frame_id in name for frame_id in self.fail_ids):
            return OCRResult(status="failed", error="timeout", attempts=2)
        return OCRResult(
            text=f"识别文本 {name}",
            blocks=[{"text": "识别文本", "score": 0.9, "box": None}],
            status="ok",
            attempts=1,
            elapsed_ms=12.0,
        )


@unittest.skipUnless(FFMPEG, "需要 FFmpeg")
class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.video = self.temp_dir / "sample.mp4"
        subprocess.run([
            "ffmpeg", "-v", "error",
            "-f", "lavfi",
            "-i", "testsrc=size=320x240:rate=1:duration=8",
            "-pix_fmt", "yuv420p",
            "-y", str(self.video),
        ], check=True, capture_output=True)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def run_once(self, client, **kwargs):
        return run_video_ocr(
            self.video,
            ocr_client=client,
            output_root=self.temp_dir / "cache",
            interval=3,
            max_frames=3,
            **kwargs,
        )

    def test_manifest_structure(self):
        manifest = self.run_once(FakeOCRClient())

        self.assertEqual(manifest["schema_version"], "1.0")
        self.assertEqual(manifest["sampling_interval"], 3)
        self.assertEqual(len(manifest["video_fingerprint"]), 16)
        self.assertTrue(manifest["frames"])

        frame = manifest["frames"][0]
        for key in ("frame_id", "timestamp", "image_path", "text",
                    "blocks", "status", "error"):
            self.assertIn(key, frame)

        self.assertEqual(manifest["stats"]["ocr_ok"], len(manifest["frames"]))

    def test_cache_hit_skips_ocr(self):
        first_client = FakeOCRClient()
        self.run_once(first_client)
        calls_after_first = len(first_client.calls)

        second_client = FakeOCRClient()
        manifest = self.run_once(second_client)

        self.assertEqual(len(second_client.calls), 0)
        self.assertEqual(
            manifest["stats"]["cache_hits"], len(manifest["frames"])
        )
        self.assertEqual(calls_after_first, len(manifest["frames"]))

    def test_cache_hit_keeps_cumulative_requests(self):
        first = self.run_once(FakeOCRClient())
        first_requests = len(first["frames"])
        self.assertEqual(first["cumulative"]["ocr_requests"], first_requests)

        second = self.run_once(FakeOCRClient())

        # 本次运行没有新请求，但累计统计不能被缓存命中覆盖
        self.assertEqual(second["stats"]["ocr_requests"], 0)
        self.assertEqual(second["cumulative"]["ocr_requests"], first_requests)
        self.assertEqual(second["cumulative"]["cache_hits"], len(second["frames"]))
        self.assertEqual(second["cumulative"]["runs"], 2)

    def test_config_change_invalidates_cache(self):
        self.run_once(FakeOCRClient())

        client = FakeOCRClient()
        manifest = run_video_ocr(
            self.video,
            ocr_client=client,
            output_root=self.temp_dir / "cache",
            interval=2,
            max_frames=3,
        )

        self.assertGreater(len(client.calls), 0)
        self.assertEqual(manifest["stats"]["cache_hits"], 0)

    def test_failed_frame_isolated_and_retried(self):
        failing = FakeOCRClient(fail_ids={"frame_0000"})
        first = self.run_once(failing)

        statuses = {frame["frame_id"]: frame["status"] for frame in first["frames"]}
        self.assertEqual(statuses["frame_0000"], "failed")
        self.assertTrue(any(value == "ok" for value in statuses.values()))
        self.assertEqual(first["stats"]["ocr_failed"], 1)

        retry_client = FakeOCRClient()
        second = self.run_once(retry_client)

        # 只重试失败帧，成功帧直接复用
        self.assertEqual(len(retry_client.calls), 1)
        self.assertIn("frame_0000", retry_client.calls[0])
        self.assertEqual(second["stats"]["ocr_failed"], 0)
        self.assertEqual(
            second["stats"]["cache_hits"], len(second["frames"]) - 1
        )

    def test_manifest_is_written_even_when_all_fail(self):
        manifest = self.run_once(FakeOCRClient(fail_ids={"frame_0"}))

        path = Path(manifest["manifest_path"])
        self.assertTrue(path.exists())
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(saved["schema_version"], "1.0")
        self.assertTrue(all(f["status"] == "failed" for f in saved["frames"]))

    def test_missing_video(self):
        with self.assertRaises(FileNotFoundError):
            run_video_ocr(
                self.temp_dir / "missing.mp4",
                ocr_client=FakeOCRClient(),
                output_root=self.temp_dir / "cache",
            )


if __name__ == "__main__":
    unittest.main()
