"""视频采样与去重测试（离线，使用本地生成的测试视频）"""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.media.frames import (
    SIGNATURE_SIZE,
    dhash64,
    extract_frames,
    hamming_distance,
    is_duplicate,
    mean_abs_diff,
    sample_timestamps,
    FrameSample,
)

FFMPEG = shutil.which("ffmpeg")


def make_sample(signature, frame_id="frame_0000"):
    return FrameSample(
        frame_id=frame_id,
        timestamp=0.0,
        image_path=None,
        signature=signature,
        dhash=dhash64(signature),
    )


def make_test_video(path, duration=8):
    subprocess.run([
        "ffmpeg", "-v", "error",
        "-f", "lavfi",
        "-i", f"testsrc=size=320x240:rate=1:duration={duration}",
        "-pix_fmt", "yuv420p",
        "-y", str(path),
    ], check=True, capture_output=True)


class TestSampleTimestamps(unittest.TestCase):
    def test_fixed_interval(self):
        self.assertEqual(sample_timestamps(20, 5), [0.0, 5.0, 10.0, 15.0])

    def test_start_and_end(self):
        self.assertEqual(sample_timestamps(20, 5, start=3, end=12), [3.0, 8.0])

    def test_max_frames(self):
        self.assertEqual(
            sample_timestamps(100, 5, max_frames=3),
            [0.0, 5.0, 10.0],
        )

    def test_invalid_inputs(self):
        self.assertEqual(sample_timestamps(0, 5), [])
        self.assertEqual(sample_timestamps(10, 0), [])
        self.assertEqual(sample_timestamps(10, 5, start=8, end=8), [])

    def test_end_beyond_duration(self):
        self.assertEqual(sample_timestamps(7, 5, end=99), [0.0, 5.0])


class TestDedupAlgorithm(unittest.TestCase):
    def setUp(self):
        self.base = bytes([128]) * (SIGNATURE_SIZE * SIGNATURE_SIZE)

    def test_identical_frames_are_duplicate(self):
        left = make_sample(self.base)
        right = make_sample(self.base, "frame_0001")

        self.assertEqual(hamming_distance(left.dhash, right.dhash), 0)
        self.assertEqual(mean_abs_diff(left.signature, right.signature), 0)
        self.assertTrue(is_duplicate(left, right))

    def test_local_visual_change_is_kept(self):
        """局部区域明显变化（约 6% 面积）不能被过度去重"""

        changed = bytearray(self.base)
        for row in range(20, 36):
            for col in range(20, 36):
                changed[row * SIGNATURE_SIZE + col] = 0

        left = make_sample(self.base)
        right = make_sample(bytes(changed), "frame_0001")

        self.assertGreater(mean_abs_diff(left.signature, right.signature), 6.0)
        self.assertFalse(is_duplicate(left, right))

    def test_different_scene_is_kept(self):
        other = bytes([255 if (i // 64) % 2 else 0
                       for i in range(SIGNATURE_SIZE * SIGNATURE_SIZE)])

        left = make_sample(self.base)
        right = make_sample(other, "frame_0001")

        self.assertFalse(is_duplicate(left, right))


@unittest.skipUnless(FFMPEG, "需要 FFmpeg")
class TestExtractFrames(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.video = self.temp_dir / "sample.mp4"
        make_test_video(self.video, duration=8)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_real_timestamps_are_preserved(self):
        result = extract_frames(
            self.video,
            self.temp_dir / "frames",
            interval=3,
            max_frames=3,
        )

        # 采样时间戳来自真实视频时间轴，而不是去重后的序号
        self.assertEqual(
            [sample.timestamp for sample in result.samples],
            [0.0, 3.0, 6.0],
        )
        self.assertEqual(result.stats["sampled"], 3)

        for frame in result.frames:
            self.assertTrue(frame.image_path.exists())
            self.assertGreater(frame.image_path.stat().st_size, 0)

    def test_duplicate_frames_are_skipped(self):
        # 1fps 静态色块视频，画面完全不变
        static_video = self.temp_dir / "static.mp4"
        subprocess.run([
            "ffmpeg", "-v", "error",
            "-f", "lavfi",
            "-i", "color=c=black:size=320x240:rate=1:duration=6",
            "-pix_fmt", "yuv420p",
            "-y", str(static_video),
        ], check=True, capture_output=True)

        result = extract_frames(
            static_video,
            self.temp_dir / "static_frames",
            interval=1,
            max_frames=5,
        )

        self.assertEqual(result.stats["duplicates"], 4)
        self.assertEqual(len(result.frames), 1)
        self.assertEqual(result.samples[1].duplicate_of, "frame_0000")

    def test_missing_video(self):
        with self.assertRaises(FileNotFoundError):
            extract_frames(self.temp_dir / "missing.mp4", self.temp_dir / "out")


if __name__ == "__main__":
    unittest.main()
