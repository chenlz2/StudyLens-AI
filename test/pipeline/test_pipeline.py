"""
Pipeline 自动化测试

说明：
- 全部使用 unittest + Mock，不会执行 ffprobe/ffmpeg/真实转录，
  不会调用 Embedding/LLM API，也不会读写真实 Milvus。
- 默认执行单元测试；加 --manual [视频路径] 执行真实处理流程。
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# 把项目 src 目录加入模块搜索路径，保证直接运行也能导入 studylens
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.pipeline import (
    generate_course_id,
    process_directory,
    process_video,
)


class PipelineTestBase(unittest.TestCase):
    """准备临时视频与输出目录"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

        self.video_dir = self.root / "videos"
        self.video_dir.mkdir()

        self.video = self.video_dir / "lesson-one.mp4"
        self.video.write_bytes(b"fake-video")

        self.output_dir = self.root / "output"

    def tearDown(self):
        self._tmp.cleanup()

    def fake_metadata(self):
        return {
            "duration": 10.0,
            "width": 1280,
            "height": 720,
            "size": self.video.stat().st_size,
            "has_audio": True,
            "audio_sample_rate": 16000,
            "audio_channels": 1,
        }

    def make_extract(self):
        """模拟音频提取：真实创建音频文件，便于缓存复用判断"""
        def fake_extract(video_path, audio_path):
            audio_path = Path(audio_path)
            audio_path.parent.mkdir(parents=True, exist_ok=True)
            audio_path.write_bytes(b"fake-audio")
            return audio_path

        return fake_extract

    def make_transcribe(self):
        """模拟转录：真实创建 TXT 与 JSON 文件"""
        def fake_transcribe(audio_path, output_path):
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text("fake transcript", encoding="utf-8")

            json_path = output_path.with_suffix(".json")
            json_path.write_text(
                json.dumps(
                    {
                        "segments": [
                            {"id": 0, "start": 0.0, "end": 1.0, "text": "hello"}
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            return {
                "language": "zh",
                "duration": 1.0,
                "segment_count": 1,
                "output_path": output_path,
                "json_path": json_path,
            }

        return fake_transcribe


class TestGenerateCourseId(unittest.TestCase):
    """课程 ID 稳定性与冲突避免"""

    def test_same_file_same_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "Lesson One.mp4"
            video.write_bytes(b"x")

            self.assertEqual(
                generate_course_id(video),
                generate_course_id(video),
            )

    def test_same_name_different_dirs_get_different_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "a" / "lesson.mp4"
            second = Path(tmp) / "b" / "lesson.mp4"
            first.parent.mkdir()
            second.parent.mkdir()
            first.write_bytes(b"x")
            second.write_bytes(b"x")

            self.assertNotEqual(
                generate_course_id(first),
                generate_course_id(second),
            )


class TestProcessVideoSuccess(PipelineTestBase):
    """完整成功流程"""

    @patch("studylens.pipeline._course_already_ingested", return_value=False)
    @patch("studylens.pipeline.ingest_course")
    @patch("studylens.pipeline.transcribe_audio")
    @patch("studylens.pipeline.extract_audio")
    @patch("studylens.pipeline.get_video_metadata")
    def test_success(
        self,
        mock_metadata,
        mock_extract,
        mock_transcribe,
        mock_ingest,
        mock_exists,
    ):
        mock_metadata.return_value = self.fake_metadata()
        mock_extract.side_effect = self.make_extract()
        mock_transcribe.side_effect = self.make_transcribe()
        mock_ingest.return_value = {
            "document_count": 2,
            "chunk_count": 3,
            "inserted_count": 3,
        }

        result = process_video(self.video, output_dir=self.output_dir)

        expected_id = generate_course_id(self.video)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["course_id"], expected_id)
        self.assertEqual(result["document_count"], 2)
        self.assertEqual(result["chunk_count"], 3)
        self.assertEqual(result["inserted_count"], 3)

        # 各阶段耗时都已记录
        for stage in ["metadata", "audio", "transcribe", "ingest"]:
            self.assertIn(stage, result["stage_durations"])

        # 输出文件真实存在
        for key in ["audio_path", "transcript_path", "transcript_json_path"]:
            self.assertTrue(Path(result[key]).is_file(), key)

        # 状态与缓存文件已保存
        cache_path = self.output_dir / "pipeline" / f"{expected_id}.cache.json"
        status_path = self.output_dir / "pipeline" / f"{expected_id}.status.json"
        self.assertTrue(cache_path.is_file())
        self.assertTrue(status_path.is_file())

        # 入库时使用真实转录 JSON 和稳定课程 ID
        ingest_args = mock_ingest.call_args.args
        self.assertEqual(ingest_args[0], Path(result["transcript_json_path"]))
        self.assertEqual(ingest_args[1], expected_id)


class TestProcessVideoDuplicate(PipelineTestBase):
    """课程已存在时跳过，不重复转录和入库"""

    @patch("studylens.pipeline._course_already_ingested", return_value=True)
    @patch("studylens.pipeline.ingest_course")
    @patch("studylens.pipeline.transcribe_audio")
    @patch("studylens.pipeline.extract_audio")
    @patch("studylens.pipeline.get_video_metadata")
    def test_skipped_existing(
        self,
        mock_metadata,
        mock_extract,
        mock_transcribe,
        mock_ingest,
        mock_exists,
    ):
        result = process_video(self.video, output_dir=self.output_dir)

        self.assertEqual(result["status"], "skipped_existing")
        self.assertEqual(result["stage"], "check_existing")

        mock_metadata.assert_not_called()
        mock_extract.assert_not_called()
        mock_transcribe.assert_not_called()
        mock_ingest.assert_not_called()


class TestProcessVideoFailure(PipelineTestBase):
    """阶段失败记录状态与错误信息"""

    @patch("studylens.pipeline._course_already_ingested", return_value=False)
    @patch("studylens.pipeline.ingest_course")
    @patch("studylens.pipeline.transcribe_audio")
    @patch("studylens.pipeline.extract_audio")
    @patch("studylens.pipeline.get_video_metadata")
    def test_audio_stage_failure(
        self,
        mock_metadata,
        mock_extract,
        mock_transcribe,
        mock_ingest,
        mock_exists,
    ):
        mock_metadata.return_value = self.fake_metadata()
        mock_extract.side_effect = RuntimeError("ffmpeg 失败")

        result = process_video(self.video, output_dir=self.output_dir)

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["stage"], "audio")
        self.assertIn("ffmpeg 失败", result["error"])

        mock_transcribe.assert_not_called()
        mock_ingest.assert_not_called()

        # 失败信息已写入状态文件
        status_path = (
            self.output_dir
            / "pipeline"
            / f"{generate_course_id(self.video)}.status.json"
        )
        self.assertTrue(status_path.is_file())

        status = json.loads(status_path.read_text(encoding="utf-8"))
        self.assertEqual(status["status"], "failed")
        self.assertIn("ffmpeg 失败", status["error"])

    @patch("studylens.pipeline._course_already_ingested", return_value=False)
    @patch("studylens.pipeline.ingest_course")
    @patch("studylens.pipeline.transcribe_audio")
    @patch("studylens.pipeline.extract_audio")
    @patch("studylens.pipeline.get_video_metadata")
    def test_invalid_video_returns_failed(
        self,
        mock_metadata,
        mock_extract,
        mock_transcribe,
        mock_ingest,
        mock_exists,
    ):
        missing = self.video_dir / "missing.mp4"

        result = process_video(missing, output_dir=self.output_dir)

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["stage"], "validate")
        self.assertIn("视频文件不存在", result["error"])


class TestProcessVideoCache(PipelineTestBase):
    """缓存复用与失效"""

    @patch("studylens.pipeline._course_already_ingested", return_value=False)
    @patch("studylens.pipeline.ingest_course")
    @patch("studylens.pipeline.transcribe_audio")
    @patch("studylens.pipeline.extract_audio")
    @patch("studylens.pipeline.get_video_metadata")
    def test_valid_cache_is_reused(
        self,
        mock_metadata,
        mock_extract,
        mock_transcribe,
        mock_ingest,
        mock_exists,
    ):
        mock_metadata.return_value = self.fake_metadata()
        mock_extract.side_effect = self.make_extract()
        mock_transcribe.side_effect = self.make_transcribe()
        mock_ingest.return_value = {
            "document_count": 1,
            "chunk_count": 1,
            "inserted_count": 1,
        }

        # 第一次：正常生成音频和转录缓存
        process_video(self.video, output_dir=self.output_dir)

        # 第二次：视频与配置未变化，应复用缓存
        second = process_video(self.video, output_dir=self.output_dir)

        self.assertEqual(second["status"], "completed")
        self.assertTrue(second["reused_audio"])
        self.assertTrue(second["reused_transcript"])

        # 音频和转录阶段不再重新执行
        self.assertEqual(mock_extract.call_count, 1)
        self.assertEqual(mock_transcribe.call_count, 1)

    @patch("studylens.pipeline._course_already_ingested", return_value=False)
    @patch("studylens.pipeline.ingest_course")
    @patch("studylens.pipeline.transcribe_audio")
    @patch("studylens.pipeline.extract_audio")
    @patch("studylens.pipeline.get_video_metadata")
    def test_cache_invalid_after_video_changed(
        self,
        mock_metadata,
        mock_extract,
        mock_transcribe,
        mock_ingest,
        mock_exists,
    ):
        mock_metadata.return_value = self.fake_metadata()
        mock_extract.side_effect = self.make_extract()
        mock_transcribe.side_effect = self.make_transcribe()
        mock_ingest.return_value = {
            "document_count": 1,
            "chunk_count": 1,
            "inserted_count": 1,
        }

        process_video(self.video, output_dir=self.output_dir)

        # 修改视频内容，使缓存指纹失效
        self.video.write_bytes(b"a much longer different video content")

        second = process_video(self.video, output_dir=self.output_dir)

        self.assertFalse(second["reused_audio"])
        self.assertFalse(second["reused_transcript"])
        self.assertEqual(mock_extract.call_count, 2)
        self.assertEqual(mock_transcribe.call_count, 2)


class TestProcessVideoDryRun(PipelineTestBase):
    """dry-run 只展示计划"""

    @patch("studylens.pipeline._course_already_ingested")
    @patch("studylens.pipeline.ingest_course")
    @patch("studylens.pipeline.transcribe_audio")
    @patch("studylens.pipeline.extract_audio")
    @patch("studylens.pipeline.get_video_metadata")
    def test_dry_run_calls_nothing(
        self,
        mock_metadata,
        mock_extract,
        mock_transcribe,
        mock_ingest,
        mock_exists,
    ):
        result = process_video(
            self.video,
            output_dir=self.output_dir,
            dry_run=True,
        )

        self.assertEqual(result["status"], "dry_run")
        self.assertEqual(result["stage"], "plan")
        self.assertEqual(result["course_id"], generate_course_id(self.video))
        self.assertIsNotNone(result["audio_path"])
        self.assertIsNotNone(result["transcript_path"])

        # 不调用 ffprobe/ffmpeg/转录/入库/数据库查重
        mock_metadata.assert_not_called()
        mock_extract.assert_not_called()
        mock_transcribe.assert_not_called()
        mock_ingest.assert_not_called()
        mock_exists.assert_not_called()


class TestProcessVideoPartial(PipelineTestBase):
    """部分入库明确报告"""

    @patch("studylens.pipeline._course_already_ingested", return_value=False)
    @patch("studylens.pipeline.ingest_course")
    @patch("studylens.pipeline.transcribe_audio")
    @patch("studylens.pipeline.extract_audio")
    @patch("studylens.pipeline.get_video_metadata")
    def test_partial_insert_reported(
        self,
        mock_metadata,
        mock_extract,
        mock_transcribe,
        mock_ingest,
        mock_exists,
    ):
        mock_metadata.return_value = self.fake_metadata()
        mock_extract.side_effect = self.make_extract()
        mock_transcribe.side_effect = self.make_transcribe()
        mock_ingest.return_value = {
            "document_count": 2,
            "chunk_count": 3,
            "inserted_count": 2,
        }

        result = process_video(self.video, output_dir=self.output_dir)

        self.assertEqual(result["status"], "partial")
        self.assertIn("2/3", result["warning"])
        self.assertIn("未做删除或覆盖", result["warning"])


class TestProcessDirectory(PipelineTestBase):
    """批量扫描、限制数量、单视频失败隔离"""

    def test_scan_limit_and_failure_isolation(self):
        second = self.video_dir / "lesson-two.mov"
        second.write_bytes(b"fake")
        unsupported = self.video_dir / "notes.txt"
        unsupported.write_text("not a video", encoding="utf-8")

        def fake_process(video_path, **kwargs):
            if Path(video_path).name == "lesson-two.mov":
                raise RuntimeError("单个视频失败")
            return {
                "course_id": "course_1",
                "status": "completed",
                "video_path": str(video_path),
            }

        with patch("studylens.pipeline.process_video", side_effect=fake_process):
            report = process_directory(self.video_dir)

        # 仅扫描支持的视频，忽略 txt
        self.assertEqual(report["total"], 2)
        self.assertEqual(report["summary"]["completed"], 1)
        self.assertEqual(report["summary"]["failed"], 1)
        self.assertEqual(report["results"][1]["status"], "failed")

    @patch("studylens.pipeline.process_video")
    def test_limit(self, mock_process):
        for index in range(3):
            (self.video_dir / f"v{index}.mp4").write_bytes(b"x")

        mock_process.return_value = {"status": "completed"}

        report = process_directory(self.video_dir, limit=2)

        self.assertEqual(report["total"], 2)
        self.assertEqual(mock_process.call_count, 2)

    @patch("studylens.pipeline._course_already_ingested")
    @patch("studylens.pipeline.ingest_course")
    @patch("studylens.pipeline.transcribe_audio")
    @patch("studylens.pipeline.extract_audio")
    @patch("studylens.pipeline.get_video_metadata")
    def test_directory_dry_run(
        self,
        mock_metadata,
        mock_extract,
        mock_transcribe,
        mock_ingest,
        mock_exists,
    ):
        (self.video_dir / "second.mp4").write_bytes(b"x")

        report = process_directory(self.video_dir, dry_run=True)

        self.assertEqual(report["total"], 2)
        self.assertEqual(report["summary"]["dry_run"], 2)
        self.assertTrue(all(r["status"] == "dry_run" for r in report["results"]))
        mock_metadata.assert_not_called()
        mock_extract.assert_not_called()
        mock_transcribe.assert_not_called()
        mock_ingest.assert_not_called()
        mock_exists.assert_not_called()


def run_manual(video_path=None, course_id=None):
    """
    手动真实处理入口：会执行 ffmpeg、Faster-Whisper、Embedding 并写入 Milvus。

    默认处理 data/input/JSONLoader.mp4，请确认环境配置后再运行。
    传入已有 course_id（例如 jsonloader_real_001）可触发入库前查重跳过。
    """
    from studylens.paths import PROJECT_ROOT

    video = (
        Path(video_path)
        if video_path
        else PROJECT_ROOT / "data" / "input" / "JSONLoader.mp4"
    )

    print("开始处理视频：", video)
    result = process_video(video, course_id=course_id)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    if "--manual" in sys.argv:
        index = sys.argv.index("--manual")
        manual_video = sys.argv[index + 1] if len(sys.argv) > index + 1 else None

        manual_course_id = None
        if "--course-id" in sys.argv:
            id_index = sys.argv.index("--course-id")
            if len(sys.argv) > id_index + 1:
                manual_course_id = sys.argv[id_index + 1]

        run_manual(manual_video, manual_course_id)
    else:
        unittest.main(argv=[sys.argv[0]])
