"""OCR 客户端解析与失败隔离测试（不发真实请求）"""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import requests

from studylens.ocr.client import (
    OCRClient,
    OCRServiceNotConfigured,
    parse_ocr_payload,
)


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class TestParsePayload(unittest.TestCase):
    def test_results_list_with_score_and_box(self):
        text, blocks = parse_ocr_payload({
            "results": [
                {"text": "jq_schema", "score": 0.98, "box": [[0, 0], [10, 0]]},
                {"text": "file_path", "score": 0.9},
            ]
        })

        self.assertEqual(text, "jq_schema\nfile_path")
        self.assertEqual(blocks[0]["score"], 0.98)
        self.assertEqual(blocks[0]["box"], [[0, 0], [10, 0]])
        self.assertIsNone(blocks[1]["box"])

    def test_data_and_plain_list(self):
        text, _ = parse_ocr_payload({"data": [{"text": "A"}]})
        self.assertEqual(text, "A")

        text, _ = parse_ocr_payload([{"text": "B"}, {"text": "C"}])
        self.assertEqual(text, "B\nC")

    def test_single_text_field(self):
        text, blocks = parse_ocr_payload({"text": "metadata"})
        self.assertEqual(text, "metadata")
        self.assertEqual(len(blocks), 1)

    def test_unknown_shape_returns_empty(self):
        text, blocks = parse_ocr_payload({"foo": "bar"})
        self.assertEqual(text, "")
        self.assertEqual(blocks, [])

    def test_confidence_and_points_aliases(self):
        _, blocks = parse_ocr_payload({
            "result": [{"text": "x", "confidence": 0.5, "points": [[1, 2]]}]
        })
        self.assertEqual(blocks[0]["score"], 0.5)
        self.assertEqual(blocks[0]["box"], [[1, 2]])


class TestRecognize(unittest.TestCase):
    def setUp(self):
        self.image = Path(self._make_image())

    def tearDown(self):
        self.image.unlink(missing_ok=True)

    def _make_image(self):
        import tempfile
        handle = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        handle.write(b"\xff\xd8\xff\xd9")
        handle.close()
        return handle.name

    def test_requires_service_url(self):
        with self.assertRaises(OCRServiceNotConfigured):
            OCRClient(base_url="")

    def test_success(self):
        session = Mock()
        session.post.return_value = FakeResponse(
            payload={"results": [{"text": "file_path"}]}
        )
        client = OCRClient(base_url="http://127.0.0.1:9", session=session)

        result = client.recognize(self.image)

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.text, "file_path")
        self.assertEqual(result.attempts, 1)

    def test_retry_on_server_error_then_success(self):
        session = Mock()
        session.post.side_effect = [
            FakeResponse(status_code=500, text="boom"),
            FakeResponse(payload={"text": "ok"}),
        ]
        client = OCRClient(
            base_url="http://127.0.0.1:9", session=session, max_retries=1
        )

        result = client.recognize(self.image)

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.attempts, 2)
        self.assertEqual(session.post.call_count, 2)

    def test_client_error_is_not_retried(self):
        session = Mock()
        session.post.return_value = FakeResponse(status_code=400, text="bad")
        client = OCRClient(
            base_url="http://127.0.0.1:9", session=session, max_retries=2
        )

        result = client.recognize(self.image)

        self.assertEqual(result.status, "failed")
        self.assertIn("http_400", result.error)
        self.assertEqual(session.post.call_count, 1)

    def test_timeout_is_isolated(self):
        session = Mock()
        session.post.side_effect = requests.Timeout()
        client = OCRClient(
            base_url="http://127.0.0.1:9", session=session, max_retries=1
        )

        result = client.recognize(self.image)

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error, "timeout")
        self.assertEqual(session.post.call_count, 2)

    def test_invalid_json_fails_without_retry(self):
        session = Mock()
        session.post.return_value = FakeResponse(payload=None, text="not json")
        client = OCRClient(
            base_url="http://127.0.0.1:9", session=session, max_retries=2
        )

        result = client.recognize(self.image)

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error, "invalid_json")
        self.assertEqual(session.post.call_count, 1)


if __name__ == "__main__":
    unittest.main()
