"""
远程 RapidOCR HTTP 客户端

接口契约说明：
- 请求：POST {OCR_SERVICE_URL}{OCR_ENDPOINT}
  - multipart：字段名 file，上传 JPEG
  - json_base64：{"image": "<base64>", "filename": "..."}
- 响应解析兼容以下结构（实际契约需以服务端 /openapi.json 或实现为准）：
  1) {"lines": [{"text": "...", "confidence": 0.98, "box": [[x, y], ...]}]}
     （已确认：远程 RapidOCR 服务 /ocr 的真实返回结构）
  2) {"results": [{"text": "...", "score": 0.98, "box": [[x, y], ...]}]}
  3) {"data": [...]} 或 {"result": [...]}
  4) 直接返回数组
  5) {"text": "..."}
  识别文本与文本框坐标都会保留；缺失坐标时 blocks 中 box 为 None。

失败策略：
- 4xx 视为接口/参数错误，不重试，立即返回失败；
- 超时、连接错误、5xx 有限重试（默认 2 次）；
- 单张失败只影响当前画面，调用方负责保留其他已完成结果。
"""
import base64
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import requests

from studylens.settings import settings


class OCRServiceNotConfigured(RuntimeError):
    """未配置 OCR 服务地址时的明确异常，避免静默跳过识别"""


@dataclass
class OCRBlock:
    text: str
    score: float | None = None
    box: list | None = None


@dataclass
class OCRResult:
    text: str = ""
    blocks: list = field(default_factory=list)
    status: str = "failed"
    error: str | None = None
    attempts: int = 0
    elapsed_ms: float = 0.0

    def to_dict(self):
        return {
            "text": self.text,
            "blocks": self.blocks,
            "status": self.status,
            "error": self.error,
            "attempts": self.attempts,
            "elapsed_ms": self.elapsed_ms,
        }


def _extract_blocks(payload):
    """从常见响应结构中取出识别条目列表"""

    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("results", "data", "result", "items", "lines"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
    return []


def parse_ocr_payload(payload):
    """
    把服务端响应转成 (text, blocks)。

    只做结构解析，不做任何识别结果改写；无法识别的结构返回空文本。
    """

    blocks = []
    for item in _extract_blocks(payload):
        if isinstance(item, str):
            blocks.append(asdict(OCRBlock(text=item)))
            continue
        if not isinstance(item, dict):
            continue

        text = item.get("text") or item.get("transcription") or ""
        if not text:
            continue

        score = item.get("score")
        if score is None:
            score = item.get("confidence")

        box = item.get("box")
        if box is None:
            box = item.get("points")
        if box is None:
            box = item.get("bbox") or item.get("text_region")

        blocks.append(asdict(OCRBlock(
            text=str(text),
            score=float(score) if isinstance(score, (int, float)) else None,
            box=box if isinstance(box, (list, tuple)) else None,
        )))

    if blocks:
        return "\n".join(block["text"] for block in blocks), blocks

    if isinstance(payload, dict) and isinstance(payload.get("text"), str):
        text = payload["text"]
        return text, [asdict(OCRBlock(text=text))] if text else []

    return "", []


class OCRClient:
    """串行调用远程 OCR，默认带有限重试"""

    def __init__(
        self,
        base_url=None,
        endpoint=None,
        timeout=None,
        max_retries=None,
        style=None,
        session=None,
    ):
        self.base_url = (base_url if base_url is not None
                         else settings.ocr_service_url).rstrip("/")
        self.endpoint = (endpoint if endpoint is not None
                         else settings.ocr_endpoint) or "/ocr"
        self.timeout = timeout if timeout is not None else settings.ocr_timeout_s
        self.max_retries = (max_retries if max_retries is not None
                            else settings.ocr_max_retries)
        self.style = (style or settings.ocr_api_style).lower()
        self.session = session or requests.Session()

        if not self.base_url:
            raise OCRServiceNotConfigured(
                "未配置 OCR_SERVICE_URL，无法执行真实 OCR（请先确认服务地址与接口契约）"
            )

    @property
    def url(self):
        if self.endpoint.startswith("http"):
            return self.endpoint
        return f"{self.base_url}{self.endpoint}"

    def _build_request(self, image_path):
        content = Path(image_path).read_bytes()
        filename = Path(image_path).name

        if self.style == "json_base64":
            return {
                "json": {
                    "image": base64.b64encode(content).decode("ascii"),
                    "filename": filename,
                }
            }

        return {
            "files": {"file": (filename, content, "image/jpeg")},
        }

    def recognize(self, image_path):
        """识别单张图片；失败不影响调用方已保存的其他结果"""

        started = time.perf_counter()
        last_error = None

        for attempt in range(1, self.max_retries + 2):
            try:
                response = self.session.post(
                    self.url,
                    timeout=self.timeout,
                    **self._build_request(image_path),
                )
            except requests.Timeout:
                last_error = "timeout"
            except requests.RequestException as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                if 400 <= response.status_code < 500:
                    return OCRResult(
                        status="failed",
                        error=f"http_{response.status_code}: {response.text[:200]}",
                        attempts=attempt,
                        elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
                    )

                if response.status_code >= 500:
                    last_error = f"http_{response.status_code}"
                else:
                    try:
                        payload = response.json()
                    except ValueError:
                        return OCRResult(
                            status="failed",
                            error="invalid_json",
                            attempts=attempt,
                            elapsed_ms=round(
                                (time.perf_counter() - started) * 1000, 1
                            ),
                        )

                    text, blocks = parse_ocr_payload(payload)
                    return OCRResult(
                        text=text,
                        blocks=blocks,
                        status="ok" if text else "empty",
                        attempts=attempt,
                        elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
                    )

            if attempt <= self.max_retries:
                time.sleep(min(2 ** (attempt - 1), 4))

        return OCRResult(
            status="failed",
            error=last_error,
            attempts=self.max_retries + 1,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
        )
