"""
统一配置（P0）

优先级：进程环境变量 > 项目根目录 .env > 代码默认值。

约束：
- 只读取配置，不连接数据库、不加载模型、不调用外部 API；
- 不在此处读取或记录任何密钥内容；
- 兼容现有环境变量名（如 RAG_RETRIEVAL_MODE、MILVUS_URI）。
"""
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from studylens.paths import PROJECT_ROOT

# 支持的检索模式
RETRIEVAL_MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")

# 支持的检索数据来源（与检索模式是两个独立维度）
# - asr：仅语音转写文本（现有默认行为）
# - multimodal：ASR + OCR 融合文本（独立集合，未建立索引时明确报错）
DATA_SOURCES = ("asr", "multimodal")

# 默认值集中在此，避免散落在各模块
DEFAULT_HF_HOME = Path.home() / ".cache" / "huggingface"
DEFAULT_MILVUS_URI = "http://127.0.0.1:19530"
DEFAULT_MILVUS_COLLECTION = "studylens_course_chunks"
DEFAULT_MILVUS_HYBRID_COLLECTION = "studylens_course_chunks_hybrid_v1"
DEFAULT_MILVUS_MULTIMODAL_COLLECTION = "studylens_course_chunks_multimodal_v1"
DEFAULT_CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"


class Settings(BaseSettings):
    """项目配置项，字段名自动映射为同名大写环境变量。"""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ASR / Whisper
    hf_home: str = ""
    whisper_model: str = "small"
    device: str = "auto"
    compute_type: str = "float16"
    cuda_dll_dir: str = ""

    # 检索模式：dense / bm25 / hybrid / hybrid_rerank
    rag_retrieval_mode: str = "dense"
    # 数据来源：asr（默认，保持现有行为）/ multimodal（ASR + OCR 集合）
    rag_data_source: str = "asr"

    # Milvus
    milvus_uri: str = DEFAULT_MILVUS_URI
    milvus_collection: str = DEFAULT_MILVUS_COLLECTION
    milvus_hybrid_collection: str = DEFAULT_MILVUS_HYBRID_COLLECTION
    milvus_multimodal_collection: str = DEFAULT_MILVUS_MULTIMODAL_COLLECTION

    # 服务端
    cors_origins: str = DEFAULT_CORS_ORIGINS
    upload_max_mb: int = 500
    max_active_tasks: int = 3

    # 视频关键帧采样
    frame_sample_interval: float = 5.0
    frame_max_count: int = 20
    # 平均绝对灰度差阈值（0-255），越小越严格，避免把局部代码变化误判为重复
    frame_dedup_threshold: float = 6.0
    frame_dedup_hash_threshold: int = 6

    # 远程 RapidOCR（地址未配置时真实识别会明确报错，不会静默跳过）
    ocr_service_url: str = ""
    ocr_endpoint: str = "/ocr"
    # 真实服务 1080p 密集文本单帧约 30-55s，默认 120s 避免误判超时
    ocr_timeout_s: float = 120.0
    ocr_max_retries: int = 2
    # 请求格式：multipart（文件上传）或 json_base64（Base64 JSON）
    ocr_api_style: str = "multipart"
    # OCR 文本置信度过滤阈值（0 表示全部保留，原始数据始终保留在 manifest）
    ocr_min_confidence: float = 0.0

    # ASR + OCR 融合窗口（P4）
    # 语音锚定分组：单窗口最大时长（秒）与语音停顿断点（秒）
    fusion_window_seconds: float = 30.0
    fusion_gap_threshold: float = 5.0

    @field_validator("ocr_api_style")
    @classmethod
    def validate_ocr_style(cls, value: str) -> str:
        style = value.strip().lower()
        if style not in ("multipart", "json_base64"):
            raise ValueError(
                f"OCR_API_STYLE 配置非法：{value!r}，可选 multipart / json_base64"
            )
        return style

    @field_validator("rag_retrieval_mode")
    @classmethod
    def validate_retrieval_mode(cls, value: str) -> str:
        """非法检索模式在启动阶段直接失败，避免运行到一半才报错。"""
        mode = value.strip().lower()
        if mode not in RETRIEVAL_MODES:
            raise ValueError(
                f"RAG_RETRIEVAL_MODE 配置非法：{value!r}，"
                f"可选 {' / '.join(RETRIEVAL_MODES)}"
            )
        return mode

    @field_validator("rag_data_source")
    @classmethod
    def validate_data_source(cls, value: str) -> str:
        """数据来源与检索模式分开校验，避免把两者混成一个参数。"""
        source = value.strip().lower()
        if source not in DATA_SOURCES:
            raise ValueError(
                f"RAG_DATA_SOURCE 配置非法：{value!r}，"
                f"可选 {' / '.join(DATA_SOURCES)}"
            )
        return source


def get_settings() -> Settings:
    """创建配置对象；测试可用 get_settings() 获取独立实例。"""
    return Settings()


def current_settings() -> Settings:
    """
    每次调用重新读取环境变量与 .env。

    供需要运行时生效的配置使用（上传大小上限、并发任务数），
    避免进程启动后再修改环境变量却读不到的问题。
    """
    return Settings()


settings = get_settings()
