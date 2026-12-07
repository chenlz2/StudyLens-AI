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

# 默认值集中在此，避免散落在各模块
DEFAULT_HF_HOME = Path.home() / ".cache" / "huggingface"
DEFAULT_MILVUS_URI = "http://127.0.0.1:19530"
DEFAULT_MILVUS_COLLECTION = "studylens_course_chunks"
DEFAULT_MILVUS_HYBRID_COLLECTION = "studylens_course_chunks_hybrid_v1"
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

    # Milvus
    milvus_uri: str = DEFAULT_MILVUS_URI
    milvus_collection: str = DEFAULT_MILVUS_COLLECTION
    milvus_hybrid_collection: str = DEFAULT_MILVUS_HYBRID_COLLECTION

    # 服务端
    cors_origins: str = DEFAULT_CORS_ORIGINS
    upload_max_mb: int = 500
    max_active_tasks: int = 3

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


def get_settings() -> Settings:
    """创建配置对象；测试可用 get_settings() 获取独立实例。"""
    return Settings()


settings = get_settings()
