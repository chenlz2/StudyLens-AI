
import os
from pathlib import Path

from dotenv import load_dotenv

from studylens.paths import PROJECT_ROOT


# 1. 加载项目根目录下的 .env
load_dotenv(PROJECT_ROOT / ".env")


# 2. 模型缓存目录
HF_HOME = Path(
    os.getenv(
        "HF_HOME",
        str(Path.home() / ".cache" / "huggingface")
    )
)

os.environ["HF_HOME"] = str(HF_HOME)


# 3. Whisper 模型配置
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")


# 4. 运行设备配置
DEVICE = os.getenv("DEVICE", "auto").lower()


# 5. 计算精度配置
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "float16")


# 6. CUDA DLL 配置（可选）
CUDA_DLL_DIR = os.getenv("CUDA_DLL_DIR")

# 保存目录句柄，避免过早释放
_DLL_HANDLES = []

if CUDA_DLL_DIR:
    dll_path = Path(CUDA_DLL_DIR)

    if not dll_path.is_dir():
        raise FileNotFoundError(
            f"CUDA DLL 目录不存在：{dll_path}"
        )

    os.environ["PATH"] = (
        str(dll_path)
        + os.pathsep
        + os.environ.get("PATH", "")
    )

    _DLL_HANDLES.append(
        os.add_dll_directory(str(dll_path))
    )


# 7. 检索模式配置：dense / bm25 / hybrid / hybrid_rerank
# 默认 dense，保证现有前端与 QA API 行为不变；可通过环境变量切换
RETRIEVAL_MODE = os.getenv("RAG_RETRIEVAL_MODE", "dense").strip().lower()

if RETRIEVAL_MODE not in ("dense", "bm25", "hybrid", "hybrid_rerank"):
    raise ValueError(
        f"RAG_RETRIEVAL_MODE 配置非法：{RETRIEVAL_MODE!r}，"
        "可选 dense / bm25 / hybrid / hybrid_rerank"
    )
