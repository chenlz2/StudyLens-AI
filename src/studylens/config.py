"""
运行时配置兼容层

P0 起配置字段统一收敛到 studylens.settings；
本模块继续导出原有常量，保证现有模块与测试无需改动。

注意事项：
- 保留 HF_HOME 环境变量注入与 CUDA DLL 目录注册的副作用；
- 不在导入阶段加载模型、连接数据库或调用付费 API。
"""
import os
from pathlib import Path

from studylens.paths import PROJECT_ROOT
from studylens.settings import DEFAULT_HF_HOME, settings

__all__ = [
    "PROJECT_ROOT",
    "HF_HOME",
    "WHISPER_MODEL",
    "DEVICE",
    "COMPUTE_TYPE",
    "CUDA_DLL_DIR",
    "RETRIEVAL_MODE",
]

WHISPER_MODEL = settings.whisper_model
DEVICE = settings.device.lower()
COMPUTE_TYPE = settings.compute_type
CUDA_DLL_DIR = settings.cuda_dll_dir or None

# HF_HOME 为空时回退到默认缓存目录，避免 Path("") 变成当前目录
HF_HOME = Path(settings.hf_home) if settings.hf_home else DEFAULT_HF_HOME
os.environ["HF_HOME"] = str(HF_HOME)

# 保存目录句柄，避免过早释放
_DLL_HANDLES = []

if CUDA_DLL_DIR:
    dll_path = Path(CUDA_DLL_DIR)

    if not dll_path.is_dir():
        raise FileNotFoundError(f"CUDA DLL 目录不存在：{dll_path}")

    os.environ["PATH"] = str(dll_path) + os.pathsep + os.environ.get("PATH", "")
    _DLL_HANDLES.append(os.add_dll_directory(str(dll_path)))

# 检索模式：dense / bm25 / hybrid / hybrid_rerank（默认 dense）
RETRIEVAL_MODE = settings.rag_retrieval_mode
