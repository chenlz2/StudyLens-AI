"""
运行时环境准备（HF_HOME / CUDA DLL）

原 config.py 兼容层删除后，这些必要的导入期副作用统一由本模块承担：
- HF_HOME 为空时回退到默认缓存目录，并写入环境变量；
- 配置了 CUDA DLL 目录时注册 DLL 搜索路径并保留句柄；
- 导出 ASR 运行时参数（Whisper 模型名、设备、计算精度）。

约束：不在导入阶段加载模型、连接数据库或调用付费 API。
"""
import os
from pathlib import Path

from studylens.settings import DEFAULT_HF_HOME, settings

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
