
from faster_whisper import WhisperModel
import ctranslate2

from studylens.runtime_env import (
    WHISPER_MODEL,
    DEVICE,
    COMPUTE_TYPE,
)


# 全局模型缓存，初始状态为空
_model = None


def detect_device():
    """检测当前设备是否支持 CUDA"""

    cuda_count = ctranslate2.get_cuda_device_count()

    if DEVICE == "cuda":
        if cuda_count == 0:
            raise RuntimeError("当前环境没有可用的 CUDA 设备")
        return "cuda"

    if DEVICE == "cpu":
        return "cpu"

    # auto 模式：自动选择
    if cuda_count > 0:
        return "cuda"

    return "cpu"


def load_whisper_model():
    """真正负责加载模型"""

    device = detect_device()

    # 根据设备选择计算精度
    if device == "cuda":
        compute_type = COMPUTE_TYPE
    else:
        compute_type = "int8"

    print("当前模型：", WHISPER_MODEL)
    print("运行设备：", device)
    print("计算精度：", compute_type)

    model = WhisperModel(
        WHISPER_MODEL,
        device=device,
        compute_type=compute_type,
    )

    return model


def get_whisper_model():
    """获取模型，如果没有就加载"""

    global _model

    if _model is None:
        _model = load_whisper_model()

    return _model
