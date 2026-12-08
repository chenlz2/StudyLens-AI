
from studylens.paths import PROJECT_ROOT
from studylens.runtime_env import (
    HF_HOME,
    WHISPER_MODEL,
    DEVICE,
    COMPUTE_TYPE,
    CUDA_DLL_DIR,
)

print("项目根目录：", PROJECT_ROOT)
print("模型缓存目录：", HF_HOME)
print("Whisper 模型：", WHISPER_MODEL)
print("运行设备：", DEVICE)
print("计算精度：", COMPUTE_TYPE)
print("CUDA DLL 目录：", CUDA_DLL_DIR)
