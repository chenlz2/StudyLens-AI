import os
from pathlib import Path

# CUDA/cuDNN 动态链接库目录
dll_dir = Path(
    r"E:\tools\faster-whisper-libs-v2\cuBLAS.and.cuDNN_CUDA12_win_v2"
)

# 1. 检查目录是否存在
print("DLL目录是否存在：", dll_dir.exists())

# 2. 检查关键DLL文件
for name in [
    "cublas64_12.dll",
    "cublasLt64_12.dll",
    "cudnn64_9.dll",
]:
    dll_path = dll_dir / name
    print(name, "是否存在：", dll_path.exists())

# 3. 将DLL目录加入当前Python进程的搜索路径
os.environ["PATH"] = str(dll_dir) + os.pathsep + os.environ["PATH"]

# 4. 使用Python专门的DLL目录注册机制
dll_handle = os.add_dll_directory(str(dll_dir))

# 5. 尝试导入CTranslate2
import ctranslate2

print("CTranslate2版本：", ctranslate2.__version__)
print("CUDA设备数量：", ctranslate2.get_cuda_device_count())