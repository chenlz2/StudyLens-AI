import os

# 1. 设置 Hugging Face 模型缓存目录
os.environ["HF_HOME"] = "E:/models/huggingface"
from faster_whisper import WhisperModel

# 3. 选择模型
model_size = "small"

# 4. 加载模型
model = WhisperModel(
    model_size,
    device="cuda",
    compute_type="float16",
)


print("Whisper 模型加载成功！")
print("当前模型：", model_size)
print("运行设备：GPU")
print("计算精度：float16")