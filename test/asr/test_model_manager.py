from studylens.asr.model_manager import load_whisper_model
from studylens.asr.model_manager import get_whisper_model

# 调用模型加载函数
model = load_whisper_model()

print("Whisper 模型加载成功！")


print("第一次调用")
model1 = get_whisper_model()

print("第二次调用")
model2 = get_whisper_model()

print("第三次调用")
model3 = get_whisper_model()

print("是否为同一个模型：", model1 is model2 is model3)