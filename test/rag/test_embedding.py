#测试向量化功能
import os
from openai import OpenAI
from dotenv import load_dotenv

# 读取项目根目录的 .env
load_dotenv()

# 获取环境变量
api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("DASHSCOPE_BASE_URL")

# 检查配置
if not api_key:
    raise ValueError("没有找到 DASHSCOPE_API_KEY")

if not base_url:
    raise ValueError("没有找到 DASHSCOPE_BASE_URL")

# 创建客户端
client = OpenAI(
    api_key=api_key,
    base_url=base_url,
)

# 准备测试文本
text = "Document 是 LangChain 中用于表示文档的数据结构。"

# 调用 Embedding API
response = client.embeddings.create(
    model="text-embedding-v4",
    input=text,
    dimensions=1024,
    encoding_format="float",
)

# 获取向量
vector = response.data[0].embedding

# 查看结果
print("向量化成功！")
print("模型名称：", response.model)
print("向量维度：", len(vector))
print("向量前五个值：", vector[:5])
print("Token 使用量：", response.usage.total_tokens)
