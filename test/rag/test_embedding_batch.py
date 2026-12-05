#测试向量化
from studylens.rag.embedding import (
    embed_documents,
    embed_query,
)

texts = [
    "JSONLoader 可以将 JSON 数据加载为 Document。",
    "Document 是 LangChain 中的文档对象。",
    "RecursiveCharacterTextSplitter 可以对文本进行切片。",
]

# 批量向量化
vectors = embed_documents(texts, batch_size=2)

print("原始文本数量：", len(texts))
print("生成向量数量：", len(vectors))
print("第一个向量维度：", len(vectors[0]))

# 测试用户问题向量化
query = "什么是 Document？"
query_vector = embed_query(query)

print("问题向量维度：", len(query_vector))
