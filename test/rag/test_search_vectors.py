
from studylens.rag.embedding import embed_query
from studylens.rag.vector_store import search_vectors

from studylens.rag.vector_store import (
    connect_milvus
)


# ① 用户提出的问题
question = "LangChain 中的 Document 是什么？"


# ② 将问题转换为向量
query_vector = embed_query(question)


# ③ 连接 Milvus
client = connect_milvus()

try:

    # ④ 执行向量检索
    results = search_vectors(
        client=client,
        query_vector=query_vector,
        limit=3,
    )

    # ⑤ 查看检索结果
    print("用户问题：", question)

    print("\n检索结果：")

    for i, result in enumerate(results[0]):

        print(f"\n第 {i + 1} 条结果")

        print("相似度：", result["distance"])

        print("文本：", result["entity"]["text"])

        print("课程：", result["entity"]["course_id"])

        print("来源：", result["entity"]["source"])

        print("开始时间：", result["entity"]["start_time"])

        print("结束时间：", result["entity"]["end_time"])

finally:
    client.close()
