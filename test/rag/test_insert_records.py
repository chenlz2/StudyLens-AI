
from langchain_core.documents import Document

from studylens.rag.embedding import embed_documents

from studylens.rag.vector_store import (
    connect_milvus,
    create_course_collection,
    insert_records,
)


# ① 模拟课程 Document
documents = [
    Document(
        page_content="Document 是 LangChain 中的文档对象。",
        metadata={
            "source": "JSONLoader",
            "start_time": 7.0,
            "end_time": 15.0,
        }
    ),

    Document(
        page_content="RecursiveCharacterTextSplitter 可以对文本进行切片。",
        metadata={
            "source": "JSONLoader",
            "start_time": 30.0,
            "end_time": 40.0,
        }
    ),
]


# ② 提取文本
texts = [doc.page_content for doc in documents]


# ③ 生成向量
vectors = embed_documents(texts)


# ④ 关联 Document 和 Vector
records = []

for doc, vector in zip(documents, vectors):

    record = {
        "text": doc.page_content,
        "vector": vector,
        "metadata": doc.metadata,
    }

    records.append(record)


# ⑤ 连接 Milvus
client = connect_milvus()

try:
    # 确保 Collection 存在
    create_course_collection(client)

    # ⑥ 插入数据
    result = insert_records(
        client=client,
        records=records,
        course_id="langchain_jsonloader_001",
    )

    print("插入结果：", result)

finally:
    client.close()
