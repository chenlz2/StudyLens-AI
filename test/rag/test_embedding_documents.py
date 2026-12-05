#Document 与 Vector 关联测试
from langchain_core.documents import Document

from studylens.rag.embedding import embed_documents

documents=[
    Document(
        page_content="Document 是 LangChain 中的文档对象。",
        metadata={
            "source":"JSONLoader",
            "start_time":7.0,
            "end_time":15.0,
        }
    ),
    Document(
        page_content="RecursiveCharacterTextSplitter 可以对文本进行切片。",
        metadata={
            "source":"RecursiveCharacterTextSplitter",
            "start_time":30.0,
            "end_time":40.0,
            }
    ),
]

texts=[doc.page_content for doc in documents]

vectors = embed_documents(texts)

records = []

# 建立 Document 和向量的对应关系
records = []

for doc, vector in zip(documents, vectors):
    #zip() 返回的是一个迭代器
    record = {
        "text": doc.page_content,
        "vector": vector,
        "metadata": doc.metadata,
    }

    records.append(record)


# 查看结果
print("Document 数量：", len(documents))
print("Vector 数量：", len(vectors))
print("Record 数量：", len(records))

print("\n第一个 Record：")
print("文本：", records[0]["text"])
print("向量维度：", len(records[0]["vector"]))
print("Metadata：", records[0]["metadata"])