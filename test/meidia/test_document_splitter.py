import json

from langchain_core.documents import Document
from studylens.paths import PROJECT_ROOT

# JSON 文件路径
json_path = PROJECT_ROOT / "data/output/transcripts/JSONLoader.json"

# 读取 JSON 文件
with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# 获取语音片段
segments = data["segments"]

# 创建 Document 列表
documents = []

for segment in segments:
    print("1",segment)
    doc = Document(
        page_content=segment["text"],
        metadata={
            "source": data["video_name"],
            "start_time": segment["start"],
            "end_time": segment["end"],
            "segment_id": segment["id"],
        }
    )

    documents.append(doc)

# 查看结果
print("视频名称：", data["video_name"])
print("Document 数量：", len(documents))

print("\n第一个 Document：")
print(documents[0].page_content)
print(documents[0].metadata)

print("\n最后一个 Document：")
print(documents[-1].page_content)
print(documents[-1].metadata)

from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)
chunks = splitter.split_documents(documents)
print("原始 Document 数量：", len(documents))
print("分块后的 Document 数量：", len(chunks))

print("\n第一个 Chunk：")
print(chunks[0].page_content)
print(chunks[0].metadata)

# 查看 Documen0t 的字符长度
for i, doc in enumerate(documents[:10]):
    print(f"Document {i} 长度：{len(doc.page_content)}")

# 查看最长的 Document
longest_doc = max(
    documents,
    key=lambda doc: len(doc.page_content)
)

print("最长 Document 长度：", len(longest_doc.page_content))
print("Chunk 数量：", len(chunks))

# 合并相邻 Document 的正文
merged_text = "\n".join(
    doc.page_content for doc in documents
)

print("合并前 Document 数量：", len(documents))
print("合并后文本长度：", len(merged_text))

merged_document = Document(
    page_content="\n".join(
        doc.page_content for doc in documents[:10]
    ),
    metadata={
        "source": documents[0].metadata["source"],
        "start_time": documents[0].metadata["start_time"],
        "end_time": documents[9].metadata["end_time"],
    }
)

print("合并后的文本：")
print(merged_document.page_content)

print("\n合并后的 Metadata：")
print(merged_document.metadata)


from langchain_core.documents import Document

# 创建合并后的 Document 列表
merged_documents = []

# 临时保存当前组的文本
current_texts = []

# 当前组的起始时间
group_start = None

# 当前组的结束时间
group_end = None

# 当前组的字符长度
current_length = 0

# 合并目标长度
merge_size = 500

for segment in segments:

    text = segment["text"]

    # 如果加入当前文本后超过目标长度
    if current_length + len(text) > merge_size and current_texts:

        # 创建 Document
        doc = Document(
            page_content="\n".join(current_texts),
            metadata={
                "source": data["video_name"],
                "start_time": group_start,
                "end_time": group_end,
            }
        )

        merged_documents.append(doc)

        # 重置当前组
        current_texts = []
        current_length = 0
        group_start = None

    # 如果是新的一组，记录开始时间
    if group_start is None:
        group_start = segment["start"]

    # 添加当前文本
    current_texts.append(text)
    current_length += len(text)

    # 更新结束时间
    group_end = segment["end"]


# 保存最后一组
if current_texts:

    doc = Document(
        page_content="\n".join(current_texts),
        metadata={
            "source": data["video_name"],
            "start_time": group_start,
            "end_time": group_end,
        }
    )

    merged_documents.append(doc)


print("原始 Document 数量：", len(documents))
print("合并后 Document 数量：", len(merged_documents))

print("\n第一个合并后的 Document：")
print(merged_documents[0].page_content)
print(merged_documents[0].metadata)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)

chunks = splitter.split_documents(merged_documents)

print("\n========== 切片结果 ==========")
print("原始 Segment 数量：", len(segments))
print("合并后 Document 数量：", len(merged_documents))
print("最终 Chunk 数量：", len(chunks))

print("\n第一个 Chunk：")
print(chunks[0].page_content)
print(chunks[0].metadata)
print("\n========== Chunk 长度统计 ==========")

for index, chunk in enumerate(chunks):
    print(
        f"Chunk {index}: "
        f"{len(chunk.page_content)} 字符，"
        f"开始时间：{chunk.metadata['start_time']}，"
        f"结束时间：{chunk.metadata['end_time']}"
    )

    print("\n========== 短 Chunk 检查 ==========")

    for index, chunk in enumerate(chunks):

        if len(chunk.page_content) < 150:
            print(f"\nChunk {index}")
            print("长度：", len(chunk.page_content))
            print("内容：", chunk.page_content)
            print("Metadata：", chunk.metadata)