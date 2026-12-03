
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def merge_documents(
    documents: list[Document],
    merge_size: int = 500
):
    """
    合并相邻 Document，保留来源和时间范围。
    """

    merged_documents = []

    current_texts = []
    current_length = 0

    group_start = None
    group_end = None
    group_source = None

    for doc in documents:

        text = doc.page_content

        if current_length + len(text) > merge_size and current_texts:

            merged_documents.append(
                Document(
                    page_content="\n".join(current_texts),
                    metadata={
                        "source": group_source,
                        "start_time": group_start,
                        "end_time": group_end,
                    }
                )
            )

            current_texts = []
            current_length = 0
            group_start = None

        if group_start is None:
            group_start = doc.metadata["start_time"]
            group_source = doc.metadata["source"]

        current_texts.append(text)
        current_length += len(text)

        group_end = doc.metadata["end_time"]

    # 保存最后一组
    if current_texts:

        merged_documents.append(
            Document(
                page_content="\n".join(current_texts),
                metadata={
                    "source": group_source,
                    "start_time": group_start,
                    "end_time": group_end,
                }
            )
        )

    return merged_documents


def split_documents(
    documents: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 50
):
    """
    使用 RecursiveCharacterTextSplitter 切分 Document。
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks = splitter.split_documents(documents)

    return chunks


def process_documents(documents: list[Document]):
    """完整文本处理流程：合并 + 切片"""

    merged_documents = merge_documents(documents)

    chunks = split_documents(merged_documents)

    return chunks
