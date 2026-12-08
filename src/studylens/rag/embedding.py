import os
from typing import List

from dotenv import load_dotenv
from openai import OpenAI

from studylens.rag.vector_store import VECTOR_DIMENSION

load_dotenv()

MODEL_NAME="text-embedding-v4"

def get_embedding_client(max_retries=None):
    '''创建Embedding API客户端

    max_retries 传 0 时关闭 SDK 自动重试，
    供预算受限的入库/评估脚本严格控制真实请求次数。
    '''
    api_key = os.getenv("DASHSCOPE_API_KEY")
    base_url = os.getenv("DASHSCOPE_BASE_URL")
    if not api_key:
        raise ValueError("没有找到 DASHSCOPE_API_KEY")
    if not base_url:
        raise ValueError("没有找到 DASHSCOPE_BASE_URL")
    client_kwargs = {}
    if max_retries is not None:
        client_kwargs["max_retries"] = max_retries
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        **client_kwargs,
    )

def embed_documents(tests:List[str],batch_size=10,max_retries=None):
    '''批量向量化文档

    max_retries：可选，透传给 OpenAI 客户端；0 表示禁用 SDK 重试。
    '''
    if not tests:
        return []

    if not 1 <= batch_size <= 10:
        raise ValueError("batch_size 必须在 1 到 10 之间")
    if any(not test.strip() for test in tests):
        raise ValueError("文档内容不能为空")
    client=get_embedding_client(max_retries=max_retries)
    all_vectors=[]

    #分批处理文本
    for i in range(0,len(tests),batch_size):
        batch_texts=tests[i:i+batch_size]
        response = client.embeddings.create(
            model=MODEL_NAME,
            input=batch_texts,
            dimensions=VECTOR_DIMENSION,
            encoding_format="float",
        )

        #按照原始文本顺序整理向量
        batch_data=sorted(
            response.data,
            key=lambda item:item.index, #def get_index(item):   return item.index
        )
        batch_vectors = [
            item.embedding for item in batch_data
        ]
#batch_vectors = []
# for item in batch_data:
#     batch_vectors.append(item.embedding)
        all_vectors.extend(batch_vectors)
    return all_vectors
def embed_query(query: str, max_retries=None):
    """将用户的问题转换为向量

    max_retries：可选，透传给 OpenAI 客户端；0 表示禁用 SDK 重试，
    供预算受限的评估脚本严格控制真实请求次数。
    """

    if not query.strip():
        raise ValueError("查询文本不能为空")

    client = get_embedding_client(max_retries=max_retries)

    response = client.embeddings.create(
        model=MODEL_NAME,
        input=query,
        dimensions=VECTOR_DIMENSION,
        encoding_format="float",
    )

    return response.data[0].embedding
