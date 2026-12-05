import os
from typing import List

from dotenv import load_dotenv
from openai import OpenAI

from studylens.rag.vector_store import COLLECTION_NAME, build_course_filter

load_dotenv()

MODEL_NAME="text-embedding-v4"
VECTOR_DIMENSION=1024

def get_embedding_client():
    '''创建Embedding API客户端'''
    api_key = os.getenv("DASHSCOPE_API_KEY")
    base_url = os.getenv("DASHSCOPE_BASE_URL")
    if not api_key:
        raise ValueError("没有找到 DASHSCOPE_API_KEY")
    if not base_url:
        raise ValueError("没有找到 DASHSCOPE_BASE_URL")
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
    )
    return  client

def embed_documents(tests:List[str],batch_size=10):
    '''批量向量化文档'''
    if not tests:
        return []

    if not 1 <= batch_size <= 10:
        raise ValueError("batch_size 必须在 1 到 10 之间")
    if any(not test.strip() for test in tests):
        raise ValueError("文档内容不能为空")
    client=get_embedding_client()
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
def embed_query(query: str):
    """将用户的问题转换为向量"""

    if not query.strip():
        raise ValueError("查询文本不能为空")

    client = get_embedding_client()

    response = client.embeddings.create(
        model=MODEL_NAME,
        input=query,
        dimensions=VECTOR_DIMENSION,
        encoding_format="float",
    )

    return response.data[0].embedding


def search_vectors(client, query_vector, limit=5, course_id=None):
    """
    根据问题向量检索相似课程内容

    Args:
        client: Milvus 客户端
        query_vector: 用户问题的向量
        limit: 返回最相似的结果数量
        course_id: 可选。传入时只检索指定课程；
                   不传时保持原有全库检索行为。
    """

    # 检查向量维度
    if len(query_vector) != VECTOR_DIMENSION:
        raise ValueError(
            f"向量维度错误：期望 {VECTOR_DIMENSION}，"
            f"实际 {len(query_vector)}"
        )

    # 只有传入课程 ID 时才追加安全构造的过滤条件，
    # 不传时 search_kwargs 为空，保持原有调用行为
    search_kwargs = {}
    if course_id is not None:
        search_kwargs["filter"] = build_course_filter(course_id)

    # 执行向量检索
    results = client.search(
        collection_name=COLLECTION_NAME,

        # 查询向量
        data=[query_vector],

        # 指定要搜索的向量字段
        anns_field="vector",

        # 返回最相似的 limit 条数据
        limit=limit,

        # 使用余弦相似度
        search_params={
            "metric_type": "COSINE",
            "params": {},
        },

        # 返回匹配记录的其他字段
        output_fields=[
            "text",
            "course_id",
            "source",
            "start_time",
            "end_time",
        ],

        # 可选：指定课程过滤条件
        **search_kwargs,
    )

    return results
