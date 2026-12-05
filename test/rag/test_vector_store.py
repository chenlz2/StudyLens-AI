
from studylens.rag.vector_store import (
    connect_milvus,
    create_course_collection,
    get_collection_info,
)


# 连接 Milvus
client = connect_milvus()

print("Milvus 连接成功！")

# 创建课程知识集合
create_course_collection(client)

# 查看集合信息
get_collection_info(client)

# 关闭连接
client.close()
