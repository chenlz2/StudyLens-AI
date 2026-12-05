# 测试 Python 是否能连接 Milvus
from pymilvus import MilvusClient
client = MilvusClient(
    url="http://localhost:19530",
)
# 查看已有 Collection
conllections=client.list_collections()
print("Milvus连接成功！")
print("当前已有的Collection：")

for collection in conllections:
    print(collection)
