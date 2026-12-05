"""
手动测试：把真实课程 JSONLoader.json 入库到 Milvus。

⚠️ 运行说明（请仔细阅读）：
- 运行此脚本会真实调用 Embedding API（消耗额度），并向 Milvus 写入数据。
- 课程 ID 已存在时会拒绝重复入库，不会覆盖或删除已有数据。
- 运行前请确保：
    1. Milvus 已启动并可连接（默认 http://127.0.0.1:19530）；
    2. 项目根目录 .env 中已配置 DASHSCOPE_API_KEY 与 DASHSCOPE_BASE_URL。
"""
import sys
from pathlib import Path

# 把项目 src 目录加入模块搜索路径，
# 这样无论用 IDE 运行按钮还是命令行直接运行，都能导入 studylens
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from studylens.paths import PROJECT_ROOT
from studylens.rag.ingestion import ingest_course

# 课程转录文件路径
TRANSCRIPT_PATH = PROJECT_ROOT / "data/output/transcripts/JSONLoader.json"

# 课程唯一 ID（重复运行会被拒绝，不会覆盖已有数据）
COURSE_ID = "jsonloader_real_001"


def main():
    print("开始入库课程：", COURSE_ID)
    print("转录文件：", TRANSCRIPT_PATH)

    result = ingest_course(TRANSCRIPT_PATH, COURSE_ID)

    print("\n入库完成！")
    print("原始 Document 数量：", result["document_count"])
    print("最终 Chunk 数量：", result["chunk_count"])
    print("成功插入数量：", result["inserted_count"])


if __name__ == "__main__":
    main()
