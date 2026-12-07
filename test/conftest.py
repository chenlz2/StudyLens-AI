"""
pytest 全局配置（P0）

目标：
- 默认只运行使用 unittest + Mock / SQLite 内存库的安全用例；
- 需要真实视频、Whisper 模型、Milvus 或付费 API 的手动脚本默认不收集；
- 需要时设置环境变量 STUDYLENS_RUN_HEAVY_TESTS=1 后再执行。

不修改任何历史测试文件，避免破坏已有的手工验证方式。
"""
import os
import sys
from pathlib import Path

# 未安装 editable 包时，保证 pytest 直接运行也能导入 studylens
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# 依赖真实外部服务、真实数据文件或会在导入时执行逻辑的脚本
HEAVY_TESTS = [
    "asr/test_cuda_dll.py",
    "asr/test_model_manager.py",
    "asr/test_transcribe.py",
    "asr/test_transcribe_1.0.py",
    "meidia/test_audio.py",
    "meidia/test_document_splitter.py",
    "meidia/test_metadata.py",
    "meidia/test_model.py",
    "rag/test_chunker.py",
    "rag/test_document_loader.py",
    "rag/test_embedding.py",
    "rag/test_embedding_batch.py",
    "rag/test_embedding_documents.py",
    "rag/test_ingestion.py",
    "rag/test_insert_records.py",
    "rag/test_milvus_connection.py",
    "rag/test_search_vectors.py",
    "rag/test_vector_store.py",
    "test_config.py",
]

collect_ignore = []
if not os.getenv("STUDYLENS_RUN_HEAVY_TESTS"):
    collect_ignore.extend(HEAVY_TESTS)
