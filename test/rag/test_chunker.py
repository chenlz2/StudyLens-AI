from studylens.paths import PROJECT_ROOT
from studylens.rag.document_loader import load_documents
from studylens.rag.chunker import process_documents

json_path = PROJECT_ROOT / "data/output/transcripts/JSONLoader.json"

documents = load_documents(json_path)

chunks = process_documents(documents)

print("原始 Document 数量：", len(documents))
print("最终 Chunk 数量：", len(chunks))

print("\n第一个 Chunk：")
print(chunks[0].page_content)
print(chunks[0].metadata)