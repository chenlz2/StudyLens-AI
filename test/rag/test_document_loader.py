from studylens.paths import PROJECT_ROOT
from studylens.rag.document_loader import load_documents

json_path=PROJECT_ROOT / "data/output/transcripts/JSONLoader.json"

documents=load_documents(json_path)

print("Documents 数量",documents)
print("\n第一个 Document：")
print(documents[0].page_content)
print(documents[0].metadata)
print("\n最后一个 Document：")
print(documents[-1].page_content)
print(documents[-1].metadata)
