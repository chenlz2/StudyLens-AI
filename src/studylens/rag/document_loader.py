import json
from pathlib import Path
from langchain_core.documents import Document

def load_documents(json_path: Path) -> list[Document]:
    """
    读取ASR生成的JSON文件，
    将语音片段转换为Langchain Document。
    """
    json_path=Path(json_path)
    if not json_path.exists():
        raise FileNotFoundError(
            f"转录JSON文件不存在:{json_path}"
        )
    #读取JSON文件内容
    with open(json_path,"r",encoding="utf-8") as f:
        data=json.load(f)
    #获取所有语音片段
    segments=data["segments"]
    #创建Document列表
    documents=[]
    for segment in segments:
        print(segment)
        #创建Document
        doc=Document(
            page_content=segment["text"],
            metadata={
                "source":json_path.name,
                "start_time":segment["start"],
                "end_time":segment["end"],
                "segment_id":segment["id"],
            }
        )
        #添加到列表
        documents.append(doc)
    return documents
