# 3_index.py
import json
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. 连接本地 Qdrant
client = QdrantClient(url="http://localhost:6333")
collection_name = "multimodal_rag"

# 重建 Collection (维度为768）
if client.collection_exists(collection_name):
    client.delete_collection(collection_name)
client.create_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(size=768, distance=Distance.COSINE)
)

points_to_insert = []
point_id = 1

# 封装一个函数调用 Ollama 进行 Embedding
def get_embedding(text):
    res = ollama.embeddings(model="modelscope.cn/Embedding-GGUF/nomic-embed-text-v1.5-GGUF:F32", prompt=text)
    return res["embedding"]

# --- 处理纯文本 ---
with open("extracted_text.txt", "r", encoding="utf-8") as f:
    full_text = f.read()

# 把长文本切成小块
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = text_splitter.split_text(full_text)

for chunk in chunks:
    vec = get_embedding(chunk)
    points_to_insert.append(PointStruct(
        id=point_id, vector=vec, 
        payload={"type": "text", "content": chunk} # 元数据：标记这是纯文本
    ))
    point_id += 1

# --- 处理图片 Summary ---
with open("image_summaries.json", "r", encoding="utf-8") as f:
    image_summaries = json.load(f)

for item in image_summaries:
    summary_text = item["summary"]
    img_path = item["image_path"]
    
    vec = get_embedding(summary_text)
    points_to_insert.append(PointStruct(
        id=point_id, vector=vec, 
        payload={"type": "image", "content": summary_text, "image_path": img_path} # 元数据：标记这是图片，并附带路径
    ))
    point_id += 1

# 写入数据库
client.upsert(collection_name=collection_name, points=points_to_insert)
print(f"成功将 {len(points_to_insert)} 条数据存入 Qdrant！")
