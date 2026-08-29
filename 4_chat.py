# 4_chat.py
from qdrant_client import QdrantClient
import ollama

client = QdrantClient(url="http://localhost:6333")
collection_name = "multimodal_rag"

# 用户提问
user_query = "请根据文档内容和图表告诉我，这篇文档主要展示了什么？"
print(f"你的问题：{user_query}")

# 1. 把问题向量化
query_vector = ollama.embeddings(model="modelscope.cn/Embedding-GGUF/nomic-embed-text-v1.5-GGUF:F32", prompt=user_query)["embedding"]

# 2. 从 Qdrant 检索最相似的 3 个片段
search_response = client.query_points(
    collection_name=collection_name,
    query=query_vector,
    limit=3
)
search_result = search_response.points



# 3. 组装上下文，并收集需要喂给大模型的原始图片
context_text = ""
images_to_feed = []

for i, hit in enumerate(search_result):
    payload = hit.payload
    if payload["type"] == "text":
        context_text += f"[文本片段 {i+1}]: {payload['content']}\n"
    elif payload["type"] == "image":
        context_text += f"[图表关联片段 {i+1}]: {payload['content']}\n"
        images_to_feed.append(payload["image_path"])

print("\n--- 正在思考 (此时显存正从向量模型切换至视觉模型) ---")

# 4. 构建最终 Prompt 喂给大模型
final_prompt = f"""
你是一个专业的文档问答助手。请根据以下参考资料（包含文本和对应的图表）回答用户的问题。
参考资料：
{context_text}

用户问题：{user_query}
"""

# 调用 LLaVA，把构建好的 Prompt 和检索到的相关图片 一起传过去
response = ollama.generate(
    model='llava:7b',
    prompt=final_prompt,
    images=images_to_feed if images_to_feed else None
)

print("\nAI的回答：")
print(response['response'])
