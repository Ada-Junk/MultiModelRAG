# 5_app.py
import streamlit as st
from qdrant_client import QdrantClient
import ollama
import os

# ================= 1. 页面基本设置 =================
st.set_page_config(
    page_title="多模态智能文档问答系统",
    page_icon="🤖",
    layout="centered"
)

st.title("📊 多模态私有文档智能体")
st.caption("基于 LLaVA-7B 与 Qdrant 的 100% 本地化跨模态 RAG 系统")

# ================= 2. 初始化数据库连接 =================
# 使用 st.cache_resource 确保数据库只连接一次，避免重复消耗资源
@st.cache_resource
def get_qdrant_client():
    return QdrantClient(url="http://localhost:6333")

client = get_qdrant_client()
collection_name = "multimodal_rag"

# ================= 3. 初始化聊天历史记忆 =================
# 在 Streamlit 中，必须用 session_state 来保存对话历史，否则页面一刷新就没了
if "messages" not in st.session_state:
    st.session_state.messages = []

# 把之前的对话历史展示在页面上
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ================= 4. 处理用户的核心提问 =================
if prompt := st.chat_input("请问关于文档的任何问题（例如：2023年Q3营收是多少？）"):
    
    # 把用户的问题显示在界面上并存入历史
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # AI 开始响应
    with st.chat_message("assistant"):
        # 建立一个占位符，用于后续打字机效果
        message_placeholder = st.empty()
        
        # 检索阶段，增加状态提示
        with st.status("🔍 正在向量数据库中检索图文资料...", expanded=True) as status:
            
            # 1. 向量化问题
            query_vector = ollama.embeddings(model="modelscope.cn/Embedding-GGUF/nomic-embed-text-v1.5-GGUF:F32", prompt=prompt)["embedding"]
            
            # 2. Qdrant 检索
            search_result = client.query_points(
                collection_name=collection_name,
                query=query_vector,
                limit=3
            )
            
            # 3. 解析结果
            context_text = ""
            images_to_feed = []
            
            st.write("**找到以下参考资料：**")
            
            for i, hit in enumerate(search_result.points):
                payload = hit.payload
                if payload["type"] == "text":
                    context_text += f"[文本片段 {i+1}]: {payload['content']}\n"
                    st.info(f"📄 **文本片段**: {payload['content'][:100]}...") # 截断显示前100字
                elif payload["type"] == "image":
                    context_text += f"[图表关联片段 {i+1}]: {payload['content']}\n"
                    img_path = payload["image_path"]
                    images_to_feed.append(img_path)
                    
                    # 💡 亮点：在前端直接展示被检索出来的原始图片！
                    if os.path.exists(img_path):
                        st.image(img_path, caption=f"📊 召回的相关图表", width=300)
                    else:
                        st.warning(f"图片路径不存在: {img_path}")
            
            status.update(label="✅ 检索完成！视觉大模型正在思考...", state="complete", expanded=False)

        # 4. 构建终极 Prompt
        final_prompt = f"""
        你是一个专业的文档问答助手。请严格根据以下参考资料（包含文本和图表）回答用户的问题。
        如果参考资料中没有相关信息，请直接回答“未找到相关信息”。
        
        【参考资料开始】
        {context_text}
        【参考资料结束】

        用户问题：{prompt}
        """

        # 5. 调用 Ollama 流式输出 (打字机效果)
        # ⚠️ 防 OOM 核心机制：这里绝对不传入历史对话中的图片，只传入当前检索到的图片
        full_response = ""
        try:
            stream_response = ollama.generate(
                model='llava:7b',
                prompt=final_prompt,
                images=images_to_feed if images_to_feed else None,
                stream=True  # 开启流式输出
            )
            
            for chunk in stream_response:
                full_response += chunk['response']
                # 动态更新占位符，加入光标 ▌ 模拟打字
                message_placeholder.markdown(full_response + "▌")
                
            # 去掉光标，显示最终完整文本
            message_placeholder.markdown(full_response)
            
        except Exception as e:
            message_placeholder.error(f"大模型调用出错: {e}\n(请检查 Ollama 是否正常运行，或显存是否溢出)")
            full_response = "生成失败，请重试。"

        # 将大模型的回答存入历史记忆
        st.session_state.messages.append({"role": "assistant", "content": full_response})
