# MultiModelRAG

基于 **LLaVA-7B + Qdrant + Ollama** 的 100% 本地化多模态 RAG 文档问答系统。

对 PDF 文档中的**文本与图表**进行混合提取、索引与检索，回答问题时同时参考文字内容和原始图片，全程无需联网、数据不出本机。

## 系统流程

| 步骤 | 脚本 | 说明 |
|------|------|------|
| 1. 提取 | `1_extract.py` | 使用 PyMuPDF 提取 PDF 文本与图片，图片统一压缩至 800px 防止显存溢出 |
| 2. 摘要 | `2_summarize.py` | 调用 LLaVA-7B 为每张图片生成中文描述 |
| 3. 索引 | `3_index.py` | 文本分块 + 图片摘要，经 nomic-embed-text 向量化后写入 Qdrant |
| 4. 问答 | `4_chat.py` | 命令行检索问答：召回文本片段 + 原始图表一起交给视觉大模型 |
| 5. 界面 | `5_app.py` | Streamlit Web 界面，支持流式输出、图表展示与多轮对话 |

## 环境要求

- Python 3.10+
- [Ollama](https://ollama.com/)
- [Qdrant](https://qdrant.tech/)（本地 Docker 即可）

## 快速开始

1. 安装依赖：

```bash
pip install -r requirements.txt
```

2. 启动本地 Qdrant：

```bash
docker run -p 6333:6333 qdrant/qdrant
```

3. 拉取模型：

```bash
ollama pull llava:7b
ollama pull modelscope.cn/Embedding-GGUF/nomic-embed-text-v1.5-GGUF:F32
```

4. 将你的 PDF 命名为 `test.pdf` 放在项目根目录（或修改 `1_extract.py` 中的 `pdf_path`），然后依次运行：

```bash
python 1_extract.py     # 提取文本和图片
python 2_summarize.py   # 生成图片摘要
python 3_index.py       # 建立向量索引
python 4_chat.py        # 命令行问答（可选）
streamlit run 5_app.py  # Web 界面问答
```

## 项目结构

```
├── 1_extract.py       # PDF 文本与图片提取
├── 2_summarize.py     # LLaVA 图片摘要生成
├── 3_index.py         # Qdrant 向量索引构建
├── 4_chat.py          # 命令行检索问答
├── 5_app.py           # Streamlit Web 应用
├── requirements.txt   # Python 依赖
└── .gitignore
```

> 运行后生成的 `extracted_images/`、`extracted_text.txt`、`image_summaries.json` 为中间产物，已在 `.gitignore` 中忽略。

## 技术要点

- **跨模态检索**：图片以「LLaVA 生成的文字摘要」形式入库，与文本统一在同一向量空间检索；命中图片时再把原图喂给视觉模型
- **防 OOM**：入库前图片强制缩放至最大 800px；对话时只传当前检索到的图片，不携带历史图片
- **完全本地化**：LLM（llava:7b）、Embedding（nomic-embed-text-v1.5）、向量库（Qdrant）全部本地运行
