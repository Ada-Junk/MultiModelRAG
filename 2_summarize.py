import os
import json
import base64
import ollama

image_dir = "extracted_images"
summary_file = "image_summaries.json"
summaries = []

for img_name in os.listdir(image_dir):
    if not img_name.endswith(".png"):
        continue
    
    img_path = os.path.join(image_dir, img_name)
    print(f"正在让 LLaVA 分析图片：{img_name} ... (请耐心等待)")

    # 手动读取图片并转base64
    with open(img_path, "rb") as f:
        img_base64 = base64.b64encode(f.read()).decode("utf-8")

    response = ollama.generate(
        model='llava:7b',
        prompt='请详细描述这张图片中的所有内容和细节。',
        images=[img_base64]  # 传入base64编码，而非文件路径
    )
    print(response)
    summary_text = response['response']
    print(f"分析结果:\n{summary_text}\n")

    summaries.append({
        "image_path": img_path,
        "summary": summary_text
    })

# 保存结果
with open(summary_file, "w", encoding="utf-8") as f:
    json.dump(summaries, f, ensure_ascii=False, indent=4)
