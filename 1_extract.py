# 1_extract.py
import fitz  # PyMuPDF
from PIL import Image
import io
import os

pdf_path = "test.pdf"
output_dir = "extracted_images"
os.makedirs(output_dir, exist_ok=True)

doc = fitz.open(pdf_path)
extracted_text = ""

for page_num in range(len(doc)):
    page = doc[page_num]
    # 1. 提取文本
    extracted_text += page.get_text()
    
    # 2. 提取图片
    image_list = page.get_images(full=True)
    for img_index, img in enumerate(image_list):
        xref = img[0]
        base_image = doc.extract_image(xref)
        image_bytes = base_image["image"]
        image_ext = base_image["ext"]
        
        # 使用 PIL 打开图片
        image = Image.open(io.BytesIO(image_bytes))

        # 核心防 OOM 操作：强制缩放图片，最大边长不超过 800px，减少显存占用
        max_size = (800, 800)
        image.thumbnail(max_size, Image.Resampling.LANCZOS)
        
        # 保存图片到指定目录（默认为当前目录）
        img_name = f"page{page_num+1}_img{img_index}.png"
        img_path = os.path.join(output_dir, img_name)
        
        # 统一转成 RGB 格式并保存为 PNG
        if image.mode != "RGB":
            image = image.convert("RGB")
        image.save(img_path, "PNG")
        print(f"成功提取并压缩图片: {img_path}")

# 保存提取的纯文本
with open("extracted_text.txt", "w", encoding="utf-8") as f:
    f.write(extracted_text)
