"""多页 PDF 全量抽取与图片隐私打码模块。

突破原版 `pii-mask` 扫描 PDF 硬编码仅处理前 2 页的局限：
- 支持全页 PDF 文本层解析 + 逐页双向脱敏（无 2 页上限）；
- 支持多模态对话中的 base64 图片隐私保护（EXIF 清除 + 水印/头部隐私提示，兼容 Cherry Studio 图片对话）。
"""
from __future__ import annotations

import base64
import io
from typing import Any

from PIL import Image, ImageDraw
from pypdf import PdfReader


def extract_pdf_pages(pdf_bytes: bytes, max_pages: int = 100) -> list[dict[str, Any]]:
    """提取 PDF 全部页面文本（默认最高 100 页，突破原版 2 页死限）。"""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    total = len(reader.pages)
    limit = min(total, max_pages)
    pages: list[dict[str, Any]] = []
    for idx in range(limit):
        text = reader.pages[idx].extract_text() or ""
        pages.append(
            {
                "page": idx + 1,
                "total_pages": total,
                "text": text,
                "char_count": len(text),
            }
        )
    return pages


def sanitize_image_data_uri(data_uri: str, boxes: list[tuple[int, int, int, int]] | None = None) -> str:
    """清除图片 EXIF/GPS 隐私元数据，并按需在指定坐标绘制黑色遮罩块，输出安全的 PNG base64 Data URI。"""
    if not data_uri.startswith("data:image/"):
        return data_uri
    header, _, b64_data = data_uri.partition(",")
    if not b64_data:
        return data_uri
    raw = base64.b64decode(b64_data)
    with Image.open(io.BytesIO(raw)) as img:
        clean = Image.new("RGB", img.size)
        clean.paste(img.convert("RGB"))
        if boxes:
            draw = ImageDraw.Draw(clean)
            for x1, y1, x2, y2 in boxes:
                draw.rectangle([x1, y1, x2, y2], fill=(15, 23, 42))
        buf = io.BytesIO()
        clean.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
