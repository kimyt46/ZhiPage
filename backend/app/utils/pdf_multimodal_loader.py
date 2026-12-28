"""多模态 PDF 加载器（仅异步版）：

1. PyMuPDF 提取文档内嵌原始图片，保存到 data/extracted_images/{user_id}/{md5}/
2. 逐页取文本；"有图片"或"文本少于 100 字"的页面渲染成 PNG 送视觉模型描述
3. 可选感知哈希去重（相似页面只调一次视觉模型）
4. 按 VISION_BATCH_SIZE 分批并发调用视觉模型，最后把视觉描述合并回页面文本
"""
import asyncio
import os
import tempfile
from pathlib import Path

import fitz
from langchain_core.documents import Document

from app.core.logger_handler import logger
from app.utils.image_extractor import extract_images_from_pdf
from app.utils.path_tool import get_abstract_path
from app.utils.vision_service import VisionService

_BATCH_SIZE = int(os.getenv("VISION_BATCH_SIZE", "5"))
_DEDUP_ENABLED = os.getenv("VISION_DEDUP_ENABLED", "true").lower() == "true"
_DEDUP_THRESHOLD = int(os.getenv("VISION_DEDUP_THRESHOLD", "10"))
_LOW_RES = os.getenv("VISION_BATCH_LOW_RES", "true").lower() == "true"


def _build_document(content: str, page_num: int, md5: str, source: str,
                    image_paths: list, has_images: bool) -> Document:
    return Document(
        page_content=content,
        metadata={
            "page": page_num,
            "md5": md5,
            "source": source,
            "image_paths": image_paths or None,
            "has_images": has_images,
        },
    )


def _dedup_groups(vision: VisionService, pages: list[dict]) -> list[tuple[int, list[int]]]:
    """按页面截图 pHash 的汉明距离分组，返回 [(代表页下标, [组内下标...]), ...]。"""
    if not _DEDUP_ENABLED:
        return [(i, [i]) for i in range(len(pages))]
    try:
        for page in pages:
            page["phash"] = vision.compute_image_hash(page["temp_path"])
        groups: list[tuple[int, list[int]]] = []
        for i, page in enumerate(pages):
            for rep_idx, members in groups:
                if VisionService.hamming_distance(pages[rep_idx]["phash"], page["phash"]) <= _DEDUP_THRESHOLD:
                    members.append(i)
                    break
            else:
                groups.append((i, [i]))
        return groups
    except Exception as e:
        logger.warning(f"【多模态PDF加载】去重失败(跳过): {e}")
        return [(i, [i]) for i in range(len(pages))]


async def pdf_multimodal_loader(file_path: str, md5: str, user_id: str) -> list[Document]:
    abs_path = get_abstract_path(file_path) if not Path(file_path).is_absolute() else file_path
    if not Path(abs_path).exists():
        logger.error(f"【多模态PDF加载】文件不存在: {abs_path}")
        return []

    vision = VisionService()
    images_map = extract_images_from_pdf(abs_path, user_id, md5)
    try:
        doc = fitz.open(abs_path)
    except Exception as e:
        logger.error(f"【多模态PDF加载】打开PDF失败: {e}")
        return []

    source_name = Path(abs_path).name
    matrix = fitz.Matrix(1, 1) if _LOW_RES else fitz.Matrix(2, 2)
    documents: list[Document] = []
    vision_pages: list[dict] = []
    temp_files: list[str] = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text().strip()
        page_images = images_map.get(page_num, [])
        has_images = bool(page_images)

        # 纯文本页直接成 Document
        if not has_images and len(text) >= 100:
            documents.append(_build_document(text, page_num + 1, md5, source_name, page_images, False))
            continue

        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                temp_path = f.name
            page.get_pixmap(matrix=matrix).save(temp_path)
            temp_files.append(temp_path)
        except Exception as e:
            logger.error(f"【多模态PDF加载】渲染第{page_num + 1}页失败: {e}")
            documents.append(_build_document(text, page_num + 1, md5, source_name, page_images, has_images))
            continue

        vision_pages.append({
            "page": page_num + 1,
            "text": text,
            "has_images": has_images,
            "image_paths": page_images,
            "temp_path": temp_path,
            "vision_text": "",
            "phash": "",
        })
    doc.close()

    if not vision_pages:
        logger.info(f"【多模态PDF加载】完成: {len(documents)} 页（全部纯文本）")
        return documents

    try:
        groups = _dedup_groups(vision, vision_pages)
        unique_indices = [rep for rep, _ in groups]
        batches = [unique_indices[i:i + _BATCH_SIZE] for i in range(0, len(unique_indices), _BATCH_SIZE)]

        # 批次并发调用视觉模型
        results = await asyncio.gather(*[
            vision.describe_pages_batch(
                [vision_pages[i]["temp_path"] for i in batch],
                [vision_pages[i]["page"] for i in batch],
                [vision_pages[i]["text"] for i in batch],
            )
            for batch in batches
        ])
        for batch, result in zip(batches, results):
            for i in batch:
                vision_pages[i]["vision_text"] = result.get(vision_pages[i]["page"], "")

        # 去重模式：同组重复页复用代表页的描述
        for rep, members in groups:
            rep_text = vision_pages[rep]["vision_text"]
            if not rep_text:
                continue
            for i in members:
                if i != rep:
                    vision_pages[i]["vision_text"] = rep_text

        for page in vision_pages:
            if page["text"] and page["vision_text"]:
                content = f"{page['text']}\n\n[页面视觉描述]: {page['vision_text']}"
            else:
                content = page["vision_text"] or page["text"]
            documents.append(_build_document(
                content, page["page"], md5, source_name, page["image_paths"], page["has_images"]
            ))
    finally:
        for temp_path in temp_files:
            try:
                if Path(temp_path).exists():
                    os.unlink(temp_path)
            except OSError:
                pass

    documents.sort(key=lambda d: d.metadata["page"])
    logger.info(
        f"【多模态PDF加载】完成: {len(documents)} 页，其中含图 {sum(1 for p in vision_pages if p['has_images'])} 页，"
        f"批次={len(batches)}，去重={_DEDUP_ENABLED}，低分辨率={_LOW_RES}"
    )
    return documents
