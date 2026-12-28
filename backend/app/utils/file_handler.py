"""文件加载工具：MD5、目录扫描，以及 txt / pdf / md / pptx / docx 的异步加载器。"""
import asyncio
import hashlib
import os
from pathlib import Path

import aiofiles
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredPDFLoader,
)
from langchain_core.documents import Document

from app.core.logger_handler import logger
from app.utils.path_tool import get_abstract_path


def _abs_path(path: str) -> str:
    return path if Path(path).is_absolute() else get_abstract_path(path)


async def get_file_md5_hex(file_path: str) -> str:
    """异步计算文件 MD5（分块读取）。"""
    abs_path = _abs_path(file_path)
    if not Path(abs_path).is_file():
        logger.error(f"【md5计算】文件不存在或不是文件: {abs_path}")
        return ""
    md5 = hashlib.md5()
    try:
        async with aiofiles.open(abs_path, "rb") as f:
            while chunk := await f.read(64 * 1024):
                md5.update(chunk)
    except Exception as e:
        logger.error(f"【md5计算】读取文件 {abs_path} 时出错: {e}")
        return ""
    return md5.hexdigest()


async def listdir_allowed_type(path: str, allowed_types: tuple[str]) -> tuple:
    """列出目录下指定扩展名的文件路径。"""
    abs_path = _abs_path(path)
    if not Path(abs_path).is_dir():
        logger.error(f"【文件列表】目录不存在或不是目录: {abs_path}")
        return ()
    files = await asyncio.to_thread(os.listdir, abs_path)
    return tuple(str(Path(abs_path) / f) for f in files if f.endswith(allowed_types))


async def txt_loader(file_path: str) -> list[Document]:
    """依次尝试 utf-8 / gbk 编码读取文本文件。"""
    abs_path = _abs_path(file_path)
    for encoding in ("utf-8", "gbk"):
        try:
            return await asyncio.to_thread(TextLoader(abs_path, encoding=encoding).load)
        except Exception as e:
            logger.error(f"【文本文件加载】{abs_path}（{encoding}）加载失败: {e}")
    return []


async def pdf_loader(file_path: str, password: str = None) -> list[Document]:
    """优先 UnstructuredPDFLoader（保留版面），失败或无内容时退回 PyPDFLoader。"""
    abs_path = _abs_path(file_path)
    if password:
        return await asyncio.to_thread(PyPDFLoader(abs_path, password=password).load)
    try:
        docs = await asyncio.to_thread(UnstructuredPDFLoader(abs_path).load)
        if docs and any(doc.page_content.strip() for doc in docs):
            return docs
    except Exception as e:
        logger.warning(f"【PDF加载】UnstructuredPDFLoader 失败，尝试 PyPDFLoader: {e}")
    return await asyncio.to_thread(PyPDFLoader(abs_path).load)


async def markdown_loader(file_path: str) -> list[Document]:
    """直接按文本读取 Markdown（原 UnstructuredMarkdownLoader 依赖 nltk 分词，离线易失败）。"""
    abs_path = _abs_path(file_path)
    for encoding in ("utf-8", "gbk"):
        try:
            async with aiofiles.open(abs_path, "r", encoding=encoding) as f:
                return [Document(page_content=await f.read(), metadata={"source": abs_path})]
        except UnicodeDecodeError:
            continue
        except Exception as e:
            logger.error(f"【Markdown加载】{abs_path} 失败: {e}")
            return []
    return []


def _read_pptx(path: str) -> list[Document]:
    """用 python-pptx 逐页提取文本框与表格内容。"""
    from pptx import Presentation
    prs = Presentation(path)
    slides = []
    for i, slide in enumerate(prs.slides, 1):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                texts.append(shape.text_frame.text.strip())
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    if any(cells):
                        texts.append(" | ".join(cells))
        if texts:
            slides.append(f"## 第{i}页\n" + "\n".join(texts))
    if not slides:
        return []
    return [Document(page_content="\n\n".join(slides), metadata={"source": path})]


async def ppt_loader(file_path: str) -> list[Document]:
    abs_path = _abs_path(file_path)
    try:
        return await asyncio.to_thread(_read_pptx, abs_path)
    except Exception as e:
        logger.error(f"【PPT加载】{abs_path} 失败: {e}")
        return []


def _read_docx(path: str) -> list[Document]:
    """用 python-docx 读取段落与表格文本（原 TextLoader 读 zip 二进制不可用）。"""
    from docx import Document as DocxDocument
    doc = DocxDocument(path)
    lines = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                lines.append(" | ".join(cells))
    if not lines:
        return []
    return [Document(page_content="\n".join(lines), metadata={"source": path})]


async def word_loader(file_path: str) -> list[Document]:
    abs_path = _abs_path(file_path)
    try:
        return await asyncio.to_thread(_read_docx, abs_path)
    except Exception as e:
        logger.error(f"【Word加载】{abs_path} 失败: {e}")
        return []
