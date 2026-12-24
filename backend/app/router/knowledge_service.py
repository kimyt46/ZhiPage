"""知识库业务逻辑：SSE 上传、查询、删除、图片读取。

上传流程（简化后）：
    校验（大小 / MIME / 扩展名）→ 逐个文件异步处理：
    临时文件 → MD5 查重 → 解析文档 → 切片 → 写入 Chroma → 记录 MD5 → SSE 推送进度
"""
import asyncio
import base64
import json
import os
import tempfile
import time
from typing import AsyncGenerator

import magic
from fastapi import HTTPException, UploadFile

from app.core.logger_handler import logger
from app.rag.document_loader import load_document
from app.rag.text_splitter import split_documents
from app.rag.vector_store import get_vector_store
from app.utils.file_handler import get_file_md5_hex
from app.utils.path_tool import get_data_path

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".pptx", ".docx"}
ALLOWED_MIME_TYPES = {
    "application/pdf",
    "text/plain",
    "text/markdown",
    "application/vnd.ms-powerpoint",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
MAX_FILE_SIZE = 20 * 1024 * 1024       # 单文件 20MB
MAX_FOLDER_SIZE = 200 * 1024 * 1024    # 单次上传总计 200MB

IMAGE_MIME_TYPES = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".tiff": "image/tiff", ".tif": "image/tiff", ".bmp": "image/bmp",
    ".gif": "image/gif", ".webp": "image/webp",
}


def _sse(event_type: str, **data) -> str:
    """构造一条 SSE 进度事件（event_type 为 start/slicing/writing/completed/error/finish 等）。"""
    payload = {"event_type": event_type, **{k: v for k, v in data.items() if v is not None}}
    return f"event: progress\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _validate_files(files: list[UploadFile]):
    """读取全部文件并校验，返回 (有效文件列表, 错误事件列表, 文件总数)。"""
    total_files = len(files)
    items, total_size = [], 0
    for file in files:
        content = await file.read()
        await file.seek(0)
        items.append((file, content))
        total_size += len(content)

    if total_size > MAX_FOLDER_SIZE:
        return [], [_sse("error", message="文件总大小不能超过200MB", error_message="文件总大小不能超过200MB")], total_files

    mime = magic.Magic(mime=True)
    valid_files, errors, failed = [], [], 0
    for index, (file, content) in enumerate(items, 1):
        file_type = mime.from_buffer(content)
        ext = os.path.splitext(file.filename)[1].lower()
        reason = None
        if len(content) > MAX_FILE_SIZE:
            reason = "文件大小不能超过20MB"
        elif file_type not in ALLOWED_MIME_TYPES and ext not in ALLOWED_EXTENSIONS:
            reason = f"文件类型: {file_type}，扩展名: {ext}"
        if reason:
            failed += 1
            errors.append(_sse(
                "error", file_index=index, total_files=total_files, filename=file.filename,
                step="validation", message=f"文件 {file.filename} 校验失败：{reason}",
                error_message=reason, failed_count=failed,
            ))
            logger.warning(f"【SSE上传】文件校验失败: {file.filename}（{reason}）")
        else:
            valid_files.append({"content": content, "filename": file.filename, "file_index": index})
    return valid_files, errors, total_files


async def _process_file(item: dict, user_id: str, total_files: int, stats: dict) -> AsyncGenerator[str, None]:
    """处理单个文件并持续 yield SSE 事件。stats 记录 success / failed 计数。"""
    filename, index = item["filename"], item["file_index"]
    temp_path = None
    try:
        yield _sse("slicing", file_index=index, total_files=total_files, filename=filename,
                   step="slicing", message=f"正在解析并切片 {filename}...")

        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(filename)[1]) as tmp:
            tmp.write(item["content"])
            temp_path = tmp.name

        md5 = await get_file_md5_hex(temp_path)
        store = get_vector_store()
        if await store.md5_store.check_md5_hex(md5, user_id):
            stats["success"] += 1
            yield _sse("completed", file_index=index, total_files=total_files, filename=filename,
                       step="completed", message=f"文件 {filename} 已存在，跳过",
                       progress=int(index / total_files * 100))
            return

        documents = await load_document(temp_path, md5=md5, user_id=user_id)
        if not documents:
            raise ValueError("文件加载内容为空")
        chunks = split_documents(documents)
        if not chunks:
            raise ValueError("切片结果为空")
        for doc in chunks:
            doc.metadata.update({"user_id": user_id, "original_filename": filename, "md5": md5})

        yield _sse("writing", file_index=index, total_files=total_files, filename=filename,
                   step="writing", message=f"正在写入向量 {filename}...")
        await asyncio.to_thread(store.vectors_store.add_documents, chunks)
        await store.md5_store.save_md5_hex(md5, filename, filename, user_id)

        stats["success"] += 1
        yield _sse("completed", file_index=index, total_files=total_files, filename=filename,
                   step="completed", message=f"文件 {filename} 处理完成，共 {len(chunks)} 个切片",
                   chunk_count=len(chunks), progress=int(index / total_files * 100))
    except Exception as e:
        stats["failed"] += 1
        logger.error(f"【SSE上传】处理文件 {filename} 失败: {e}")
        yield _sse("error", file_index=index, total_files=total_files, filename=filename,
                   step="processing", message=f"文件 {filename} 处理失败", error_message=str(e))
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except OSError:
                pass


async def upload_stream(files: list[UploadFile], user_id: str) -> AsyncGenerator[str, None]:
    """多文件上传（SSE 流式返回进度）。"""
    total_files = len(files)
    logger.info(f"【SSE上传】开始处理文件上传，文件数量: {total_files}，用户ID: {user_id}")
    yield _sse("start", total_files=total_files, message="开始处理文件...", progress=0)

    valid_files, errors, total_files = await _validate_files(files)
    for event in errors:
        yield event
    if not valid_files:
        return

    start_time = time.time()
    stats = {"success": 0, "failed": 0}
    for item in valid_files:
        async for event in _process_file(item, user_id, total_files, stats):
            yield event

    elapsed = round(time.time() - start_time, 2)
    logger.info(f"【SSE上传】处理完成：成功 {stats['success']}，失败 {stats['failed']}，耗时 {elapsed} 秒")
    yield _sse("finish", total_files=total_files, success_count=stats["success"],
               failed_count=stats["failed"], message=f"处理完成，耗时 {elapsed} 秒", progress=100)


async def clean_user_upload(user_id: str) -> None:
    """删除用户上传的全部文档（向量 + MD5 记录 + 提取图片）。"""
    await get_vector_store().delete_user_documents(user_id)


async def delete_by_filename(user_id: str, filename: str, delete_documents: bool = True) -> bool:
    ok = await get_vector_store().delete_by_filename(user_id, filename, delete_documents)
    if ok:
        logger.info(f"【知识库】已删除用户 {user_id} 的文件: {filename}")
    else:
        logger.warning(f"【知识库】文件不存在: {filename}（用户 {user_id}）")
    return ok


async def get_user_knowledge(user_id: str) -> list:
    documents = await get_vector_store().get_user_documents(user_id)
    logger.info(f"【知识库】获取用户 {user_id} 的知识库文档，共 {len(documents)} 个文件")
    return documents


async def get_document_detail(user_id: str, filename: str) -> dict:
    document = await get_vector_store().get_document_detail(user_id, filename)
    if not document:
        raise HTTPException(status_code=404, detail=f"文档 {filename} 不存在")
    return document


async def get_document_chunks(user_id: str, filename: str) -> dict:
    chunks = await get_vector_store().get_document_chunks(user_id, filename)
    if chunks["total_chunks"] == 0:
        raise HTTPException(status_code=404, detail=f"文档 {filename} 不存在或没有切片")
    return chunks


async def get_batch_images(user_id: str, md5: str) -> dict:
    """一次性把某个文档提取的所有图片以 base64 data URL 返回，供前端缓存。"""
    image_dir = os.path.join(get_data_path(), "extracted_images", user_id, md5)
    if not os.path.isdir(image_dir):
        return {"md5": md5, "images": {}}

    images = {}
    try:
        for filename in sorted(os.listdir(image_dir)):
            filepath = os.path.join(image_dir, filename)
            if not os.path.isfile(filepath):
                continue
            mime = IMAGE_MIME_TYPES.get(os.path.splitext(filename)[1].lower(), "application/octet-stream")
            with open(filepath, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            images[filename] = f"data:{mime};base64,{b64}"
    except Exception as e:
        logger.error(f"【知识库】读取批量图片失败: {e}")
        raise HTTPException(status_code=500, detail=f"读取图片失败: {e}")
    return {"md5": md5, "images": images}
