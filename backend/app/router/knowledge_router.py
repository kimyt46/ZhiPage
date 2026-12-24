import os
from typing import List

from fastapi import Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.routing import APIRouter

from app.core.rate_limit import rate_limit
from app.core.success_response import success_response
from app.router import knowledge_service as svc
from app.schemas.models import DocumentChunksResponse, KnowledgeDocumentDetail, KnowledgeListResponse
from app.utils.auth_utils import get_current_user_id
from app.utils.image_extractor import get_image_storage_dir

knowledge_router = APIRouter(prefix="/knowledge", tags=["knowledge"])


@knowledge_router.post("/add/multiple/stream")
async def add_vector_multiple_stream(
        files: List[UploadFile] = File(..., description="要上传的文件列表，支持 PDF、TXT、MD、PPTX、DOCX"),
        user_id: str = Depends(get_current_user_id),
        _: None = Depends(rate_limit(limit=3, window=60)),
):
    """上传多个文件，SSE 流式返回处理进度"""
    return StreamingResponse(
        svc.upload_stream(files, user_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "Access-Control-Allow-Origin": "*"},
    )


@knowledge_router.delete("/clean")
async def clean_user_vectors(user_id: str = Depends(get_current_user_id)):
    """删除用户上传的所有向量、MD5 记录与提取图片"""
    await svc.clean_user_upload(user_id)
    return success_response(message="已成功删除用户上传的所有向量")


@knowledge_router.delete("/delete/filename")
async def delete_by_filename(
        filename: str,
        delete_documents: bool = True,
        user_id: str = Depends(get_current_user_id),
):
    """按文件名删除 MD5 记录及对应的向量文档 / 图片"""
    if await svc.delete_by_filename(user_id, filename, delete_documents):
        action = "及其对应的知识库文档" if delete_documents else "（保留知识库文档）"
        return success_response(message=f"已成功删除文件 {filename} 的MD5记录{action}")
    raise HTTPException(status_code=404, detail=f"文件 {filename} 不存在")


@knowledge_router.get("/list", response_model=KnowledgeListResponse)
async def get_user_knowledge_list(
        user_id: str = Depends(get_current_user_id),
        _: None = Depends(rate_limit(limit=10, window=60)),
):
    """获取用户的知识库文档列表"""
    documents = await svc.get_user_knowledge(user_id)
    return success_response(data=KnowledgeListResponse(documents=documents, total_count=len(documents)))


@knowledge_router.get("/detail", response_model=KnowledgeDocumentDetail)
async def get_document_detail(
        filename: str,
        user_id: str = Depends(get_current_user_id),
        _: None = Depends(rate_limit(limit=10, window=60)),
):
    """获取文档详情（全文、切片、图片 URL）"""
    document = await svc.get_document_detail(user_id, filename)
    return success_response(data=document)


@knowledge_router.get("/chunks", response_model=DocumentChunksResponse)
async def get_document_chunks(
        filename: str,
        user_id: str = Depends(get_current_user_id),
        _: None = Depends(rate_limit(limit=10, window=60)),
):
    """获取文档的切片列表"""
    chunks = await svc.get_document_chunks(user_id, filename)
    return success_response(data=chunks)


@knowledge_router.get("/image/{md5}/{filename}")
async def serve_knowledge_image(
        md5: str,
        filename: str,
        user_id: str = Depends(get_current_user_id),
):
    """返回 PDF 中提取的单张原始图片（JWT 鉴权）"""
    image_path = os.path.join(get_image_storage_dir(user_id, md5), filename)
    if not os.path.exists(image_path):
        raise HTTPException(status_code=404, detail="图片不存在")
    media_type = svc.IMAGE_MIME_TYPES.get(os.path.splitext(filename)[1].lower(), "application/octet-stream")
    return FileResponse(image_path, media_type=media_type)


@knowledge_router.get("/images/all/{md5}")
async def serve_batch_images(
        md5: str,
        user_id: str = Depends(get_current_user_id),
        _: None = Depends(rate_limit(limit=10, window=60)),
):
    """返回指定文档的所有提取图片（单次请求，JSON + base64）"""
    result = await svc.get_batch_images(user_id, md5)
    return success_response(data=result)
