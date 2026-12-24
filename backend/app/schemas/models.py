from pydantic import BaseModel
from typing import List, Tuple, Optional


class QueryRequest(BaseModel):
    """Agent 对话请求"""
    session_id: Optional[str] = None
    query: str


class RAGRequest(BaseModel):
    """RAG 检索请求"""
    query: str


class RAGResponse(BaseModel):
    """RAG 检索响应"""
    response: str


class SessionResponse(BaseModel):
    """会话历史响应"""
    session_id: str
    history: List[Tuple[str, str]]


class KnowledgeDocument(BaseModel):
    """知识库文档列表项"""
    id: str
    filename: str
    original_filename: Optional[str] = None
    user_id: Optional[str] = None
    chunk_count: int
    preview: str
    created_at: Optional[str] = None


class KnowledgeListResponse(BaseModel):
    documents: List[KnowledgeDocument]
    total_count: int


class ChunkDetail(BaseModel):
    """文档详情中的切片（含图片 URL）"""
    chunk_id: str
    index: int
    content: str
    page: Optional[int] = None
    images: list[str] = []


class KnowledgeDocumentDetail(BaseModel):
    """文档详情响应（全文 + 切片 + 图片）"""
    id: str
    filename: str
    user_id: Optional[str] = None
    chunk_count: int
    content: str
    chunks: list[ChunkDetail] = []
    images: list[str] = []
    created_at: Optional[str] = None


class ChunkInfo(BaseModel):
    chunk_id: str
    index: int
    content: str
    metadata: dict
    images: list[str] = []


class DocumentChunksResponse(BaseModel):
    filename: str
    total_chunks: int
    chunks: List[ChunkInfo]
