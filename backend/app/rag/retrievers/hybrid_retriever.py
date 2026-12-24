"""混合检索器：Chroma 向量检索 + 用户级 BM25，按查询特征动态分配权重。"""
import asyncio

from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_classic.retrievers import EnsembleRetriever

from app.utils.config import chroma_config

from .empty_retriever import EmptyRetriever


class HybridRetriever:
    def __init__(self, vectors_store: Chroma):
        self.vectors_store = vectors_store

    async def get_bm25_retriever(self, user_id: str = None):
        """用该用户的所有切片构建 BM25 检索器；无用户或无文档时返回 None。"""
        if not user_id:
            return None
        result = await asyncio.to_thread(
            self.vectors_store.get,
            include=["documents", "metadatas"],
            where={"user_id": user_id},
        )
        documents = [
            Document(page_content=content, metadata=result["metadatas"][i] if i < len(result["metadatas"]) else {})
            for i, content in enumerate(result["documents"])
        ]
        if not documents:
            return None
        return BM25Retriever.from_documents(documents=documents, k=chroma_config["k"])

    async def get_retriever(self, query: str = None, user_id: str = None) -> BaseRetriever:
        if not user_id:
            return EmptyRetriever()

        vector_retriever = self.vectors_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": chroma_config["k"], "filter": {"user_id": user_id}},
        )
        bm25_retriever = await self.get_bm25_retriever(user_id)
        if not bm25_retriever:
            return vector_retriever
        weights = await self.get_dynamic_weights(query)
        return EnsembleRetriever(retrievers=[vector_retriever, bm25_retriever], weights=weights)

    @staticmethod
    async def get_dynamic_weights(query: str = None) -> list[float]:
        """返回 [向量权重, BM25 权重]：长查询偏向量，短查询偏关键词。"""
        if not query:
            return [0.5, 0.5]

        length = len(query)
        if length > 50:
            vector_weight, bm25_weight = 0.7, 0.3
        elif length < 20:
            vector_weight, bm25_weight = 0.3, 0.7
        else:
            vector_weight, bm25_weight = 0.5, 0.5

        words = len(query.split())
        if words > 0 and words / length > 0.1:
            bm25_weight = min(bm25_weight + 0.1, 0.7)
            vector_weight = max(vector_weight - 0.1, 0.3)
        return [vector_weight, bm25_weight]
