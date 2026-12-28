"""向量库服务：Chroma 读写 + MD5 记录 + 混合检索的统一入口。

使用方式：`store = get_vector_store()`（进程内懒加载单例，不再用双检锁）。
"""
import asyncio
import shutil
from pathlib import Path

from langchain_chroma import Chroma

from app.core.logger_handler import logger
from app.utils.config import chroma_config
from app.utils.factory import embed_model
from app.utils.image_extractor import delete_image_directory, delete_user_all_images
from app.utils.path_tool import get_abstract_path

from .md5_manager import MD5Store
from .retrievers import HybridRetriever


def _clear_chroma_cache() -> None:
    """清理 Chroma 全局客户端缓存，避免重复创建实例时抛 KeyError。"""
    try:
        from chromadb.api.shared_system_client import SharedSystemClient
        SharedSystemClient.clear_system_cache()
    except Exception:
        pass


def _create_chroma(persist_dir: str) -> Chroma:
    return Chroma(
        collection_name=chroma_config["collection_name"],
        embedding_function=embed_model,
        persist_directory=persist_dir,
    )


class VectorStoreService:
    def __init__(self):
        persist_dir = get_abstract_path(chroma_config["persist_directory"])
        _clear_chroma_cache()
        try:
            self.vectors_store = _create_chroma(persist_dir)
        except Exception as e:
            # 数据库文件损坏时自动重建
            logger.error(f"Chroma 初始化失败，重建数据库目录: {e}")
            shutil.rmtree(persist_dir, ignore_errors=True)
            _clear_chroma_cache()
            self.vectors_store = _create_chroma(persist_dir)
        self.md5_store = MD5Store()
        self.hybrid_retriever = HybridRetriever(self.vectors_store)

    async def get_retriever(self, query: str = None, user_id: str = None):
        return await self.hybrid_retriever.get_retriever(query, user_id)

    # ---------- 删除 ----------

    async def delete_user_documents(self, user_id: str):
        await self.delete_user_md5(user_id, delete_documents=True)

    async def delete_user_md5(self, user_id: str, delete_documents: bool = True):
        try:
            if delete_documents:
                await asyncio.to_thread(self.vectors_store.delete, where={"user_id": user_id})
            await self.md5_store.delete_user_md5(user_id)
            delete_user_all_images(user_id)
        except Exception as e:
            logger.error(f"删除用户 {user_id} 的文档失败: {e}")
            raise

    async def delete_by_filename(self, user_id: str, filename: str, delete_documents: bool = True) -> bool:
        try:
            md5_to_delete = await self.md5_store.delete_by_filename(user_id, filename)
            if md5_to_delete is None:
                return False
            if delete_documents:
                where = {"$and": [{"user_id": user_id}, {"md5": md5_to_delete}]}
                await asyncio.to_thread(self.vectors_store.delete, where=where)
            delete_image_directory(user_id, md5_to_delete)
            return True
        except Exception as e:
            logger.error(f"删除用户 {user_id} 的文件 {filename} 失败: {e}")
            return False

    # ---------- 查询 ----------

    async def _get_user_vectors(self, user_id: str) -> dict:
        return await asyncio.to_thread(
            self.vectors_store.get,
            include=["documents", "metadatas"],
            where={"user_id": user_id},
        )

    async def get_user_documents(self, user_id: str = None) -> list:
        """按 original_filename 聚合该用户的所有文档。"""
        where = {"user_id": user_id} if user_id else None
        all_docs = await asyncio.to_thread(
            self.vectors_store.get, include=["documents", "metadatas"], where=where
        )

        docs_info = {}
        for i, doc_id in enumerate(all_docs["ids"]):
            metadata = all_docs["metadatas"][i] if i < len(all_docs["metadatas"]) else {}
            content = all_docs["documents"][i] if i < len(all_docs["documents"]) else ""
            source = metadata.get("source", metadata.get("filename", "unknown"))
            if isinstance(source, str) and "\\" in source:
                source = Path(source).name
            filename = metadata.get("original_filename", source)

            if filename not in docs_info:
                docs_info[filename] = {
                    "id": doc_id,
                    "filename": filename,
                    "original_filename": metadata.get("original_filename", filename),
                    "user_id": metadata.get("user_id"),
                    "chunk_count": 0,
                    "preview": "",
                    "created_at": metadata.get("created_at"),
                }
            info = docs_info[filename]
            info["chunk_count"] += 1
            if not info["preview"] and content:
                info["preview"] = content[:100] + ("..." if len(content) > 100 else "")
        return list(docs_info.values())

    def _match_document(self, all_docs: dict, filename: str):
        """遍历某个用户的全部切片，产出匹配 filename 的 (doc_id, content, metadata)。"""
        for i, doc_id in enumerate(all_docs["ids"]):
            metadata = all_docs["metadatas"][i] if i < len(all_docs["metadatas"]) else {}
            content = all_docs["documents"][i] if i < len(all_docs["documents"]) else ""
            source = metadata.get("source", metadata.get("filename", ""))
            source_name = Path(source).name if isinstance(source, str) else str(source)
            if source_name == filename or metadata.get("original_filename", "") == filename:
                yield doc_id, content, metadata

    async def get_document_detail(self, user_id: str, filename: str):
        """文档详情：全文、切片（含图片 URL）、全部图片。"""
        all_docs = await self._get_user_vectors(user_id)
        doc_info, full_content, chunks, all_images = None, [], [], set()
        doc_md5 = None

        for doc_id, content, metadata in self._match_document(all_docs, filename):
            if doc_info is None:
                doc_md5 = metadata.get("md5")
                doc_info = {
                    "id": doc_id,
                    "filename": filename,
                    "user_id": metadata.get("user_id"),
                    "chunk_count": 0,
                    "content": "",
                    "images": [],
                    "md5": doc_md5,
                    "created_at": metadata.get("created_at"),
                }
            full_content.append(content)

            chunk_images = []
            image_paths = metadata.get("image_paths") or []
            if isinstance(image_paths, list):
                for img_name in image_paths:
                    img_url = f"/knowledge/image/{doc_md5}/{img_name}"
                    chunk_images.append(img_url)
                    all_images.add(img_url)

            chunks.append({
                "chunk_id": doc_id,
                "index": len(chunks),
                "content": content,
                "page": metadata.get("page"),
                "images": chunk_images,
            })
            doc_info["chunk_count"] += 1

        if doc_info is None:
            return None
        doc_info["content"] = "\n".join(full_content)
        doc_info["images"] = sorted(all_images)
        doc_info["chunks"] = chunks
        return doc_info

    async def get_document_chunks(self, user_id: str, filename: str) -> dict:
        """文档切片列表（含每段 metadata 与图片 URL）。"""
        all_docs = await self._get_user_vectors(user_id)
        chunks = []
        for doc_id, content, metadata in self._match_document(all_docs, filename):
            doc_md5 = metadata.get("md5", "")
            image_paths = metadata.get("image_paths") or []
            images = [f"/knowledge/image/{doc_md5}/{img}" for img in image_paths] if isinstance(image_paths, list) else []
            chunks.append({
                "chunk_id": doc_id,
                "index": len(chunks),
                "content": content,
                "metadata": metadata,
                "images": images,
            })
        return {"filename": filename, "total_chunks": len(chunks), "chunks": chunks}


_store: VectorStoreService | None = None


def get_vector_store() -> VectorStoreService:
    """进程内单例（首次调用时初始化 Chroma）。"""
    global _store
    if _store is None:
        _store = VectorStoreService()
    return _store
