"""聊天业务服务层：把路由请求转成对 RAG / 会话存储的调用。"""
from fastapi import HTTPException

from app.rag.rag_service import RagService
from app.services import session_store


class ChatService:
    async def handle_rag_query(self, query: str, user_id: str) -> str:
        """RAG 检索并生成摘要。"""
        return await RagService(user_id).rag_summary(query)

    async def handle_get_session(self, session_id: str, user_id: str):
        return await session_store.get_history(session_id, user_id)

    async def handle_delete_session(self, session_id: str, user_id: str) -> None:
        await session_store.clear_session(session_id, user_id)

    async def handle_get_user_sessions(self, user_id: str, current_user_id: str):
        if user_id != current_user_id:
            raise HTTPException(status_code=403, detail="Forbidden")
        return await session_store.get_user_sessions(user_id)


def get_router_service() -> ChatService:
    """FastAPI 依赖注入用的工厂函数。"""
    return ChatService()
