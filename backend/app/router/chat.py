import uuid

from fastapi import Depends
from fastapi.responses import StreamingResponse
from fastapi.routing import APIRouter

from app.agent.agent import get_agent_stream_response
from app.core.rate_limit import rate_limit
from app.core.success_response import success_response
from app.router.chat_service import ChatService, get_router_service
from app.schemas.models import QueryRequest, RAGRequest, RAGResponse, SessionResponse
from app.utils.auth_utils import get_current_user_id

chat_router = APIRouter(prefix="/chat", tags=["chat"])


@chat_router.post("/agent/query/stream")
async def query_stream(
        request: QueryRequest,
        user_id: str = Depends(get_current_user_id),
        _: None = Depends(rate_limit(limit=10, window=60)),
):
    """Agent 流式问答（SSE：思考过程 + 回答）"""
    session_id = request.session_id or str(uuid.uuid4())
    return StreamingResponse(
        get_agent_stream_response(request.query, session_id, user_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@chat_router.post("/rag/query", response_model=RAGResponse)
async def query_rag(
        request: RAGRequest,
        user_id: str = Depends(get_current_user_id),
        router_service: ChatService = Depends(get_router_service),
        _: None = Depends(rate_limit(limit=15, window=60)),
):
    """直接走 RAG 检索（不经 Agent）"""
    response = await router_service.handle_rag_query(request.query, user_id)
    return success_response(data=RAGResponse(response=response))


@chat_router.get("/session/{session_id}", response_model=SessionResponse)
async def get_session(
        session_id: str,
        user_id: str = Depends(get_current_user_id),
        router_service: ChatService = Depends(get_router_service),
):
    """获取会话历史（会话不存在时会自动创建）"""
    history = await router_service.handle_get_session(session_id, user_id)
    return success_response(data=SessionResponse(session_id=session_id, history=history))


@chat_router.delete("/session/{session_id}")
async def delete_session(
        session_id: str,
        user_id: str = Depends(get_current_user_id),
        router_service: ChatService = Depends(get_router_service),
):
    """删除会话（级联删除消息）"""
    await router_service.handle_delete_session(session_id, user_id)
    return success_response(message=f"Session {session_id} deleted successfully")


@chat_router.get("/sessions/{user_id}")
async def get_user_sessions(
        user_id: str,
        current_user_id: str = Depends(get_current_user_id),
        router_service: ChatService = Depends(get_router_service),
):
    """获取当前用户的会话列表（只能查自己）"""
    sessions = await router_service.handle_get_user_sessions(user_id, current_user_id)
    return success_response(data={"sessions": sessions})
