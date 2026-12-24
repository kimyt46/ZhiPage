"""基于 MySQL 的会话记忆读写（原 DatabaseSessionManager + SessionManagerProxy 的简化版）。"""
from fastapi import HTTPException, status
from sqlalchemy import select

from app.db.db_config import AsyncSessionLocal
from app.models.chat_history import ChatMessage, ChatSession

DEFAULT_TITLE = "新的对话"


async def get_history(session_id: str, user_id: str) -> list[tuple[str, str]]:
    """获取会话历史；会话不存在时自动创建，存在但不属于当前用户时抛 403。"""
    async with AsyncSessionLocal() as db:
        session = (await db.execute(select(ChatSession).where(ChatSession.id == session_id))).scalar_one_or_none()
        if session is None:
            db.add(ChatSession(id=session_id, user_id=user_id, title=DEFAULT_TITLE))
            await db.commit()
            return []
        if session.user_id != user_id:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="当前会话不属于你")

        messages = (await db.execute(
            select(ChatMessage).where(ChatMessage.session_id == session_id).order_by(ChatMessage.created_at)
        )).scalars().all()

    history, i = [], 0
    while i < len(messages):
        if messages[i].role == "user" and i + 1 < len(messages) and messages[i + 1].role == "assistant":
            history.append((messages[i].content, messages[i + 1].content))
            i += 2
        else:
            i += 1
    return history


async def add_message(session_id: str, user_id: str, user_message: str, assistant_message: str) -> None:
    """写入一轮 user/assistant 消息；会话不存在则新建，首轮消息兼作会话标题。"""
    async with AsyncSessionLocal() as db:
        session = (await db.execute(select(ChatSession).where(ChatSession.id == session_id))).scalar_one_or_none()
        if session is None:
            session = ChatSession(id=session_id, user_id=user_id, title=DEFAULT_TITLE)
            db.add(session)
            await db.commit()
            await db.refresh(session)
        elif session.user_id != user_id:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="当前会话不属于你，无法添加消息")

        if session.title == DEFAULT_TITLE:
            title = user_message[:30].strip()
            session.title = title + "..." if len(user_message) > 30 else title

        db.add_all([
            ChatMessage(session_id=session_id, role="user", content=user_message),
            ChatMessage(session_id=session_id, role="assistant", content=assistant_message),
        ])
        await db.commit()


async def clear_session(session_id: str, user_id: str) -> None:
    """删除会话（外键关系配置了级联删除消息）。"""
    async with AsyncSessionLocal() as db:
        session = (await db.execute(
            select(ChatSession).where(ChatSession.id == session_id, ChatSession.user_id == user_id)
        )).scalar_one_or_none()
        if session:
            await db.delete(session)
            await db.commit()


async def get_user_sessions(user_id: str) -> list[dict]:
    """返回用户的会话列表（按更新时间倒序）。"""
    async with AsyncSessionLocal() as db:
        sessions = (await db.execute(
            select(ChatSession).where(ChatSession.user_id == user_id).order_by(ChatSession.updated_at.desc())
        )).scalars().all()
    return [
        {
            "id": s.id,
            "title": s.title,
            "created_at": s.created_at.isoformat() if s.created_at else None,
            "updated_at": s.updated_at.isoformat() if s.updated_at else None,
        }
        for s in sessions
    ]
