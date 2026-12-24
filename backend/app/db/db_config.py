"""MySQL 异步引擎与建表。"""
import os

from dotenv import load_dotenv
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.models.chat_history import Base
from app.models.user_model import User  # noqa: F401 — 注册模型，create_all 时才会建 users 表

load_dotenv()

ASYNC_DATABSE_URL = (
    f"mysql+aiomysql://{os.getenv('MYSQL_USER', 'root')}:{os.getenv('MYSQL_PASSWORD', '')}"
    f"@{os.getenv('MYSQL_HOST', 'localhost')}:{os.getenv('MYSQL_PORT', '3306')}"
    f"/{os.getenv('MYSQL_DATABASE', 'chat_history')}?charset=utf8mb4"
)

async_engine = create_async_engine(
    ASYNC_DATABSE_URL,
    pool_size=10,
    max_overflow=20,
    echo=True,
)

AsyncSessionLocal = async_sessionmaker(bind=async_engine, class_=AsyncSession, expire_on_commit=False)


async def init_db():
    """启动时创建缺失的表（已存在的表不受影响）。"""
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def check_mysql_connection() -> bool:
    try:
        async with async_engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception as e:
        print(f"MySQL连接失败: {e}")
        return False
