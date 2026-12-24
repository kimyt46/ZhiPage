import time
from dotenv import load_dotenv

from fastapi import FastAPI, Request
from starlette.middleware.cors import CORSMiddleware

from app.core.failed_response_register import register_exception_handlers
from app.core.logger_handler import logger
from app.db.db_config import init_db
from app.db.redis_config import connect_redis, close_redis
from app.models.user_model import User
from app.rag.reorder_service import check_and_download_reranker_model
from app.router.chat import chat_router
from app.router.health import health_router
from app.router.knowledge_router import knowledge_router
from app.router.user import file_router, user_router
from app.utils.auth_utils import hash_password

load_dotenv()

app = FastAPI()


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """给每个响应加 X-Process-Time 头。"""
    start_time = time.time()
    response = await call_next(request)
    response.headers["X-Process-Time"] = str(round(time.time() - start_time, 4))
    return response


app.include_router(chat_router)
app.include_router(knowledge_router)
app.include_router(health_router)
app.include_router(user_router)
app.include_router(file_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_exception_handlers(app)


@app.get("/")
async def root():
    return {"message": "Hello World"}


@app.on_event("startup")
async def startup_event():
    """启动初始化：建表 → 连接 Redis → 检查/下载重排序模型 → 确保测试用户存在。"""
    await init_db()
    logger.info("数据库表结构初始化完成")
    await connect_redis()
    logger.info("Redis连接初始化完成")
    check_and_download_reranker_model()
    logger.info("重排序模型检查完成")
    await _ensure_test_user()


async def _ensure_test_user():
    """开箱即用：确保 test / 666666 账号存在。"""
    from sqlalchemy import select

    from app.db.db_config import AsyncSessionLocal

    async with AsyncSessionLocal() as db:
        result = await db.execute(select(User).where(User.username == "test"))
        if result.scalar_one_or_none() is None:
            db.add(User(
                uuid=User.generate_uuid(),
                username="test",
                email="test@example.com",
                telephone=None,
                hashed_password=hash_password("666666"),
                status=1,
            ))
            await db.commit()
            logger.info("测试用户已创建：test / 666666")
        else:
            logger.info("测试用户已存在：test")


@app.on_event("shutdown")
async def shutdown_event():
    await close_redis()
    logger.info("Redis连接已关闭")


if __name__ == "__main__":
    # 在 PyCharm 中直接右键运行 main.py 即可启动服务
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
