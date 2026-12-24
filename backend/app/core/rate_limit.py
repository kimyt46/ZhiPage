"""限流依赖（固定窗口计数，Redis 存储）。通过环境变量 RATE_LIMIT_ENABLED=false 可一键关闭。"""
import os

from fastapi import HTTPException, Request

from app.db.redis_config import connect_redis


def rate_limit(limit: int = 1, window: int = 60):
    """返回 FastAPI 依赖：同一 IP 在 window 秒内最多 limit 次请求。"""
    async def dependency(request: Request):
        if os.getenv("RATE_LIMIT_ENABLED", "true").lower() != "true":
            return

        client_ip = request.client.host if request.client else None
        if not client_ip:
            client_ip = request.headers.get("X-Forwarded-For", "").split(",")[0].strip() or "unknown"
        key = f"rate_limit:aichat:{client_ip}"

        redis = await connect_redis()
        current = int(await redis.get(key) or 0)
        if current >= limit:
            raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")
        if current == 0:
            await redis.setex(key, window, 1)
        else:
            await redis.incr(key)

    return dependency
