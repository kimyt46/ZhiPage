"""Redis 异步客户端与简单的字符串 / JSON 缓存工具（连接信息读 .env）。"""
import json
import os
from typing import Any

import redis.asyncio as redis
from dotenv import load_dotenv

load_dotenv()

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("REDIS_DB", "0"))

# 全局 Redis 客户端（首次 connect_redis 时创建）
redis_client = None


async def connect_redis():
    global redis_client
    if redis_client is None:
        redis_client = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=REDIS_DB,
            decode_responses=True,
        )
    return redis_client


async def close_redis():
    global redis_client
    if redis_client:
        await redis_client.aclose()
        redis_client = None


async def check_redis_connection() -> bool:
    try:
        client = await connect_redis()
        await client.ping()
        return True
    except Exception as e:
        print(f"Redis连接失败: {e}")
        return False


async def set_redis_cache(key: str, value: Any, expire: int = 3600) -> bool:
    """写入缓存：str 直接存，dict/list 存 JSON，其余转字符串。"""
    try:
        client = await connect_redis()
        if isinstance(value, str):
            await client.set(key, value, ex=expire)
        elif isinstance(value, (dict, list)):
            await client.set(key, json.dumps(value, ensure_ascii=False), ex=expire)
        else:
            await client.set(key, str(value), ex=expire)
        return True
    except Exception as e:
        print(f"设置redis缓存失败: {e}")
        return False
