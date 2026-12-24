"""全局异常处理器：把 HTTPException / 参数校验错误 / 未捕获异常统一成 {code, message, data}。"""
import traceback

from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.logger_handler import logger

_HTTP_MESSAGES = {
    401: "请先登录或确保您的token有效",
    403: "无权限访问该接口",
    404: "接口不存在，请检查URL",
    405: "请求方法不支持，请检查请求方式",
    429: "请求过于频繁，请稍后再试",
}
_VALIDATION_MESSAGES = {"missing": "为必填项", "int_parsing": "应为整数类型", "float_parsing": "应为数字类型"}


async def http_exception_handler(request: Request, exc: HTTPException):
    message = _HTTP_MESSAGES.get(exc.status_code) or exc.detail
    logger.warning(f"HTTP异常: {exc.status_code} - {message} | {request.method} {request.url}")
    return JSONResponse(status_code=exc.status_code, content={"code": exc.status_code, "message": message, "data": None})


async def validation_exception_handler(request: Request, exc: RequestValidationError):
    parts = []
    for err in exc.errors():
        field = ".".join(str(x) for x in err["loc"] if x not in ("body", "query", "path")) or "请求参数"
        parts.append(f"字段「{field}」{_VALIDATION_MESSAGES.get(err['type'], err['msg'])}")
    message = "；".join(parts)
    logger.warning(f"参数校验异常: {message} | {request.method} {request.url}")
    return JSONResponse(status_code=400, content={"code": 400, "message": message, "data": None})


async def general_exception_handler(request: Request, exc: Exception):
    logger.error(f"未捕获异常: {exc}\n{traceback.format_exc()}")
    return JSONResponse(status_code=500, content={"code": 500, "message": "服务器内部错误，请稍后重试", "data": None})
