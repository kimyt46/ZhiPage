from fastapi import HTTPException
from fastapi.exceptions import RequestValidationError

from app.core.failed_response import (
    general_exception_handler,
    http_exception_handler,
    validation_exception_handler,
)


def register_exception_handlers(app):
    """注册全局异常处理器。"""
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, general_exception_handler)
