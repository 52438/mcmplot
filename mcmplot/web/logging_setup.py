# -*- coding: utf-8 -*-
"""结构化 JSON 日志 + 请求 ID 贯穿。

要点
----
* 每条日志是一个 JSON 对象，便于机器聚合与检索。
* **不记录**密码、令牌、上传文件内容；只记录长度与文件名。
* 请求 ID 由客户端 ``X-Request-ID`` 传入或服务端生成，
  贯穿该请求的全部日志与错误响应，方便前后端对账。
"""
from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from contextvars import ContextVar
from typing import Any, Dict, Optional

__all__ = ["setup_logging", "get_logger", "request_id_var", "new_request_id",
           "bind_request_id", "JsonFormatter"]

# 当前请求 ID；ContextVar 在线程/协程间各自隔离。
request_id_var: ContextVar[str] = ContextVar("mcmplot_request_id", default="")

_SENSITIVE = ("password", "token", "secret", "apikey", "api_key",
               "authorization", "cookie")


class JsonFormatter(logging.Formatter):
    """把日志记录格式化成一行 JSON。"""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        rid = getattr(record, "request_id", "") or request_id_var.get()
        if rid:
            payload["request_id"] = rid
        for key, value in getattr(record, "extra_fields", {}).items():
            if any(s in key.lower() for s in _SENSITIVE):
                continue
            payload[key] = value
        if record.exc_info and record.exc_info[0] is not None:
            payload["exc_type"] = record.exc_info[0].__name__
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(level: str = "INFO") -> None:
    """配置根 logger 输出 JSON 到 stdout。重复调用只生效一次。"""
    root = logging.getLogger()
    for old in list(root.handlers):
        if isinstance(old.formatter, JsonFormatter):
            return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))


def get_logger(name: str = "mcmplot.web") -> logging.Logger:
    return logging.getLogger(name)


def new_request_id() -> str:
    return uuid.uuid4().hex[:16]


def bind_request_id(rid: Optional[str]) -> str:
    """把请求 ID 绑定到当前上下文，返回最终生效的 ID。"""
    value = (rid or "").strip() or new_request_id()
    # 限制长度与字符集，避免日志注入
    value = "".join(ch for ch in value if ch.isalnum() or ch in "-_")[:64]
    if not value:
        value = new_request_id()
    request_id_var.set(value)
    return value
