# -*- coding: utf-8 -*-
"""类型化错误体系：库层错误 → HTTP 语义的唯一映射点。

规则
----
* 每类错误带稳定 ``code``（前端据此做分支，不解析文案）与 ``status``。
* 客户端只看到 ``{"error": {"code", "message"}}``，**不含**堆栈或内部细节。
* 库层抛出的 ``ValueError``（用户数据不合法）映射为 422，
  不会被误报成服务端故障 500。
"""
from __future__ import annotations

from typing import Any, Dict, Optional

__all__ = [
    "WebError", "BadRequest", "NotFound", "Unauthorized",
    "PayloadTooLarge", "Conflict", "LibraryError",
]


class WebError(Exception):
    """所有可预期错误的基类。"""

    code = "error"
    status = 400

    def __init__(self, message: str, *, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_payload(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "error": {"code": self.code, "message": self.message}}
        if self.details:
            payload["error"]["details"] = self.details
        return payload


class BadRequest(WebError):
    """请求本身不合法（参数缺失、类型不对）。"""

    code = "bad_request"
    status = 400


class NotFound(WebError):
    """资源不存在（会话过期、图型不存在）。"""

    code = "not_found"
    status = 404


class Unauthorized(WebError):
    """缺少或错误的 API Key。"""

    code = "unauthorized"
    status = 401


class PayloadTooLarge(WebError):
    """上传体积或行数超限。"""

    code = "payload_too_large"
    status = 413


class Conflict(WebError):
    """资源状态冲突（如会话已满且无法淘汰）。"""

    code = "conflict"
    status = 409


class LibraryError(WebError):
    """绘图库在处理请求时抛出的错误。

    库层的消息本身已是中文且可执行（例如"至少需要 3 个有限值"），
    这里原样透传给前端——**不翻译、不截断**，因为文案里带着阈值与实测值，
    正是用户排查问题需要的信息。
    """

    code = "library_error"
    status = 422
