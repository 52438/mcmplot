# -*- coding: utf-8 -*-
"""Web 服务配置：全部来自环境变量，启动时集中校验，失败即快速退出。

设计约束
--------
* **不设默认值的主机/端口**：主机必须显式给出，避免误绑到 0.0.0.0
  把内网可达的接口暴露出去。开发时用 ``MCMPLOT_WEB_HOST=127.0.0.1``。
* **密钥只出现在环境变量**：API Key 不写进仓库，``.env`` 由使用者自建。
* **CORS 用显式来源**：默认只允许本机来源；生产必须显式配置，
  绝不使用 ``*``（带 Cookie/Authorization 时通配会被浏览器拒绝，
  且属于配置错误而非特性）。

环境变量清单见 :data:`ENV_VARS`，``mcmplot web --print-env`` 可打印。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

__all__ = ["Settings", "load_settings", "ENV_VARS", "ConfigError"]


class ConfigError(ValueError):
    """配置不合法。启动时抛出即为快速失败。"""


ENV_VARS: Tuple[Tuple[str, str, str], ...] = (
    ("MCMPLOT_WEB_HOST", "127.0.0.1",
     "监听地址；生产环境请显式指定，不要用 0.0.0.0 暴露到内网"),
    ("MCMPLOT_WEB_PORT", "8765", "监听端口"),
    ("MCMPLOT_WEB_API_KEY", "（空）",
     "访问密钥；设置后所有 /api/* 请求需带 X-API-Key 头。留空表示本地免密"),
    ("MCMPLOT_WEB_CORS_ORIGINS", "http://127.0.0.1:8765,http://localhost:8765",
     "允许的跨域来源，逗号分隔；显式列举，禁止用 *"),
    ("MCMPLOT_WEB_SESSION_TTL", "3600",
     "会话有效期（秒）；超时的内存数据会被清理"),
    ("MCMPLOT_WEB_MAX_SESSIONS", "32", "内存中最多保留的会话数，超出淘汰最旧的"),
    ("MCMPLOT_WEB_MAX_UPLOAD_MB", "32", "单次上传 CSV 的体积上限（MB）"),
    ("MCMPLOT_WEB_MAX_ROWS", "200000", "单次上传 CSV 的最大行数"),
    ("MCMPLOT_WEB_LOG_LEVEL", "INFO", "日志级别：DEBUG/INFO/WARNING/ERROR"),
)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError("%s 必须是整数，当前为 %r" % (name, raw)) from exc
    if value <= 0:
        raise ConfigError("%s 必须为正整数，当前为 %d" % (name, value))
    return value


def _env_list(name: str, default: str) -> List[str]:
    raw = os.environ.get(name)
    if raw is None:
        raw = default
    items = [x.strip() for x in raw.split(",") if x.strip()]
    if "*" in items:
        raise ConfigError(
            "%s 不允许使用通配符 *；请显式列出允许的来源" % name)
    return items


@dataclass(frozen=True)
class Settings:
    """已校验的运行配置。"""

    host: str
    port: int
    api_key: Optional[str]
    cors_origins: List[str] = field(default_factory=list)
    session_ttl: int = 3600
    max_sessions: int = 32
    max_upload_bytes: int = 32 * 1024 * 1024
    max_rows: int = 200_000
    log_level: str = "INFO"

    @property
    def requires_auth(self) -> bool:
        return bool(self.api_key)

    @property
    def cors_config(self) -> dict:
        """CORS 配置；未配置来源时返回空字典（不放行跨域）。"""
        if not self.cors_origins:
            return {}
        return {
            "allow_origins": list(self.cors_origins),
            "allow_credentials": True,
            "allow_methods": ["GET", "POST", "OPTIONS"],
            "allow_headers": ["Content-Type", "X-API-Key", "X-Request-ID"],
        }

    def public_dict(self) -> dict:
        """可安全暴露给前端的信息（**不含** api_key）。"""
        return {
            "host": self.host,
            "port": self.port,
            "requires_auth": self.requires_auth,
            "cors_origins": list(self.cors_origins),
            "session_ttl": self.session_ttl,
            "max_upload_mb": self.max_upload_bytes // (1024 * 1024),
            "max_rows": self.max_rows,
        }


def load_settings() -> Settings:
    """从环境变量读取并校验配置。任何不合法项都在启动时抛错。"""
    host = os.environ.get("MCMPLOT_WEB_HOST", "").strip()
    if not host:
        raise ConfigError(
            "必须设置 MCMPLOT_WEB_HOST（建议 127.0.0.1）；"
            "本服务会执行用户提交的绘图代码，默认不监听任何地址更安全")

    port_raw = os.environ.get("MCMPLOT_WEB_PORT", "8765").strip()
    try:
        port = int(port_raw)
    except ValueError as exc:
        raise ConfigError("MCMPLOT_WEB_PORT 必须是整数，当前为 %r" % port_raw) from exc
    if not (1 <= port <= 65535):
        raise ConfigError("MCMPLOT_WEB_PORT 必须在 1..65535，当前为 %d" % port)

    api_key = os.environ.get("MCMPLOT_WEB_API_KEY", "").strip() or None

    level = os.environ.get("MCMPLOT_WEB_LOG_LEVEL", "INFO").strip().upper()
    if level not in ("DEBUG", "INFO", "WARNING", "ERROR"):
        raise ConfigError(
            "MCMPLOT_WEB_LOG_LEVEL 只能是 DEBUG/INFO/WARNING/ERROR，当前为 %r" % level)

    max_mb = _env_int("MCMPLOT_WEB_MAX_UPLOAD_MB", 32)
    return Settings(
        host=host,
        port=port,
        api_key=api_key,
        cors_origins=_env_list(
            "MCMPLOT_WEB_CORS_ORIGINS",
            "http://127.0.0.1:%d,http://localhost:%d" % (port, port)),
        session_ttl=_env_int("MCMPLOT_WEB_SESSION_TTL", 3600),
        max_sessions=_env_int("MCMPLOT_WEB_MAX_SESSIONS", 32),
        max_upload_bytes=max_mb * 1024 * 1024,
        max_rows=_env_int("MCMPLOT_WEB_MAX_ROWS", 200_000),
        log_level=level,
    )
