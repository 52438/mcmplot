# -*- coding: utf-8 -*-
"""FastAPI 应用装配。

按功能组织的结构
----------------
``config`` 配置 → ``errors`` 类型化错误 → ``logging_setup`` 结构化日志
→ ``repository`` 仓储 → ``service`` 业务 → ``api`` 控制器 → 本文件装配。

生产加固清单（本文件已落地）
--------------------------
* 集中配置 + 启动时校验（失败即退出）
* 类型化错误 + 全局处理器（客户端只见 ``{error:{code,message}}``）
* 结构化 JSON 日志 + 请求 ID 贯穿
* 边界输入校验（上传体积/行数/列名白名单）
* 安全响应头 + 显式 CORS 来源（禁通配符）
* ``/health`` 与 ``/ready`` 健康检查
* 优雅停机： lifespan 关闭时清理会话与图形资源
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:  # pragma: no cover - 仅供类型检查
    from fastapi import FastAPI, Request

from .api import require_web_deps, router
from .config import Settings, load_settings
from .errors import WebError
from .logging_setup import bind_request_id, get_logger, setup_logging
from .repository import SessionRepository
from .service import ChartService

__all__ = ["create_app", "run", "missing_web_dependency"]

log = get_logger("mcmplot.web")

_STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


def missing_web_dependency(exc: Optional[BaseException] = None) -> str:
    """没装 Web 依赖时给用户的一句话说明。"""
    return ("Web 工作台需要额外依赖：pip install \"mcmplot[web]\""
            "（fastapi / uvicorn / python-multipart）")

# 全部响应都带上这些头。取值偏保守，兼容论文排版工具的 iframe 嵌入。
_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "SAMEORIGIN",
    "Referrer-Policy": "no-referrer",
    "X-Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data: blob:; "
        "style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'"),
}


class _NoCacheStaticFiles:
    """给静态资源加上 ``no-store``，避免浏览器缓存旧版前端。

    真正的 StaticFiles 要到 fastapi 可用时才拿得到，所以这里做成
    一个工厂：``_static_files_class()`` 在有依赖时返回带缓存头的子类，
    没依赖时返回 None（调用方据此跳过挂载）。
    """

    @staticmethod
    def build(directory: str):
        """返回**实例**（不是类）。

        ``app.mount`` 把第二个参数当 ASGI 应用直接调用——传类会被当成
        构造函数调用，新版 Starlette 下报
        ``StaticFiles.__init__() takes 1 positional argument but 4 were given``，
        表现为静态资源全 500（页面脚本加载不到、交互全失效）。
        """
        from fastapi.staticfiles import StaticFiles

        class _Impl(StaticFiles):
            def file_response(self, *args, **kwargs):  # type: ignore[override]
                response = super().file_response(*args, **kwargs)
                response.headers["Cache-Control"] = "no-store, must-revalidate"
                return response

        return _Impl(directory=directory)


def create_app(settings: Optional[Settings] = None) -> "FastAPI":
    """创建 FastAPI 应用。传入 settings 可覆盖环境变量（测试用）。"""
    # 先检查依赖再导入：缺依赖时给可执行提示，而不是裸 ImportError
    require_web_deps()
    from fastapi import FastAPI
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import FileResponse, JSONResponse

    cfg = settings or load_settings()
    setup_logging(cfg.log_level)

    repo = SessionRepository(ttl=cfg.session_ttl, max_sessions=cfg.max_sessions)
    service = ChartService(repo)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log.info("服务启动", extra={"extra_fields": {
            "host": cfg.host, "port": cfg.port, "auth": cfg.requires_auth}})
        yield
        repo.purge()
        try:
            import matplotlib.pyplot as plt
            plt.close("all")
        except Exception:
            pass
        log.info("服务已停止")

    app = FastAPI(
        title="mcmplot Web 工作台",
        description="上传数据 → 图型推荐 → 出图 → 体检，"
                    "把 mcmplot 的能力开放为可交互界面。",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.repo = repo
    app.state.service = service

    # ---- 中间件 ----

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        """请求 ID、耗时日志、请求体缓存、安全头。"""
        rid = bind_request_id(request.headers.get("X-Request-ID"))
        request.state.request_id = rid
        started = time.perf_counter()

        # 缓存请求体：POST 的 JSON 覆写参数需要在控制器里读到
        body = b""
        if request.method in ("POST", "PUT", "PATCH"):
            raw = await request.body()
            body = raw
            request.state.raw_body = body

        try:
            response = await call_next(request)
        except WebError as exc:
            response = JSONResponse(status_code=exc.status, content=exc.to_payload())
        except Exception as exc:  # 兜底：绝不把堆栈泄给客户端
            log.error("未处理异常 %s: %s" % (type(exc).__name__, exc),
                      extra={"extra_fields": {"path": request.url.path}})
            response = JSONResponse(
                status_code=500,
                content={"error": {"code": "internal_error",
                                   "message": "服务内部错误，请查看服务端日志"}})

        elapsed = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = rid
        for key, value in _SECURITY_HEADERS.items():
            response.headers.setdefault(key, value)
        log.info("%s %s -> %d" % (request.method, request.url.path,
                                  response.status_code),
                 extra={"extra_fields": {"ms": round(elapsed, 1), "rid": rid}})
        return response

    # ---- CORS（显式来源，禁通配符）----
    cors = cfg.cors_config
    if cors:
        from fastapi.middleware.cors import CORSMiddleware
        app.add_middleware(CORSMiddleware, **cors)

    # ---- 异常处理器 ----

    @app.exception_handler(WebError)
    async def handle_web_error(request: Request, exc: WebError):
        return JSONResponse(status_code=exc.status, content=exc.to_payload())

    @app.exception_handler(RequestValidationError)
    async def handle_validation(request: Request, exc: RequestValidationError):
        """Pydantic 校验失败 → 400，并保留字段级细节。"""
        details = [{"field": ".".join(str(x) for x in err.get("loc", [])[1:]),
                    "message": err.get("msg", "")}
                   for err in exc.errors()]
        first = details[0]["message"] if details else "请求参数不合法"
        return JSONResponse(
            status_code=400,
            content={"error": {"code": "validation_error",
                               "message": first, "details": details}})

    # ---- 路由与静态资源 ----

    app.include_router(router)

    if os.path.isdir(_STATIC_DIR):
        @app.get("/", include_in_schema=False)
        async def index():
            return FileResponse(os.path.join(_STATIC_DIR, "index.html"),
                                headers={"Cache-Control": "no-store"})

        # 静态资源禁用缓存：前端是单页应用，JS 改了但浏览器拿旧版会
        # 让人以为"改了没生效"（实测踩到过一次：Chrome 缓存了旧 app.js，
        # 新加的角色编辑项根本没出现）。生产环境若要长缓存，
        # 应对文件名做版本化（app.<hash>.js）而不是靠缓存头。
        app.mount("/static", _NoCacheStaticFiles.build(_STATIC_DIR),
                  name="static")

    return app


def run(host: Optional[str] = None, port: Optional[int] = None) -> None:
    """启动开发服务器（阻塞）。"""
    import uvicorn

    cfg = load_settings()
    uvicorn.run(
        create_app(cfg),
        host=host or cfg.host,
        port=port or cfg.port,
        log_config=None,        # 用我们自己的 JSON 日志
        access_log=False,
    )
