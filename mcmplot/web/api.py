# -*- coding: utf-8 -*-
"""API 路由（控制器层）。

职责边界
--------
* 只做：**解析请求 → 调服务 → 格式化响应**。
* 不写业务规则、不直接碰 DataFrame、不 import 绘图库。
* 所有入参在边界处校验；错误一律走全局处理器，控制器不写 try/except。
"""
from __future__ import annotations

import io
import os
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:  # pragma: no cover - 仅供类型检查
    from fastapi import Request

try:
    from fastapi import APIRouter, Depends, File, Header, Query, Request, UploadFile
    from fastapi.responses import Response

    _WEB_DEPS_OK = True
    _WEB_DEPS_ERROR: Optional[BaseException] = None
except ImportError as exc:  # pragma: no cover - 未安装 Web 依赖的环境
    # Web 是**可选层**：没装 fastapi 时本模块仍要能安全导入，
    # 否则 `mcmplot.cli` 里的其它子命令会一起被拖垮。
    _WEB_DEPS_OK = False
    _WEB_DEPS_ERROR = exc

    def _missing_marker(*args, **kwargs):
        """缺 Web 依赖时的占位：默认值求值不会炸。"""
        return None

    APIRouter = None  # type: ignore
    Depends = _missing_marker  # type: ignore
    File = _missing_marker  # type: ignore
    Header = _missing_marker  # type: ignore
    Query = _missing_marker  # type: ignore
    UploadFile = Any  # type: ignore
    Response = None  # type: ignore
    # FastAPI 靠 get_type_hints 解析注解，运行时必须能拿到 Request 这个名字
    Request = Any  # type: ignore

from .. import style
from ..charts.recommend import INTENTS
from .errors import BadRequest, PayloadTooLarge, Unauthorized
from .service import ChartService

if _WEB_DEPS_OK:
    router = APIRouter(prefix="/api", tags=["mcmplot"])
else:  # pragma: no cover
    class _NullRouter:
        """缺 Web 依赖时的替身：装饰器照常执行，只是不注册路由。

        这样本模块的函数定义不会因为 ``router`` 为 None 而在导入期崩掉，
        Web 层才能真正做到"可选"。
        """

        def _noop(self, *args, **kwargs):
            def wrap(fn):
                return fn
            return wrap

        get = post = delete = put = patch = _noop

    router = _NullRouter()  # type: ignore


def require_web_deps() -> None:
    """缺 Web 依赖时给出可执行的提示，而不是裸 ImportError。"""
    if _WEB_DEPS_OK:
        return
    raise ImportError(
        "Web 工作台需要额外依赖：pip install \"mcmplot[web]\""
        "（fastapi / uvicorn / python-multipart）")


def get_service(request: Request) -> ChartService:
    """从应用状态取服务实例（仓储已注入）。"""
    return request.app.state.service


def require_api_key(request: Request,
                    x_api_key: Optional[str] = Header(None)) -> None:
    """API Key 校验中间件依赖。"""
    settings = request.app.state.settings
    if not settings.requires_auth:
        return
    supplied = (x_api_key or "").strip()
    if not supplied or supplied != settings.api_key:
        raise Unauthorized("缺少或错误的 API Key；请在请求头 X-API-Key 中提供")


@router.get("/health", summary="健康检查")
def health(request: Request) -> Dict[str, Any]:
    """存活探针：不查外部依赖，只报告自身状态。"""
    return {
        "status": "ok",
        "service": "mcmplot-web",
        "version": _version(),
        "sessions": request.app.state.repo.count(),
    }


@router.get("/ready", summary="就绪探针")
def ready(request: Request) -> Dict[str, Any]:
    """就绪探针：确认绘图库可用。"""
    try:
        style.ensure()
    except Exception as exc:
        raise BadRequest("绘图库不可用：%s" % exc)
    return {"status": "ready", "intents": len(INTENTS)}


@router.get("/intents", summary="可用分析意图")
def intents(service: ChartService = Depends(get_service)) -> List[Dict[str, Any]]:
    return service.intents()


@router.get("/settings", summary="公开的运行配置")
def settings(request: Request) -> Dict[str, Any]:
    return request.app.state.settings.public_dict()


@router.post("/sessions", summary="上传数据并建立会话")
async def create_session(
    request: Request,
    file: UploadFile = File(...),
    service: ChartService = Depends(get_service),
    x_api_key: Optional[str] = Header(None),
) -> Dict[str, Any]:
    """接收 CSV 文件，返回会话 ID 与数据画像。"""
    require_api_key(request, x_api_key)
    settings = request.app.state.settings

    raw = await file.read()
    if len(raw) > settings.max_upload_bytes:
        raise PayloadTooLarge(
            "文件超过 %d MB 上限" % (settings.max_upload_bytes // (1024 * 1024)))
    if not raw.strip():
        raise BadRequest("上传的文件为空")

    frame = _parse_csv(raw)
    if len(frame) > settings.max_rows:
        raise PayloadTooLarge(
            "数据行数 %d 超过上限 %d" % (len(frame), settings.max_rows))

    session = service.create_session(file.filename or "upload.csv", frame)
    return {
        "session_id": session.id,
        "profile": service.profile_of(session),
    }


def _parse_csv(raw: bytes):
    """CSV 字节 → DataFrame。编码与分隔符的兜底都放在这里。"""
    import pandas as pd

    text = None
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise BadRequest("文件编码无法识别（尝试过 utf-8 / gb18030 / latin-1）")

    try:
        return pd.read_csv(io.StringIO(text))
    except pd.errors.EmptyDataError:
        raise BadRequest("CSV 没有内容（空文件或只有表头）")
    except Exception as exc:
        raise BadRequest("CSV 解析失败：%s" % exc)


@router.get("/sessions/{session_id}/profile", summary="查看数据画像")
def session_profile(
    session_id: str,
    service: ChartService = Depends(get_service),
) -> Dict[str, Any]:
    session = service.repo.get(session_id)
    return service.profile_of(session)


@router.post("/sessions/{session_id}/recommend", summary="按意图推荐图型")
def session_recommend(
    session_id: str,
    request: Request,
    intent: str = Query(..., description="分析意图，见 /api/intents"),
    top: int = Query(5, ge=1, le=20),
    service: ChartService = Depends(get_service),
    x_api_key: Optional[str] = Header(None),
) -> Dict[str, Any]:
    require_api_key(request, x_api_key)
    session = service.repo.get(session_id)
    body = _read_body(request)
    overrides = body.get("overrides")
    if overrides is not None and not isinstance(overrides, dict):
        raise BadRequest("overrides 必须是 JSON 对象（列名 → 角色）")
    recs = service.recommend(session, intent=intent, top=top,
                             overrides=overrides)
    return {"session_id": session_id, "intent": intent,
            "recommendations": recs,
            "notes": dict(session.notes)}


@router.get("/sessions/{session_id}/time_candidates",
            summary="疑似时间轴但被当数值的列")
def session_time_candidates(
    session_id: str,
    service: ChartService = Depends(get_service),
) -> Dict[str, Any]:
    """提示用户：哪些列可能是年份/月份时间轴。

    推荐器只认紧凑日期格式与真正的 datetime 列，
    ``year=2020`` 这种年份整数会被当成数值指标。
    """
    session = service.repo.get(session_id)
    from .roles import detect_ordinal_time
    candidates = detect_ordinal_time(list(session.profile.columns),
                                     session.frame)
    return {"session_id": session_id, "candidates": candidates}


@router.post("/sessions/{session_id}/plan", summary="成图方案（主图+辅助图）")
def session_plan(
    session_id: str,
    request: Request,
    intent: str = Query(..., description="分析意图"),
    top: int = Query(5, ge=1, le=20),
    main: Optional[str] = Query(None, description="指定主图函数名"),
    service: ChartService = Depends(get_service),
    x_api_key: Optional[str] = Header(None),
) -> Dict[str, Any]:
    require_api_key(request, x_api_key)
    session = service.repo.get(session_id)
    return service.plan(session, intent=intent, top=top, main=main)


@router.post("/sessions/{session_id}/render", summary="渲染一张图")
def session_render(
    session_id: str,
    request: Request,
    chart: str = Query(..., description="图型函数名"),
    title: Optional[str] = Query(None, description="图标题（建议放 body，避免 URL 编码）"),
    service: ChartService = Depends(get_service),
    x_api_key: Optional[str] = Header(None),
) -> Dict[str, Any]:
    """渲染并返回审查结论；图片本体走 /figures 端点下载。

    ``title`` 优先取 JSON body（``{"title": "销售趋势"}``），
    查询参数作为兼容回退——**中文标题不要放 URL**，
    未编码的非 ASCII 字节会让 HTTP 请求行本身失效。
    """
    require_api_key(request, x_api_key)
    session = service.repo.get(session_id)
    body = _read_body(request)
    roles = body.get("roles")
    if roles is None:
        roles = {}
    elif not isinstance(roles, dict):
        raise BadRequest("roles 必须是 JSON 对象（列名 → 列名）")
    final_title = body.get("title") or title
    if final_title is not None:
        final_title = str(final_title)[:120]

    result = service.render(session, chart=chart, roles=roles or None,
                             title=final_title)
    return {
        "session_id": session_id,
        "chart": result["chart"],
        "findings": result["findings"],
        "has_error": result["has_error"],
        "png_url": "/api/sessions/%s/figures/%s.png" % (session_id, result["chart"]),
        "pdf_url": "/api/sessions/%s/figures/%s.pdf" % (session_id, result["chart"]),
    }


def _read_body(request: Request) -> Dict[str, Any]:
    """读取请求体（JSON 对象，可为空）。"""
    try:
        raw = request.state.raw_body
    except AttributeError:
        raw = b""
    if not raw:
        return {}
    import json
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception:
        raise BadRequest("请求体必须是 JSON 对象")
    if not isinstance(payload, dict):
        raise BadRequest("请求体必须是 JSON 对象")
    return payload

def _read_roles(request: Request) -> Dict[str, Any]:
    """读取请求体里的列名角色覆写（保留给未来按角色分派的服务层调用）。"""
    body = _read_body(request)
    roles = body.get("roles")
    if roles is None:
        return {}
    if not isinstance(roles, dict):
        raise BadRequest("roles 必须是 JSON 对象（列名 → 列名）")
    return roles


@router.get("/sessions/{session_id}/figures/{chart}.{kind}",
            summary="下载已渲染的图")
def download_figure(
    session_id: str,
    chart: str,
    kind: str,
    service: ChartService = Depends(get_service),
) -> Response:
    session = service.repo.get(session_id)
    data = service.render_bytes(session, chart, kind)
    media = "image/png" if kind == "png" else "application/pdf"
    filename = "%s.%s" % (chart, kind)
    return Response(
        content=data,
        media_type=media,
        headers={"Content-Disposition": 'attachment; filename="%s"' % filename},
    )


@router.delete("/sessions/{session_id}", summary="删除会话")
def delete_session(
    session_id: str,
    request: Request,
    service: ChartService = Depends(get_service),
    x_api_key: Optional[str] = Header(None),
) -> Dict[str, Any]:
    require_api_key(request, x_api_key)
    service.repo.get(session_id)   # 不存在则抛 NotFound
    service.repo.delete(session_id)
    return {"deleted": session_id}


# ------------------------------------------------------------------ 图集装配

@router.get("/sessions/{session_id}/figurebook", summary="查看图集清单")
def book_list(
    session_id: str,
    service: ChartService = Depends(get_service),
) -> Dict[str, Any]:
    return service.book_list(service.repo.get(session_id))


@router.post("/sessions/{session_id}/figurebook/add", summary="加入图集")
def book_add(
    session_id: str,
    request: Request,
    chart: str = Query(..., description="已渲染的图型名"),
    service: ChartService = Depends(get_service),
    x_api_key: Optional[str] = Header(None),
) -> Dict[str, Any]:
    require_api_key(request, x_api_key)
    body = _read_body(request)
    return service.book_add(
        service.repo.get(session_id), chart=chart,
        caption=str(body.get("caption") or chart),
        label=body.get("label"),
        width=body.get("width", 0.85),
    )


@router.post("/sessions/{session_id}/figurebook/remove", summary="移出图集")
def book_remove(
    session_id: str,
    request: Request,
    chart: str = Query(..., description="图型名"),
    service: ChartService = Depends(get_service),
    x_api_key: Optional[str] = Header(None),
) -> Dict[str, Any]:
    require_api_key(request, x_api_key)
    return service.book_remove(service.repo.get(session_id), chart)


@router.post("/sessions/{session_id}/figurebook/caption", summary="改图题")
def book_caption(
    session_id: str,
    request: Request,
    chart: str = Query(..., description="图型名"),
    service: ChartService = Depends(get_service),
    x_api_key: Optional[str] = Header(None),
) -> Dict[str, Any]:
    require_api_key(request, x_api_key)
    body = _read_body(request)
    caption = str(body.get("caption") or "")
    session = service.repo.get(session_id)
    return session.figurebook.set_caption(chart, caption).to_dict()


@router.post("/sessions/{session_id}/figurebook/reorder", summary="调整图序")
def book_reorder(
    session_id: str,
    request: Request,
    service: ChartService = Depends(get_service),
    x_api_key: Optional[str] = Header(None),
) -> Dict[str, Any]:
    require_api_key(request, x_api_key)
    body = _read_body(request)
    charts = body.get("charts")
    if not isinstance(charts, list) or not all(isinstance(c, str) for c in charts):
        raise BadRequest("charts 必须是图型名字符串数组")
    session = service.repo.get(session_id)
    session.figurebook.reorder(charts)
    return service.book_list(session)


@router.post("/sessions/{session_id}/figurebook/build", summary="装配图集")
def book_build(
    session_id: str,
    request: Request,
    language: str = Query("cn", description="cn 或 en"),
    service: ChartService = Depends(get_service),
    x_api_key: Optional[str] = Header(None),
) -> Dict[str, Any]:
    require_api_key(request, x_api_key)
    body = _read_body(request)
    return service.book_build(
        service.repo.get(session_id), language=language,
        title=str(body.get("title") or ""),
        author=str(body.get("author") or ""),
        abstract=str(body.get("abstract") or ""),
        append_index=bool(body.get("append_index", False)),
    )


@router.get("/sessions/{session_id}/figurebook/{kind}.tex", summary="下载 LaTeX 产物")
def book_tex(
    session_id: str,
    kind: str,
    service: ChartService = Depends(get_service),
) -> Response:
    if kind not in ("fragment", "document"):
        raise BadRequest("kind 只能是 fragment 或 document")
    data = service.book_artifact(service.repo.get(session_id), kind)
    filename = "figures.tex" if kind == "fragment" else "paper.tex"
    return Response(content=data, media_type="application/octet-stream",
                    headers={"Content-Disposition":
                             'attachment; filename="%s"' % filename})


@router.post("/sessions/{session_id}/figurebook/compile", summary="编译图集 PDF")
def book_compile(
    session_id: str,
    request: Request,
    service: ChartService = Depends(get_service),
    x_api_key: Optional[str] = Header(None),
) -> Dict[str, Any]:
    require_api_key(request, x_api_key)
    return service.book_compile(service.repo.get(session_id))


@router.get("/sessions/{session_id}/figurebook/paper.pdf", summary="下载图集 PDF")
def book_pdf(
    session_id: str,
    service: ChartService = Depends(get_service),
) -> Response:
    session = service.repo.get(session_id)
    outdir = session.figurebook.workdir
    path = os.path.join(outdir, "paper.pdf")
    if not os.path.exists(path):
        raise NotFound("尚未编译出 PDF；先调用 /figurebook/compile")
    with open(path, "rb") as fh:
        data = fh.read()
    return Response(content=data, media_type="application/pdf",
                    headers={"Content-Disposition":
                             'attachment; filename="figurebook.pdf"'})


def _version() -> str:
    try:
        from .. import __version__
        return __version__
    except Exception:
        return "unknown"
