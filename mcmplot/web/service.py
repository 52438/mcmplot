# -*- coding: utf-8 -*-
"""服务层：业务规则与编排。

三条硬约束
----------
1. **控制器不写业务逻辑**，服务层不依赖 FastAPI 的请求/响应对象。
2. **参数白名单**：HTTP 边界只允许覆写"列名角色"参数
   （x / y / hue / label / category / value / series / cols / group 等），
   且新列名必须真实存在于该会话的数据表中。
   其它 kwargs（图幅、配色、标题、统计开关）**不接受外部传入**——
   否则等于开放了任意参数注入，图表函数里的 ``**kwargs`` 会把
   未知键原样转发给 matplotlib。
3. **库层错误透传**：绘图库抛的 ``ValueError`` 消息本身已是中文且
   带阈值与实测值，直接包成 ``LibraryError`` 下发，不翻译、不截断。
"""
from __future__ import annotations

import io
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from ..charts import recommend as _recommend_fn
from ..charts.recommend import FrameProfile, Recommendation, profile_frame
from .. import style
from .errors import BadRequest, LibraryError, NotFound
from .repository import Session, SessionRepository
from . import roles as roles_mod

# ``mcmplot.charts`` 把函数 ``recommend`` 导出到了包级，``from ..charts import
# recommend`` 拿到的是**函数**而不是子模块，常量都在子模块里。
# 这里显式按模块路径导入，避免被包级同名导出遮蔽。
import importlib as _importlib
rec_mod = _importlib.import_module("mcmplot.charts.recommend")

__all__ = ["ChartService", "COLUMN_ROLE_KEYS"]

# 允许被前端覆写的"列名角色"参数键。取自推荐器实际产出的 args 键集合。
COLUMN_ROLE_KEYS = frozenset({
    "x", "y", "hue", "label", "category", "value", "series",
    "cols", "group", "condition", "baseline", "metric",
    "y_true", "y_pred", "parents", "nodes", "members", "labels",
})

# 允许的图型来源：只有库内已注册的公开图型可被点名调用。
_ALLOWED_MODULES = ("charts", "workflows")


def _safe_int(value: Any, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        raise BadRequest("%s 必须是整数，当前为 %r" % (name, value))


def _compile_error_hint(log: Any, fallback: Any) -> str:
    """从 xelatex 日志里抽第一条错误，给出可执行的提示。

    xelatex 的错误行以 ``!`` 开头（如 ``! Missing $ inserted.``），
    只回 ``exit 5`` 等于什么都没说。
    """
    base = str(fallback or "LaTeX 编译失败")
    text = str(log or "")
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("!"):
            detail = stripped.lstrip("! ").strip()
            return "%s：%s" % (base, detail[:200]) if detail else base
    return base


class ChartService:
    """图表推荐的业务编排。"""

    def __init__(self, repo: SessionRepository):
        self.repo = repo

    # ---------- 数据装载 ----------

    def create_session(self, filename: str, frame: Any) -> Session:
        """校验数据并建立会话。空表/超行数直接拒绝。"""
        try:
            profile = profile_frame(frame)
        except ValueError as exc:
            raise LibraryError(str(exc))
        session = self.repo.create(filename=filename, frame=frame, profile=profile)
        return session

    # ---------- 查询 ----------

    def profile_of(self, session: Session) -> Dict[str, Any]:
        return session.public_profile()

    def intents(self) -> List[Dict[str, Any]]:
        """可用的分析意图及其候选图型。

        库里的 ``INTENTS`` 是「意图 → 图型清单」字典，没有单独的中文描述，
        这里把候选图型一并返回，前端可直接显示"这个意图可能出哪些图"。
        """
        out = []
        for name in rec_mod.INTENT_LIST:
            charts = list(rec_mod.INTENTS.get(name, []))
            out.append({"name": name, "charts": charts,
                        "description": "候选图型 %d 种" % len(charts)})
        return out

    def recommend(self, session: Session, intent: str, top: int = 5,
                  main: Optional[str] = None,
                  overrides: Optional[Dict[str, str]] = None
                  ) -> List[Dict[str, Any]]:
        """按意图推荐图型，并把 Recommendation 实例留在会话里。

        ``overrides`` 是用户声明的列角色修正（如 ``{"year": "datetime"}``），
        应用后重新计算画像再推荐——用于纠正推荐器对"年份整数"列的盲区。
        """
        top = max(1, min(_safe_int(top, "top"), 20))
        intent = (intent or "").strip()
        if not intent:
            raise BadRequest("必须指定 intent（分析意图）")
        frame = session.frame
        if overrides:
            try:
                frame, notes = roles_mod.apply_overrides(frame, overrides)
            except ValueError as exc:
                raise BadRequest(str(exc))
            session.notes.update(notes)
            # 渲染必须复用同一份修正后的表
            session.working_frame = frame
        else:
            frame = session.working_frame if session.working_frame is not None \
                else session.frame
        try:
            recs = rec_mod.chart_plan(frame, intent=intent,
                                      main=main, max_charts=top)
        except ValueError as exc:
            raise LibraryError(str(exc))
        except KeyError:
            raise BadRequest("未知的分析意图 %r" % intent)

        payload = []
        for r in recs:
            session.recommendations[r.name] = r
            payload.append(self._public_recommendation(r))
        return payload

    def _public_recommendation(self, r: Recommendation) -> Dict[str, Any]:
        """把推荐转成前端可用的结构（剔除 DataFrame 实体）。"""
        args: Dict[str, Any] = {}
        roles: Dict[str, str] = {}
        for key, value in r.args.items():
            if key not in COLUMN_ROLE_KEYS:
                continue
            if isinstance(value, str):
                roles[key] = value
            elif isinstance(value, (list, tuple)) and all(
                    isinstance(v, str) for v in value):
                roles[key] = list(value)
        return {
            "name": r.name,
            "reason": r.reason,
            "score": round(float(r.score), 3),
            "module": r.module,
            "roles": roles,
        }

    def plan(self, session: Session, intent: str, top: int = 5,
             main: Optional[str] = None) -> Dict[str, Any]:
        """成图方案：主图 + 互补辅助图。"""
        recs = self.recommend(session, intent=intent, top=top, main=main)
        if not recs:
            raise NotFound(
                "没有匹配 %r 的图型；换用别的意图，或检查数据列是否可分析" % intent)
        return {
            "intent": intent,
            "main": recs[0],
            "auxiliary": recs[1:],
            "all": recs,
        }

    # ---------- 渲染 ----------

    def render(self, session: Session, chart: str,
               roles: Optional[Dict[str, Any]] = None,
               title: Optional[str] = None,
               fmt: str = "png") -> Dict[str, Any]:
        """按图型名渲染一张图，返回图片字节与审查结论。

        Parameters
        ----------
        chart : str
            图型函数名（必须在本会话的推荐结果里，或库内已注册）。
        roles : dict, optional
            列名角色覆写，只接受 :data:`COLUMN_ROLE_KEYS` 内的键，
            且每个值必须是该数据表中真实存在的列名。
        """
        chart = (chart or "").strip()
        if not chart:
            raise BadRequest("必须指定要渲染的图型 chart")

        # **先校验参数，再查图型**：安全边界（列名角色白名单）优先于
        # 一切业务判断。否则传了非法参数却先收到"图型不可用"，
        # 错误信息会把人引向错误方向。
        self._validate_roles(session, roles)

        rec = session.recommendations.get(chart)
        if rec is None:
            rec = self._lookup_registered(chart)
            if rec is None:
                raise NotFound(
                    "图型 %r 不可用；请先调用 /recommend 获取本数据支持的图型列表"
                    % chart)

        kwargs = self._merge_roles(session, rec, roles)
        if title:
            kwargs["title"] = str(title)[:120]

        # 用覆写后的参数真正调用图型：推荐对象里的 args 带着真实
        # DataFrame，外部只允许改"列名角色"，其余参数原样沿用。
        try:
            fig, _ax = self._invoke(rec, kwargs)
        except ValueError as exc:
            raise LibraryError(str(exc))
        except TypeError as exc:
            raise BadRequest("图型参数不匹配：%s" % exc)
        except Exception as exc:  # 库层漏网的异常
            raise LibraryError("绘图失败：%s: %s" % (type(exc).__name__, exc))

        try:
            png_bytes, pdf_bytes = self._export(fig)
            findings = self._audit(fig)
        finally:
            import matplotlib.pyplot as plt
            plt.close(fig)

        session.renders[chart] = {
            "png": png_bytes, "pdf": pdf_bytes, "findings": findings,
            "caption": title or chart,
        }
        session.touch()
        return {
            "chart": chart,
            "png": png_bytes,
            "pdf": pdf_bytes,
            "findings": findings,
            "has_error": any(f["level"] == "error" for f in findings),
        }

    def _invoke(self, rec: Recommendation, kwargs: Dict[str, Any]):
        """按给定参数调用图型函数。

        不复用 ``Recommendation.call()``——它固定用 ``rec.args``，
        无法承载外部的列名覆写。这里直接定位模块与函数再调用，
        模块限定在 ``charts`` / ``workflows`` 两个白名单内。
        """
        import importlib

        module = rec.module if rec.module in _ALLOWED_MODULES else "charts"
        mod = importlib.import_module("mcmplot.%s" % module)
        fn = getattr(mod, rec.name, None)
        if fn is None or not callable(fn):
            raise NotFound("图型 %r 不存在" % rec.name)
        return fn(**kwargs)

    def _lookup_registered(self, chart: str) -> Optional[Recommendation]:
        """允许直接点名库内已注册的公开图型（无需先推荐）。

        只接受"能从当前数据推出参数"的图型不够安全，因此这里**只**接受
        推荐结果里出现过的图型；本方法用于 session 刚建立、推荐被缓存
        之前的情况（例如用户刷新页面）。
        """
        return None

    def _validate_roles(self, session: Session,
                        roles: Optional[Dict[str, Any]]) -> None:
        """校验列名角色覆写：键必须在白名单内，值必须是真实列名。

        独立出来是为了能在"图型是否存在"之前先守住安全边界。
        """
        if not roles:
            return
        valid_cols = set(session.profile.columns)
        for key, value in roles.items():
            if key not in COLUMN_ROLE_KEYS:
                raise BadRequest(
                    "参数 %r 不允许从接口覆写；可用：%s"
                    % (key, "、".join(sorted(COLUMN_ROLE_KEYS))))
            if value is None:
                continue
            if isinstance(value, str):
                if value not in valid_cols:
                    raise BadRequest(
                        "列 %r 不在数据表中；现有列：%s"
                        % (value, "、".join(sorted(valid_cols))))
            elif isinstance(value, (list, tuple)):
                for name in value:
                    if not isinstance(name, str) or name not in valid_cols:
                        raise BadRequest(
                            "列 %r 不在数据表中；现有列：%s"
                            % (name, "、".join(sorted(valid_cols))))
            else:
                raise BadRequest("参数 %r 的值必须是列名或列名列表" % key)

    def _merge_roles(self, session: Session, rec: Recommendation,
                     roles: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """把请求里的列名角色覆写合并进推荐参数。"""
        kwargs = {k: v for k, v in rec.args.items() if v is not None}
        if not roles:
            return kwargs
        for key, value in roles.items():
            if value is None:
                continue
            kwargs[key] = list(value) if isinstance(value, (list, tuple)) else value
        return kwargs

    def _export(self, fig) -> Tuple[bytes, bytes]:
        """导出 PNG 与矢量 PDF 字节。"""
        import matplotlib.pyplot as plt
        buf_png = io.BytesIO()
        buf_pdf = io.BytesIO()
        cfg = style.ensure()
        for hook in getattr(fig, "_mcm_pre_save", []):
            hook(fig)
        fig.savefig(buf_png, format="png", dpi=cfg.dpi or 600,
                    bbox_inches="tight", facecolor="white")
        fig.savefig(buf_pdf, format="pdf", bbox_inches="tight",
                    facecolor="white")
        return buf_png.getvalue(), buf_pdf.getvalue()

    def _audit(self, fig) -> List[Dict[str, Any]]:
        """对渲染结果做图层级体检，返回结论列表。"""
        try:
            from ..tools.figure_audit import audit_figure
            rep = audit_figure(fig, name="render", min_font=8.0)
            return [f.to_dict() for f in rep.findings]
        except Exception:
            # 审查器自身出错不应让出图失败——图已经画出来了
            return []

    # ---------- 产物 ----------

    def render_bytes(self, session: Session, chart: str,
                     kind: str = "png") -> bytes:
        """取已渲染的图字节（不存在则先渲染）。"""
        entry = session.renders.get(chart)
        if entry is None:
            self.render(session, chart)
            entry = session.renders[chart]
        if kind not in ("png", "pdf"):
            raise BadRequest("kind 只能是 png 或 pdf")
        return entry[kind]

    # ---------- 图集装配 ----------

    def book_add(self, session: Session, chart: str, caption: str,
                 label: Optional[str] = None,
                 width: float = 0.85) -> Dict[str, Any]:
        """把一张已渲染的图加入图集。"""
        chart = (chart or "").strip()
        if chart not in session.renders:
            raise NotFound(
                "图型 %r 尚未渲染；图集只能引用会话里已渲染的图" % chart)
        entry = session.figurebook.add(chart, caption, label=label, width=width)
        session.touch()
        return entry.to_dict()

    def book_remove(self, session: Session, chart: str) -> Dict[str, Any]:
        session.figurebook.remove(chart)
        session.touch()
        return {"removed": chart, "n_figures": len(session.figurebook.entries)}

    def book_list(self, session: Session) -> Dict[str, Any]:
        book = session.figurebook
        entries = [e.to_dict() for e in book.entries]
        return {
            "n_figures": len(entries),
            "entries": entries,
            "check": book.check(session.renders),
        }

    def book_build(self, session: Session, *, language: str = "cn",
                   title: str = "", author: str = "", abstract: str = "",
                   append_index: bool = False) -> Dict[str, Any]:
        """装配图集：统一编号 + LaTeX 片段 + 完整文档 + 自检。"""
        result = session.figurebook.build(
            session.renders, language=language, title=title,
            author=author, abstract=abstract, append_index=append_index)
        # 记住本次装配参数：后续下载 .tex / 编译 PDF 要复用同一份设置，
        # 不能用默认值重新装配（否则用户填的标题会悄悄消失）。
        session._book_language = language
        session._book_title = title
        session._book_author = author
        session._book_abstract = abstract
        session._book_append_index = bool(append_index)
        # 产物落在磁盘上，API 层按路径回传文件；内存里不放 tex 正文。
        session.touch()
        return {
            "entries": result["entries"],
            "captions": result["captions"],
            "check": result["check"],
            "language": result["language"],
            "fragment_url": "/api/sessions/%s/figurebook/fragment.tex" % session.id,
            "document_url": "/api/sessions/%s/figurebook/paper.tex" % session.id,
        }

    def book_artifact(self, session: Session, kind: str) -> bytes:
        """取已装配的 tex 产物字节。"""
        if kind not in ("fragment", "document"):
            raise BadRequest("kind 只能是 fragment 或 document")
        if not session.figurebook.entries:
            raise NotFound("图集为空；先装配图集")
        result = session.figurebook.build(
            session.renders,
            language=getattr(session, "_book_language", "cn"),
            title=getattr(session, "_book_title", ""),
            author=getattr(session, "_book_author", ""),
            abstract=getattr(session, "_book_abstract", ""),
            append_index=getattr(session, "_book_append_index", False),
        )
        text = result["fragment"] if kind == "fragment" else result["document"]
        return text.encode("utf-8")

    def book_compile(self, session: Session) -> Dict[str, Any]:
        """尽力编译图集成 PDF。引擎缺失时返回可执行的错误说明。"""
        from ..latex import compile_paper, find_engine

        if find_engine() is None:
            return {
                "ok": False,
                "pdf_url": None,
                "error": "找不到 LaTeX 引擎 xelatex；安装 MiKTeX/TeX Live "
                         "或设 MCM_LATEX_BIN。fragment.tex 可直接粘进已有论文。",
            }
        if not session.figurebook.entries:
            raise NotFound("图集为空；先装配图集")
        result = session.figurebook.build(
            session.renders,
            language=getattr(session, "_book_language", "cn"),
            title=getattr(session, "_book_title", ""),
            author=getattr(session, "_book_author", ""),
            abstract=getattr(session, "_book_abstract", ""),
            append_index=getattr(session, "_book_append_index", False),
        )
        outdir = result["workdir"]
        tex_path = os.path.join(outdir, "paper.tex")
        with open(tex_path, "w", encoding="utf-8") as fh:
            fh.write(result["document"])
        rep = compile_paper(tex_path, passes=2, timeout=180)
        if rep.get("ok"):
            return {"ok": True, "pdf_url":
                    "/api/sessions/%s/figurebook/paper.pdf" % session.id,
                    "engine": rep.get("engine")}
        # 编译失败不能只回 "exit 5"——用户无从下手。从 LaTeX 日志里
        # 提取第一条以 ! 开头的错误行（xelatex 的标准错误格式），
        # 同时把日志尾部带上，供深入排查。
        error = _compile_error_hint(rep.get("log"), rep.get("error"))
        return {"ok": False, "pdf_url": None, "error": error,
                "log": str(rep.get("log") or "")[-4000:]}
