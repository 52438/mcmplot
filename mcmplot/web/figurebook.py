# -*- coding: utf-8 -*-
"""图集装配：把会话里已渲染的图装成一套编号统一、可直接进论文的 LaTeX 图。

为什么单独一层
--------------
``mcmplot.figurebook`` 是**库层**能力：给它 PDF 路径，它编号、生成片段。
Web 层要做的是把"HTTP 请求"翻译成"一组图"，并守住三条边界：

1. **只认会话里已渲染的图**——图集不能凭空引用不存在的 PDF，
   也不能引用会话之外的路径（``\\includegraphics`` 指向任意文件会变成
   一个任意文件读取原语）。
2. **文本必须过 ``tex_escape``**——``build_paper`` 的
   title/author/abstract 是**原样写入**的（它自己不做转义），
   未经转义的 ``%`` ``_`` ``$`` 会直接破坏排版。
3. **文件路径一律服务端生成**——用户只能给"图型名"与"图题"，
   目录与文件名由服务端决定。

产出的两件东西
--------------
* ``fragment``：只有 figure 环境的片段，可直接粘进已有论文；
* ``document``：一份完整可编译的 .tex（含标题/摘要/图表）。
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from ..figurebook import FigureRegistry
from ..latex import build_paper, tex_escape
from .errors import BadRequest, NotFound

__all__ = ["BookEntry", "FigureBook", "tex_safe_text"]

# 图题等自由文本的长度上限（防止有人往 caption 里塞一整篇文章）
_MAX_CAPTION = 200
_MAX_TITLE = 200


def tex_safe_text(value: Optional[str], limit: int = _MAX_CAPTION) -> str:
    """把用户输入转成 LaTeX 安全文本。

    ``build_paper`` 明确要求调用方自行转义 title/author/abstract，
    这里统一处理并截断长度。
    """
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    return tex_escape(text[:limit])


def _auto_label(chart: str, existing: Sequence["BookEntry"]) -> str:
    """按图型名生成标签；重复则加后缀。"""
    base = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "-",
                  str(chart).strip().lower()).strip("-")[:32] or "fig"
    used = {e.label for e in existing}
    if base not in used:
        return base
    i = 2
    while "%s-%d" % (base, i) in used:
        i += 1
    return "%s-%d" % (base, i)


def _safe_fname(chart: str) -> str:
    """把图型名转成安全文件名。"""
    name = re.sub(r"[^0-9A-Za-z_-]+", "-", str(chart)).strip("-")[:40]
    return name or "fig"


@dataclass
class BookEntry:
    """图集里的一张图。"""

    chart: str                      # 图型名（会话内的键）
    caption: str                    # 图题（用户可编辑）
    label: str                      # 交叉引用标签
    width: float = 0.85
    number: int = 0                 # 装配顺序决定的编号
    file: str = ""                  # 服务端生成的 PDF 文件名
    findings: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chart": self.chart,
            "caption": self.caption,
            "label": self.label,
            "width": self.width,
            "number": self.number,
            "file": self.file,
            "findings": list(self.findings),
        }


class FigureBook:
    """会话内的图集。

    装配产物落在**会话自己的临时目录**里，随会话删除而清理——
    不留在磁盘上，也不接受任何外部路径。
    """

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.entries: List[BookEntry] = []
        self._workdir: Optional[str] = None

    # ------------------------------------------------------------ 目录

    @property
    def workdir(self) -> str:
        if self._workdir is None or not os.path.isdir(self._workdir):
            self._workdir = tempfile.mkdtemp(
                prefix="mcmplot_book_%s_" % self.session_id)
        return self._workdir

    def cleanup(self) -> None:
        """删除临时目录（图集产物不应留在磁盘上）。"""
        if self._workdir and os.path.isdir(self._workdir):
            shutil.rmtree(self._workdir, ignore_errors=True)
        self._workdir = None

    # ------------------------------------------------------------ 装配

    def add(self, chart: str, caption: str, label: Optional[str] = None,
            width: float = 0.85) -> BookEntry:
        """把一张已渲染的图加入图集。"""
        chart = (chart or "").strip()
        if not chart:
            raise BadRequest("必须指定图型 chart")
        if any(e.chart == chart for e in self.entries):
            raise BadRequest("图型 %r 已在图集里；请先移除再添加" % chart)
        if label:
            label = str(label).strip()
            if not re.fullmatch(r"[0-9A-Za-z_-]{1,64}", label):
                raise BadRequest("标签只能含字母、数字、下划线和短横线，长度 1..64")
            if any(e.label == label for e in self.entries):
                raise BadRequest("标签 %r 已被占用；每张图需要不同的标签" % label)
        try:
            width = float(width)
        except (TypeError, ValueError):
            raise BadRequest("width 必须是数字")
        if not (0.2 <= width <= 1.0):
            raise BadRequest("width 必须在 0.2..1.0 之间，当前为 %g" % width)

        entry = BookEntry(
            chart=chart,
            caption=tex_safe_text(caption, _MAX_CAPTION) or chart,
            label=label or _auto_label(chart, self.entries),
            width=width,
        )
        self.entries.append(entry)
        return entry

    def remove(self, chart: str) -> None:
        """按图型名移除一张图。"""
        before = len(self.entries)
        self.entries = [e for e in self.entries if e.chart != chart]
        if len(self.entries) == before:
            raise NotFound("图集里没有图型 %r" % chart)

    def clear(self) -> None:
        self.entries = []

    def set_caption(self, chart: str, caption: str) -> BookEntry:
        """改图题（不改正文编号）。"""
        for e in self.entries:
            if e.chart == chart:
                e.caption = tex_safe_text(caption, _MAX_CAPTION) or chart
                return e
        raise NotFound("图集里没有图型 %r" % chart)

    def reorder(self, charts: Sequence[str]) -> None:
        """按给定的图型顺序重排（编号随之改变）。"""
        known = {e.chart: e for e in self.entries}
        unknown = [c for c in charts if c not in known]
        if unknown:
            raise BadRequest("图集里没有这些图型：%s" % "、".join(unknown))
        if len(charts) != len(self.entries):
            raise BadRequest("重排必须列出全部 %d 张图" % len(self.entries))
        self.entries = [known[c] for c in charts]

    # ------------------------------------------------------------ 产出

    def build(self, rendered: Dict[str, Dict[str, Any]], *,
              language: str = "cn", title: str = "", author: str = "",
              abstract: str = "", append_index: bool = False
              ) -> Dict[str, Any]:
        """装配成 LaTeX 产物。

        Parameters
        ----------
        rendered : dict
            ``{图型名: {"pdf": bytes, "findings": [...]}}``——会话里已渲染的图。
        """
        if not self.entries:
            raise BadRequest("图集为空；先加入至少一张图")
        lang = str(language).lower()
        if lang not in ("cn", "en"):
            raise BadRequest("language 只能是 cn 或 en，当前为 %r" % language)

        # 把 PDF 落到会话工作目录，再交给 registry 统一编号。
        reg = FigureRegistry(language=lang)
        outdir = self.workdir
        for i, entry in enumerate(self.entries, 1):
            item = rendered.get(entry.chart)
            if item is None:
                raise NotFound(
                    "图型 %r 尚未渲染；图集只能引用会话里已渲染的图" % entry.chart)
            pdf_bytes = item.get("pdf")
            if not pdf_bytes:
                raise BadRequest("图型 %r 没有 PDF 产物" % entry.chart)
            fname = "%02d_%s.pdf" % (i, _safe_fname(entry.chart))
            path = os.path.join(outdir, fname)
            with open(path, "wb") as fh:
                fh.write(pdf_bytes)
            # 关键：传给 registry 的必须是**相对文件名**。
            # PDF 与 paper.tex 同目录，\\includegraphics 用相对路径才能在
            # 用户机器上编译；传绝对路径会把服务端临时目录写进 tex，
            # 用户下载后必然报 "File not found"。
            reg.add(fname, entry.caption, label=entry.label,
                    width=entry.width, escape=False)  # caption 已在 add 时转义过

        # 回写编号与体检结论
        for entry, spec in zip(self.entries, reg.entries):
            entry.number = spec.number
            entry.label = spec.label
            entry.file = os.path.basename(spec.pdf)
            item = rendered.get(entry.chart) or {}
            entry.findings = list(item.get("findings") or [])

        fragment = reg.tex_fragment()
        document = build_paper(
            title=tex_safe_text(title, _MAX_TITLE),
            author=tex_safe_text(author, _MAX_TITLE),
            abstract=tex_safe_text(abstract, 2000),
            language=lang,
            figures=reg.to_specs(),
            append_index=bool(append_index),
        )

        return {
            "entries": [e.to_dict() for e in self.entries],
            "captions": reg.captions(),
            "fragment": fragment,
            "document": document,
            "language": lang,
            "workdir": outdir,
            "check": self.check(rendered),
        }

    # ------------------------------------------------------------ 自检

    def check(self, rendered: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """图集自检：编号连续、标签唯一、PDF 存在、体检结论汇总。"""
        problems: List[str] = []
        numbers = [e.number for e in self.entries if e.number]
        if numbers and numbers != list(range(1, len(numbers) + 1)):
            problems.append("编号不连续：%s" % numbers)
        labels = [e.label for e in self.entries]
        if len(set(labels)) != len(labels):
            dupes = sorted({x for x in labels if labels.count(x) > 1})
            problems.append("标签重复：%s" % "、".join(dupes))
        for e in self.entries:
            if not e.file:
                continue
            path = os.path.join(self.workdir, e.file)
            if not os.path.exists(path) or os.path.getsize(path) == 0:
                problems.append("PDF 缺失或为空：%s" % e.file)
        errors = 0
        warnings = 0
        for e in self.entries:
            for f in e.findings:
                if f.get("level") == "error":
                    errors += 1
                elif f.get("level") == "warn":
                    warnings += 1
        if errors:
            problems.append("有 %d 条 error 级审查结论，出版前必须修" % errors)
        return {
            "ok": not problems,
            "problems": problems,
            "n_figures": len(self.entries),
            "errors": errors,
            "warnings": warnings,
        }
