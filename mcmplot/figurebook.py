# -*- coding: utf-8 -*-
"""figurebook.py —— 论文图集装配与引用体检。

``latex.py`` 解决"一张图怎么进 tex / 一篇 tex 怎么编译"，本模块补中间缺的那一层：
多张图如何统一编号与写 caption，成稿后如何查出"画了却从没被正文引用"的孤儿图。

三条约定
--------
1. 编号由装配顺序唯一决定（清单写作 ``Figure N:`` / ``图 N:``）。
   **不要**把编号写进 ``\\caption{}``：article/ctexart 会自动排 "Figure N:" /
   "图 N："，手写会得到"图 1: 图 1:"双编号。正文只写 ``\\ref{fig:<label>}``。
2. ``build_paper`` 末尾自动生成的「图表索引」是索引，不是正文引用。
   体检默认剔除该段，否则每张图都会被误判成"已引用"。
3. 体检同时查三件事：未引用图、幽灵引用（ref 了不存在的 label）、
   caption 手写编号与 figure 实际顺序错位。

本模块只读 tex 文本，不依赖 LaTeX 引擎。
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, fields
from typing import Dict, Iterable, List, Optional, Sequence

from .latex import FigureSpec, figure_block, tex_escape

__all__ = [
    "FigureEntry",
    "FigureRegistry",
    "find_figure_refs",
    "strip_generated_index",
    "check_tex_figures",
]


_LABEL_RE = re.compile(r"\\label\{fig:([^}]+)\}")
_REF_RE = re.compile(r"\\(?:ref|cref|Cref|autoref|pageref)\{fig:([^}]+)\}")
_FIG_ENV_RE = re.compile(r"\\begin\{figure\*?\}(.*?)\\end\{figure\*?\}", re.S)
_CAPTION_RE = re.compile(r"\\caption\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
_NUM_RE = re.compile(r"^\s*(?:Figure|图)\s*(\d+)\s*[:：]")
_INDEX_RE = re.compile(
    r"\\section\{图表索引\}.*?(?=\\end\{document\}|\\section\{)", re.S)


def _slug(text: object, fallback: str = "fig") -> str:
    """生成只含 ASCII 的 label；中文 caption 会退化到 fallback。"""
    s = re.sub(r"[^A-Za-z0-9]+", "-", str(text).strip()).strip("-").lower()
    return s or fallback


# ---------------------------------------------------------------- 数据类


@dataclass
class FigureEntry:
    """图集中的一张图。number 由装配顺序决定，label 全篇唯一。"""

    number: int
    pdf: str
    caption: str
    label: str
    width: float = 0.85
    placement: str = "htbp"
    group: str = ""
    escape: bool = True          # caption 是否需过 tex_escape

    @property
    def ref(self) -> str:
        return f"fig:{self.label}"

    def caption_tex(self) -> str:
        """只做转义；编号交给 LaTeX figure 环境自动排版。"""
        return tex_escape(self.caption) if self.escape else self.caption

    def caption_text(self, prefix: str = "Figure ",
                     fmt: str = "{prefix}{number}: {caption}") -> str:
        """带编号的纯文本，供清单/日志使用，不要写进 tex 的 \\caption。"""
        return fmt.format(prefix=prefix, number=self.number,
                          caption=self.caption_tex())

    def to_spec(self) -> FigureSpec:
        return FigureSpec(pdf=self.pdf, caption=self.caption_tex(),
                          label=self.label, width=self.width,
                          placement=self.placement)


class FigureRegistry:
    """按装配顺序给图编号，产出 figure 环境片段与可复现的 JSON 清单。

    Parameters
    ----------
    language : {"en", "cn"}
        只决定默认 caption 前缀（``Figure `` / ``图 ``）。
    prefix, caption_fmt : str
        可覆盖默认前缀与格式；格式可用 ``{prefix} {number} {caption}``。
    """

    def __init__(self, *, language: str = "en", prefix: Optional[str] = None,
                 caption_fmt: Optional[str] = None) -> None:
        lang = str(language).lower()
        default_prefix = "图 " if lang in ("cn", "zh", "chinese") else "Figure "
        self.prefix = default_prefix if prefix is None else prefix
        self.caption_fmt = caption_fmt or "{prefix}{number}: {caption}"
        self.entries: List[FigureEntry] = []
        self._labels: set = set()

    # ------------------------------------------------------------ 装配
    def add(self, pdf: str, caption: str, *, label: Optional[str] = None,
            width: float = 0.85, placement: str = "htbp", group: str = "",
            escape: bool = True, copy_to: Optional[str] = None) -> FigureEntry:
        """追加一张图，返回带编号的条目。

        显式 label 重复直接报错（静默改名会让正文 \\ref 对不上）；
        自动 label 重复则追加 ``-2/-3`` 后缀。
        """
        n = len(self.entries) + 1
        if label:
            lab = _slug(label)
            if lab in self._labels:
                raise ValueError(f"label {lab!r} 已存在于图集；请给每张图不同的 label")
        else:
            base = _slug(caption, fallback=f"fig{n}")
            base = base[:40].rstrip("-") or f"fig{n}"
            lab, i = base, 2
            while lab in self._labels:
                lab, i = f"{base}-{i}", i + 1

        if copy_to:
            # 复用 FigureSpec.copy_into，保持与 latex_pipeline 同一套复制语义
            spec = FigureSpec(pdf=pdf, caption=caption, label=lab,
                              width=width, placement=placement)
            spec.copy_into(copy_to)
            pdf = spec.subfile or pdf

        entry = FigureEntry(number=n, pdf=pdf, caption=caption, label=lab,
                            width=width, placement=placement,
                            group=group, escape=escape)
        self.entries.append(entry)
        self._labels.add(lab)
        return entry

    def add_spec(self, spec: FigureSpec, **kwargs) -> FigureEntry:
        """从已有 FigureSpec 加入；其 caption 视为已转义。"""
        return self.add(spec.subfile or spec.pdf, spec.caption,
                        label=spec.label, width=spec.width,
                        placement=spec.placement, escape=False, **kwargs)

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterable[FigureEntry]:
        return iter(self.entries)

    def __getitem__(self, key) -> FigureEntry:
        return self.entries[key]

    # ------------------------------------------------------------ 产出
    def _selected(self, indices: Optional[Sequence[int]] = None) -> List[FigureEntry]:
        if indices is None:
            return list(self.entries)
        return [self.entries[i - 1] for i in indices]  # 对外用 1 基编号

    def to_specs(self, indices: Optional[Sequence[int]] = None) -> List[FigureSpec]:
        return [e.to_spec() for e in self._selected(indices)]

    def captions(self, indices: Optional[Sequence[int]] = None) -> List[str]:
        """带编号的纯文本清单；tex 片段里用的是不带编号的 caption_tex()。"""
        return [e.caption_text(self.prefix, self.caption_fmt)
                for e in self._selected(indices)]

    def tex_fragment(self, indices: Optional[Sequence[int]] = None) -> str:
        """生成可直接粘贴的 figure 环境片段（图间空一行）。"""
        return "\n\n".join(figure_block(s) for s in self.to_specs(indices))

    def write_fragment(self, path: str,
                       indices: Optional[Sequence[int]] = None) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.tex_fragment(indices) + "\n")
        return path

    # ------------------------------------------------------------ 持久化
    def to_json(self, path: str) -> str:
        payload = {
            "language": "cn" if self.prefix.startswith("图") else "en",
            "prefix": self.prefix,
            "caption_fmt": self.caption_fmt,
            "figures": [asdict(e) for e in self.entries],
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        return path

    @classmethod
    def from_json(cls, path: str) -> "FigureRegistry":
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        reg = cls(prefix=data.get("prefix"),
                  caption_fmt=data.get("caption_fmt"))
        keys = {f.name for f in fields(FigureEntry)}
        for raw in data.get("figures", []):
            kw = {k: v for k, v in raw.items() if k in keys}
            # 路径按原样恢复：add(copy_to=...) 存的是相对 tex 目录的文件名，
            # 擅自改成绝对路径会让 \includegraphics 带着盘符和反斜杠进 LaTeX。
            entry = FigureEntry(**kw)
            if entry.label in reg._labels:
                raise ValueError(f"JSON 里 label 重复: {entry.label!r}")
            reg.entries.append(entry)
            reg._labels.add(entry.label)
        return reg

    # ------------------------------------------------------------ 体检
    def check(self, tex: str, *, ignore_index: bool = True) -> Dict[str, object]:
        """在通篇 tex 体检之外，对照装配清单查缺图/外来图。"""
        report = check_tex_figures(tex, ignore_index=ignore_index)
        reg_labels = {e.label for e in self.entries}
        tex_labels = set(report["labels"])  # type: ignore[arg-type]
        report["missing_from_tex"] = sorted(f"fig:{x}" for x in reg_labels - tex_labels)
        report["extra_in_tex"] = sorted(f"fig:{x}" for x in tex_labels - reg_labels)
        report["ok"] = bool(report["ok"]) and not report["missing_from_tex"] \
            and not report["extra_in_tex"]
        return report


# ---------------------------------------------------------------- tex 体检


def find_figure_refs(tex: str) -> List[str]:
    """按出现顺序取出所有 ``\\ref{fig:...}``（含 cleveref / 逗号多标签）。"""
    out: List[str] = []
    for match in _REF_RE.finditer(tex or ""):
        out.extend(part.strip() for part in match.group(1).split(",")
                   if part.strip())
    return out


def strip_generated_index(tex: str) -> str:
    """删掉 build_paper 自动追加的「图表索引」段。

    那段里的 \\ref 是目录式列举，不算正文引用；不剔除会让孤儿图检查失效。
    """
    return _INDEX_RE.sub("", tex or "")


def check_tex_figures(tex: str, *, ignore_index: bool = True) -> Dict[str, object]:
    """体检一份 tex 的图集。返回 label/ref 清单与三类问题。

    - ``unreferenced``：有 \\label{fig:x} 但正文没有 \\ref{fig:x}
    - ``unknown_refs``：\\ref 了不存在的 label
    - ``numbering_mismatch``：caption 里手写的 ``Figure N:`` 与实际
      figure 环境顺序不符（LaTeX 自动编号会与手写数字打架）
    """
    text = tex or ""
    body = strip_generated_index(text) if ignore_index else text
    labels = _LABEL_RE.findall(text)
    refs = find_figure_refs(body)
    ref_set = set(refs)
    label_set = set(labels)

    unreferenced = [f"fig:{lab}" for lab in labels if lab not in ref_set]
    unknown = sorted(f"fig:{lab}" for lab in ref_set - label_set)

    mismatch: List[Dict[str, object]] = []
    figures = list(_FIG_ENV_RE.finditer(text))
    for pos, env in enumerate(figures, 1):
        cap = _CAPTION_RE.search(env.group(1))
        if not cap:
            continue
        num = _NUM_RE.match(cap.group(1))
        if num and int(num.group(1)) != pos:
            mismatch.append({"position": pos, "written": int(num.group(1)),
                             "caption": cap.group(1)[:80]})

    problems = bool(unreferenced or unknown or mismatch)
    return {
        "figure_count": len(figures),
        "labels": labels,
        "refs": refs,
        "unreferenced": unreferenced,
        "unknown_refs": unknown,
        "numbering_mismatch": mismatch,
        "ok": not problems,
    }
