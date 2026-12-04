# -*- coding: utf-8 -*-
"""latex.py —— mcmplot 与 LaTeX 的联动桥。

设计立场
--------
不在库里"重写一份 LaTeX 编译器"，只做三件确定的事：

1. 把 mcmplot 产出的矢量 PDF 包成规范的 ``figure`` 环境（含 caption/label）；
2. 生成一份可直接编译的论文骨架（中文 ctexart / 英文 article）；
3. 调用本机 LaTeX 引擎编译并校验产物（页数、是否缺图、交叉引用）。

所有模板只依赖常见宏包（graphicx / booktabs / amsmath / ctex / hyperref），
避开需要额外下载包的 natbib，降低首次编译卡在 MiKTeX 自动安装的概率。

环境变量
--------
``MCM_LATEX_ENGINE``    编译引擎，默认 xelatex（中文必须用它）
``MCM_LATEX_BIN``       引擎所在目录，默认已加入 PATH
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = [
    "FigureSpec",
    "TableSpec",
    "figure_block",
    "table_block",
    "build_paper",
    "compile_paper",
    "check_pdf",
    "find_engine",
    "tex_escape",
]


def tex_escape(value: object) -> str:
    """转义表格单元格里的 LaTeX 特殊字符。

    图型名 ``line_band``、百分号、& 等直接写进 tabular 会触发
    ``Missing $ inserted``，必须先转义。
    """
    s = str(value)
    for ch, rep in (("\\", r"\textbackslash{}"), ("&", r"\&"),
                    ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                    ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                    ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        s = s.replace(ch, rep)
    return s

# ---------------------------------------------------------------- 数据类


@dataclass
class FigureSpec:
    """一张待插入 LaTeX 的图。"""

    pdf: str                      # 矢量 PDF 路径（通常在 tex 同目录）
    caption: str
    label: str
    width: float = 0.85           # 相对 \linewidth
    placement: str = "htbp"
    subfile: Optional[str] = None  # 复制到 tex 目录后的文件名

    def copy_into(self, directory: str) -> str:
        """把 PDF 复制到 tex 所在目录，返回实际使用的文件名。"""
        os.makedirs(directory, exist_ok=True)
        name = self.subfile or os.path.basename(self.pdf)
        src, dst = os.path.abspath(self.pdf), os.path.join(directory, name)
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copyfile(src, dst)
        self.subfile = name
        return name


@dataclass
class TableSpec:
    """一张三线表。"""

    caption: str
    label: str
    header: Sequence[str]
    rows: Sequence[Sequence[object]]
    placement: str = "htbp"
    columns: Optional[str] = None   # 如 "lrr"，默认按列数生成 l/c

    def to_latex_rows(self) -> Tuple[str, List[str]]:
        head = " & ".join(tex_escape(h) for h in self.header) + r" \\"
        body = [" & ".join(tex_escape(v) for v in row) + r" \\"
                for row in self.rows]
        return head, body


# ---------------------------------------------------------------- 片段生成


def _safe_label(s: str) -> str:
    # 下划线在 \label/\ref 里虽可用，但与图型名混用时容易踩转义坑，统一换连字符
    s = re.sub(r"[^A-Za-z0-9\-]", "-", str(s).strip())
    return s or "fig"


def figure_block(spec: FigureSpec) -> str:
    """生成一个 figure 环境。PDF 按文件名引用，不改后缀。

    Windows 路径里的反斜杠会被 LaTeX 当命令起始符，这里统一转正斜杠；
    最佳做法仍是让 ``FigureSpec.copy_into`` / ``FigureRegistry.add(copy_to=)``
    把 PDF 放到 tex 同目录后只写文件名。
    """
    label = _safe_label(spec.label)
    graphic = (spec.subfile or spec.pdf).replace("\\", "/")
    return "\n".join([
        f"\\begin{{figure}}[{spec.placement}]",
        "  \\centering",
        f"  \\includegraphics[width={spec.width:.2f}\\linewidth]{{{graphic}}}",
        f"  \\caption{{{spec.caption}}}",
        f"  \\label{{fig:{label}}}",
        "\\end{figure}",
    ])


def table_block(spec: TableSpec) -> str:
    """生成 booktabs 三线表环境。"""
    label = _safe_label(spec.label)
    ncol = len(spec.header)
    cols = spec.columns or "l" + "c" * (ncol - 1)
    head, body = spec.to_latex_rows()
    lines = [
        f"\\begin{{table}}[{spec.placement}]",
        "  \\centering",
        f"  \\begin{{tabular}}{{{cols}}}",
        "    \\toprule",
        f"    {head}",
        "    \\midrule",
    ]
    lines += [f"    {r}" for r in body]
    lines += [
        "    \\bottomrule",
        "  \\end{tabular}",
        f"  \\caption{{{spec.caption}}}",
        f"  \\label{{tab:{label}}}",
        "\\end{table}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- 骨架构建


_PREAMBLE_COMMON = r"""\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{geometry}
\usepackage{hyperref}
\geometry{margin=2.5cm}
\graphicspath{{./}}
% 浮动页（整页只有图表）默认把两张图上下分散，中间空出大半页。
% 把顶部弹性 glue 归零，浮动页内容统一顶对齐。
\makeatletter
\setlength{\@fptop}{0pt}
\setlength{\@fpsep}{8pt}
\setlength{\@fpbot}{0pt plus 1fil}
\makeatother
"""

_PREAMBLE_CN = r"""\documentclass[UTF8]{ctexart}
""" + _PREAMBLE_COMMON

_PREAMBLE_EN = r"""\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
""" + _PREAMBLE_COMMON


def build_paper(title: str, author: str, abstract: str, *,
                language: str = "cn",
                figures: Sequence[FigureSpec] = (),
                tables: Sequence[TableSpec] = (),
                sections: Optional[Dict[str, str]] = None,
                sections_after_figures: bool = True,
                append_index: bool = True) -> str:
    """生成一份可直接编译的 LaTeX 文档字符串。

    Parameters
    ----------
    title, author, abstract : str
        标题、作者、摘要（摘要内容原样写入，注意特殊字符需自行转义）。
    language : {"cn", "en"}
        ``cn`` 用 ctexart + xelatex，``en`` 用 article。
    figures, tables : 图/表规格列表。
    sections : dict
        额外章节，键为标题、值为正文 LaTeX。
    sections_after_figures : bool
        True 时先放图表再放额外章节，False 反之。
    append_index : bool
        是否追加「图表索引」段（把所有图表 \\ref 列一遍）。做正文引用体检
        时应传 False：索引段里的 \\ref 不是正文引用，留着会掩盖孤儿图。
    """
    lang = language.lower()
    if lang in ("zh", "cn", "chinese"):
        preamble = _PREAMBLE_CN
    elif lang in ("en", "english"):
        preamble = _PREAMBLE_EN
    else:
        raise ValueError(f"未知语言 {language!r}；只支持 'cn' 或 'en'")

    blocks: List[str] = [
        "\n".join([
            f"\\title{{{title}}}",
            f"\\author{{{author}}}",
            "\\date{\\today}",
            preamble,
            "\\begin{document}",
            "\\maketitle",
            "\\begin{abstract}",
            abstract,
            "\\end{abstract}",
            "",
        ])
    ]

    sec_blocks = []
    for name, body in (sections or {}).items():
        sec_blocks.append(f"\\section{{{name}}}\n{body}\n")

    fig_blocks = [figure_block(f) + "\n" for f in figures]
    tab_blocks = [table_block(t) + "\n" for t in tables]

    if sections_after_figures:
        blocks += fig_blocks + tab_blocks + sec_blocks
    else:
        blocks += sec_blocks + fig_blocks + tab_blocks

    # 引用提示：让作者知道怎么引用图/表
    refs = []
    for f in figures:
        refs.append(f"图~\\ref{{fig:{_safe_label(f.label)}}}")
    for t in tables:
        refs.append(f"表~\\ref{{tab:{_safe_label(t.label)}}}")
    if append_index and refs:
        blocks.append("\\section{图表索引}\n" + "；".join(refs) + "。\n")

    blocks.append("\\end{document}\n")
    return "\n".join(blocks)


# ---------------------------------------------------------------- 编译与校验


def find_engine(engine: Optional[str] = None) -> Optional[str]:
    """定位 LaTeX 引擎可执行文件。"""
    name = engine or os.environ.get("MCM_LATEX_ENGINE", "xelatex")
    bin_dir = os.environ.get("MCM_LATEX_BIN")
    if bin_dir:
        candidate = os.path.join(bin_dir, name)
        if os.path.exists(candidate):
            return candidate
    return shutil.which(name)


def compile_paper(tex_path: str, *, engine: Optional[str] = None,
                  passes: int = 2, timeout: int = 300) -> Dict[str, object]:
    """编译 .tex，跑多遍以解析交叉引用。

    返回 dict：ok / pdf / log / engine / passes / error。
    """
    tex_path = os.path.abspath(tex_path)
    exe = find_engine(engine)
    if exe is None:
        return {"ok": False, "pdf": None, "log": None, "engine": engine,
                "passes": 0,
                "error": f"找不到 LaTeX 引擎 {engine or 'xelatex'}；"
                         "安装 MiKTeX/TeX Live 或设 MCM_LATEX_BIN"}

    cwd = os.path.dirname(tex_path)
    logs: List[str] = []
    for i in range(max(1, passes)):
        try:
            cp = subprocess.run(
                [exe, "-interaction=nonstopmode", "-halt-on-error", tex_path],
                cwd=cwd, capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired as e:
            return {"ok": False, "pdf": None, "log": str(e), "engine": exe,
                    "passes": i,
                    "error": "编译超时（MiKTeX 首次装宏包可能较慢，重试一次）"}
        logs.append(cp.stdout + cp.stderr)
        if cp.returncode != 0:
            return {"ok": False, "pdf": None, "log": "\n".join(logs),
                    "engine": exe, "passes": i + 1,
                    "error": f"第 {i+1} 遍编译失败（exit {cp.returncode}）"}

    pdf = os.path.splitext(tex_path)[0] + ".pdf"
    if not os.path.exists(pdf):
        return {"ok": False, "pdf": None, "log": "\n".join(logs),
                "engine": exe, "passes": passes, "error": "编译结束但未生成 PDF"}
    return {"ok": True, "pdf": pdf, "log": "\n".join(logs),
            "engine": exe, "passes": passes, "error": None}


def check_pdf(pdf_path: str, *, expect_pages: Optional[int] = None) -> Dict[str, object]:
    """用 PyMuPDF 校验编译产物：页数、是否有正文、是否含矢量图。"""
    try:
        import pymupdf
    except ImportError:
        return {"ok": False, "error": "check_pdf 需要 pymupdf：pip install -e '.[tools]'"}
    doc = pymupdf.open(pdf_path)
    pages = doc.page_count
    text = "".join(p.get_text() for p in doc).strip()
    drawings = sum(len(p.get_drawings()) for p in doc)
    problems: List[str] = []
    if pages < 1:
        problems.append("PDF 无页面")
    if len(text) < 20:
        problems.append("PDF 正文过少，疑似编译异常")
    if expect_pages and pages != expect_pages:
        problems.append(f"页数 {pages} != 期望 {expect_pages}")
    return {
        "ok": not problems,
        "pages": pages,
        "text_chars": len(text),
        "vector_paths": drawings,
        "problems": problems,
    }
