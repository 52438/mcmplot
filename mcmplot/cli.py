# -*- coding: utf-8 -*-
"""mcmplot 统一命令行入口。

子命令与源码树里的 ``python tools/xxx.py`` 一一对应，安装后可直接调用：
    mcmplot audit <paths...>
    mcmplot contact <pdfs...>
    mcmplot extract <pdfs...>
    mcmplot frequency --papers <dir>
    mcmplot train --data <dir>

实现要点：各工具脚本用 argparse 定义自己的参数，直接改写 ``sys.argv``
后调用其 ``main()``，避免把 5 套参数定义重复抄一遍。
"""
from __future__ import annotations

import sys
from typing import Callable, Dict, Tuple

__all__ = ["main"]

# 子命令 → (模块路径, 帮助文本)
_COMMANDS: Dict[str, Tuple[str, str]] = {
    "audit": ("mcmplot.tools.figure_audit", "审查 PNG 或脚本生成的图（空白/压字/遮挡/DPI）"),
    "contact": ("mcmplot.tools.pdf_contact_sheet", "PDF 逐页缩略图联系表"),
    "extract": ("mcmplot.tools.style_extract", "从论文 PDF 抽配色/字号/图幅统计"),
    "frequency": ("mcmplot.tools.chart_frequency", "从论文图题统计图型词频"),
    "train": ("mcmplot.tools.train_recommender", "训练规则蒸馏版图型推荐器"),
    "tune": ("mcmplot.tools.tune_rules", "用论文图型频率调优同分裁决（留出集验证）"),
    "feedback": ("mcmplot.tools.audit_feedback", "体检反馈闭环：收集真实失败案例"),
    "docs": ("mcmplot.tools.check_docs", "校验文档数字与源码/产物是否一致"),
    "latex": ("mcmplot.tools.latex_cli", "编译并校验 LaTeX 文档"),
    "figures": ("mcmplot.tools.figure_cli", "图集体检：孤儿图/幽灵引用/编号错位"),
    "web": ("mcmplot.web", "启动 Web 工作台（需安装 mcmplot[web]）"),
}


def _help() -> str:
    lines = ["mcmplot <command> [args...]", "", "commands:"]
    for name, (_mod, desc) in _COMMANDS.items():
        lines.append(f"  {name:10} {desc}")
    lines += ["", "示例:", "  mcmplot audit output/figs",
              "  mcmplot contact paper.pdf --outdir output/scan",
              "  mcmplot train --data /path/to/csvs"]
    return "\n".join(lines)


def main(argv=None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        print(_help())
        return
    cmd = args[0]
    if cmd not in _COMMANDS:
        raise SystemExit(f"未知命令 {cmd!r}\n{_help()}")
    mod_path, _ = _COMMANDS[cmd]
    import importlib
    mod = importlib.import_module(mod_path)
    fn: Callable = getattr(mod, "main")
    saved = sys.argv
    sys.argv = [f"mcmplot {cmd}"] + args[1:]
    try:
        fn()
    finally:
        sys.argv = saved


if __name__ == "__main__":
    main()
