# -*- coding: utf-8 -*-
"""mcmplot latex 子命令：编译并校验 .tex。

只处理"已有 tex → PDF"这一步，全自动数据流水线在 examples/latex_pipeline.py。
"""
from __future__ import annotations

import argparse
import os
import sys

from mcmplot.latex import check_pdf, compile_paper, find_engine


def main() -> None:
    ap = argparse.ArgumentParser(description="编译并校验 LaTeX 文档")
    ap.add_argument("tex", help=".tex 文件路径")
    ap.add_argument("--engine", default=None,
                    help="编译引擎，默认 xelatex（可用 MCM_LATEX_ENGINE 覆盖）")
    ap.add_argument("--passes", type=int, default=2,
                    help="编译遍数，默认 2（解析交叉引用）")
    ap.add_argument("--pages", type=int, default=None, help="期望页数，用于校验")
    ap.add_argument("--skip-compile", action="store_true",
                    help="只校验已有 PDF，不重新编译")
    args = ap.parse_args()

    exe = find_engine(args.engine)
    print(f"引擎: {exe or '未找到'}")

    if args.skip_compile:
        pdf = os.path.splitext(os.path.abspath(args.tex))[0] + ".pdf"
    else:
        if exe is None:
            raise SystemExit("找不到 LaTeX 引擎，请安装 MiKTeX/TeX Live 或设 MCM_LATEX_BIN")
        res = compile_paper(args.tex, engine=args.engine, passes=args.passes)
        if not res["ok"]:
            print(res["error"], file=sys.stderr)
            print("\n".join((res.get("log") or "").splitlines()[-25:]), file=sys.stderr)
            raise SystemExit(1)
        pdf = res["pdf"]
        print(f"PDF: {pdf}")

    report = check_pdf(pdf, expect_pages=args.pages)
    print(f"校验: {report}")
    if not report["ok"]:
        raise SystemExit("PDF 校验失败")


if __name__ == "__main__":
    main()
