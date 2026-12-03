# -*- coding: utf-8 -*-
"""mcmplot figures 子命令：图集引用体检。

用途：成稿后查"画了却没被正文引用"的孤儿图、引用了不存在的 label、
以及 caption 手写编号与 figure 顺序错位。只读 tex，不需要 LaTeX 引擎。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from mcmplot.figurebook import FigureRegistry, check_tex_figures


def _fmt_list(items, empty="无") -> str:
    return "、".join(str(x) for x in items) if items else empty


def main() -> None:
    ap = argparse.ArgumentParser(description="论文图集体检：孤儿图/幽灵引用/编号错位")
    ap.add_argument("tex", help="待体检的 .tex 文件")
    ap.add_argument("--registry", default=None,
                    help="figurebook 导出的 registry.json，额外对照装配清单")
    ap.add_argument("--no-index", action="store_true",
                    help="不剔除自动生成的「图表索引」段（默认剔除）")
    ap.add_argument("--list", action="store_true", help="只列图集编号与 label")
    ap.add_argument("--json", action="store_true", help="输出 JSON 报告")
    ap.add_argument("--strict", action="store_true",
                    help="发现问题退出码 1（默认只报告，退出码 0）")
    args = ap.parse_args()

    tex_path = os.path.abspath(args.tex)
    if not os.path.exists(tex_path):
        raise SystemExit(f"tex 不存在: {tex_path}")
    with open(tex_path, encoding="utf-8") as fh:
        tex = fh.read()

    registry = None
    if args.registry:
        registry = FigureRegistry.from_json(args.registry)

    if args.list:
        if registry:
            for e in registry:
                print(f"Figure {e.number}: {e.label} <- {os.path.basename(e.pdf)}")
        else:
            report = check_tex_figures(tex, ignore_index=not args.no_index)
            for i, lab in enumerate(report["labels"], 1):
                print(f"Figure {i}: fig:{lab}")
        return

    report = check_tex_figures(tex, ignore_index=not args.no_index)
    if registry is not None:
        report = registry.check(tex, ignore_index=not args.no_index)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"图集体检: {os.path.basename(tex_path)}")
        print(f"  figure 环境 {report['figure_count']} | "
              f"label {len(report['labels'])} | 正文 ref {len(set(report['refs']))}")
        print(f"  未引用图: {_fmt_list(report['unreferenced'])}")
        print(f"  幽灵引用: {_fmt_list(report['unknown_refs'])}")
        bad_nums = [f"第 {m['position']} 张写成 {m['written']}"
                    for m in report["numbering_mismatch"]]
        print(f"  编号错位: {_fmt_list(bad_nums)}")
        if registry is not None:
            print(f"  清单 {len(registry)} 张 | "
                  f"未进 tex: {_fmt_list(report['missing_from_tex'])} | "
                  f"tex 外来图: {_fmt_list(report['extra_in_tex'])}")
        print(f"结论: {'PASS' if report['ok'] else 'FAIL'}")

    if args.strict and not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
