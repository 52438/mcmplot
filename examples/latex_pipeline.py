# -*- coding: utf-8 -*-
"""数据 → 图 → LaTeX 段落 → 编译 PDF 的端到端流水线。

演示三个能力（对应需求 1/2/4）：
  1. 批量插图：把多张 mcmplot 图自动包成 figure 环境并插入论文
  2. 论文骨架：build_paper 生成可直接编译的 .tex（中/英两套）
  4. 全自动：真实数据 → recommend → 出图 → 写 tex → 编译 → 校验

运行：
    export PYTHONPATH=<mcmplot 项目根>
    python examples/latex_pipeline.py

数据取自 plot_bank 真实数据集；输出在 output/latex_pipeline/。
"""
from __future__ import annotations

import os
from typing import Dict, List, Tuple

from mcmplot import charts, io, style
from mcmplot.latex import (FigureSpec, TableSpec, build_paper, check_pdf,
                           compile_paper, find_engine, table_block, tex_escape)
from mcmplot.charts.recommend import recommend

DATA = ("C:/Users/21001/WorkBuddy/2026-11-09-17-44-09/"
        "plot_bank/vendor/python_tutorial/datasets/data")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "output", "latex_pipeline")

# (数据文件, 意图, 图题)
CASES: List[Tuple[str, str, str]] = [
    ("AirPassengers.csv", "trend", "1949–1960 年月度乘客量呈持续增长趋势"),
    ("mpg_ggplot2.csv", "compare", "不同厂商油耗指标的分组比较"),
    ("california_cities.csv", "geography", "加州城市海拔空间分布"),
]


def make_figures() -> Tuple[List[FigureSpec], str]:
    """跑推荐器出图，返回 FigureSpec 列表与说明文字。"""
    style.use("mcm")
    figures: List[FigureSpec] = []
    notes: List[str] = []
    for filename, intent, caption in CASES:
        path = os.path.join(DATA, filename)
        if not os.path.exists(path):
            print(f"[skip] {filename} 不存在")
            continue
        df = io.read_any(path)
        recs = recommend(df, intent, top=1)
        if not recs:
            print(f"[skip] {filename}: intent={intent} 无候选")
            continue
        rec = recs[0]
        fig, _ax = rec.call()
        stem = f"{os.path.splitext(filename)[0]}_{intent}_{rec.name}"
        paths = style.save(fig, stem, OUT)
        pdf = next((p for p in paths if p.lower().endswith(".pdf")), None)
        if not pdf:
            continue
        spec = FigureSpec(pdf=pdf, caption=tex_escape(caption),
                          label=os.path.splitext(filename)[0].replace("_", "-"),
                          width=0.82)
        spec.copy_into(OUT)
        figures.append(spec)
        notes.append(f"{os.path.basename(filename)} → {rec.name}（评分 {rec.score:.2f}）")
        print(f"  [fig] {stem}: {rec.name}")
    # 正文里的文件名/图型名含下划线，必须转义后再交给 LaTeX。
    # LaTeX 里单个换行不产生段落，必须用 \\ 显式断行。
    return figures, r" \\".join(f"$\\bullet$ {tex_escape(n)}" for n in notes)


def main() -> None:
    print("=== 数据 → 图 ===")
    figures, notes = make_figures()
    if not figures:
        raise SystemExit("没有生成任何图")

    # 表格样例：展示三线表联动
    table = TableSpec(
        caption="推荐器命中记录", label="recommendations",
        header=["数据集", "命中图型"],
        rows=[["AirPassengers", "line_band"],
              ["mpg_ggplot2", "ranking_bar"],
              ["california_cities", "scatter_map"]],
    )

    print("\n=== 生成 LaTeX 骨架 ===")
    sections = {
        "方法": ("本文使用 mcmplot 规则推荐器，按数据画像与分析意图选择图型。\n"
                 "所有图均为矢量 PDF，可由 LaTeX 的图形宏包直接嵌入。"),
        "自动化流程": notes,
    }
    tex = build_paper(
        title="mcmplot 与 LaTeX 联动自动生成示例",
        author="Junhe Xu",
        abstract="本文演示从真实数据自动出图、生成 LaTeX 段落并编译为 PDF 的完整流程。",
        language="cn",
        figures=figures,
        tables=[table],
        sections=sections,
    )
    tex_path = os.path.join(OUT, "paper.tex")
    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write(tex)
    print(f"  tex -> {tex_path}")

    print("\n=== 编译 ===")
    exe = find_engine()
    if not exe:
        print("  [skip] 未找到 LaTeX 引擎；tex 已生成，可手动编译")
        print(f"  output -> {OUT}")
        return
    result = compile_paper(tex_path, passes=2)
    if not result["ok"]:
        print("  [FAIL]", result["error"])
        log = result.get("log") or ""
        print("\n".join(log.splitlines()[-20:]))
        raise SystemExit(1)
    print(f"  pdf -> {result['pdf']}")

    report = check_pdf(result["pdf"])
    print("\n=== 校验 ===")
    print(" ", report)
    if not report["ok"]:
        raise SystemExit("PDF 校验失败")
    print(f"\n全部完成 -> {OUT}")


if __name__ == "__main__":
    main()
