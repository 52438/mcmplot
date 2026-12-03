# -*- coding: utf-8 -*-
"""P4 演示：出无内嵌图注的矢量图，装成图集，再做正文引用体检。

产出（output/figurebook/）：
    registry.json         可复现的装配清单（编号 / caption / label / 路径）
    figures.tex           可直接粘贴的 figure 环境片段
    paper.tex             正文只引用前两张的论文骨架（第三张故意留作孤儿图）
    paper_with_index.tex  同一批图 + 自动图表索引（用来演示索引造成的假阴性）

运行：
    python examples/figurebook_demo.py

注意：图内不再画 "Figure N: ..." 图注。LaTeX 的 \\caption 才是论文里唯一
的图注，两处都写会得到"图 1: 图 1:"这样的双编号。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mcmplot import charts, style
from mcmplot.figurebook import FigureRegistry, check_tex_figures
from mcmplot.latex import build_paper, check_pdf, compile_paper, find_engine

OUT = os.path.join(ROOT, "output", "figurebook")

FIGURES = [
    ("01_tornado.pdf", "各参数扰动对目标值的影响（敏感性分析）"),
    ("02_fan.pdf", "预测区间随预见期张开（80% / 50%）"),
    ("03_pareto_front.pdf", "成本—效益帕累托前沿与拐点方案"),
]


def make_source_pdfs() -> None:
    """重出三张矢量图，刻意不调 style.add_caption。"""
    style.use("mcm")
    sens = pd.DataFrame({
        "parameter": ["Precipitation", "Evaporation", "Initial storage",
                      "Loss rate", "Roughness coefficient", "Routing",
                      "Catchment area", "Snowmelt"],
        "low": [8, 4, 9, 2, 8, 4, 8, 3],
        "base": [10, 5, 10, 3, 10, 5, 10, 4],
        "high": [13, 7, 11, 5, 12, 7, 11, 5],
    })
    fig, _ = charts.tornado(sens, "parameter", "low", "base", "high",
                            title="One-at-a-time sensitivity")
    style.save(fig, "01_tornado", outdir=OUT, formats=("pdf",))

    lead = np.arange(1, 31)
    center = 100 + 1.45 * lead
    fan = pd.DataFrame({
        "lead": lead, "p50": center,
        "p10": center - 3 - 0.16 * lead, "p25": center - 1 - 0.05 * lead,
        "p75": center + 1 + 0.05 * lead, "p90": center + 3 + 0.16 * lead,
    })
    fig, _ = charts.fan_chart(fan, "lead", "p50",
                              bands=[("p10", "p90"), ("p25", "p75")],
                              title="Forecast uncertainty fan")
    style.save(fig, "02_fan", outdir=OUT, formats=("pdf",))

    plans = pd.DataFrame({
        "plan": ["Baseline", "Eco-first", "Balanced", "Speed-first",
                 "Aggressive", "Cheap"],
        "cost": [10, 20, 15, 20, 30, 10],
        "efficiency": [50, 70, 55, 60, 80, 40],
    })
    fig, _ = charts.pareto_front(plans, "cost", "efficiency", "plan",
                                 maximize_x=False, maximize_y=True,
                                 title="Cost–efficiency trade-off of six plans",
                                 show_labels=True)
    style.save(fig, "03_pareto_front", outdir=OUT, formats=("pdf",))


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    make_source_pdfs()
    reg = FigureRegistry(language="cn")
    for filename, caption in FIGURES:
        pdf = os.path.join(OUT, filename)
        if not os.path.exists(pdf):
            print(f"[skip] 缺 PDF: {filename}")
            continue
        label = os.path.splitext(filename)[0]
        entry = reg.add(pdf, caption, label=label, width=0.78, copy_to=OUT)
        print(f"  [fig] Figure {entry.number}: {entry.ref} <- {filename}")

    if len(reg) < 2:
        raise SystemExit("可用 PDF 少于 2 张，无法演示装配")

    reg.to_json(os.path.join(OUT, "registry.json"))
    reg.write_fragment(os.path.join(OUT, "figures.tex"))
    print(f"  清单 -> {os.path.join(OUT, 'registry.json')}")

    # 正文只引用前两张；第三张留在图集里但不讨论 —— 正稿常见硬伤
    sections = {
        "结果与讨论": (
            "参数敏感性分析见图~\\ref{fig:01-tornado}，"
            "不同预见期的预测区间见图~\\ref{fig:02-fan}。\n"
        )
    }
    common = dict(
        title="mcmplot 图集装配与引用体检演示",
        author="Junhe Xu",
        abstract="演示多图统一编号、caption 生成，以及成稿后的孤儿图检查。",
        language="cn",
        figures=reg.to_specs(),
        sections=sections,
    )
    tex = build_paper(append_index=False, **common)
    tex_path = os.path.join(OUT, "paper.tex")
    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write(tex)

    with_index = build_paper(append_index=True, **common)
    with open(os.path.join(OUT, "paper_with_index.tex"), "w",
              encoding="utf-8") as fh:
        fh.write(with_index)

    print("\n=== 引用体检 ===")
    report = check_tex_figures(tex)
    print(f"  figure {report['figure_count']} | 正文 ref {len(set(report['refs']))}")
    print(f"  未引用: {report['unreferenced']}")
    print(f"  幽灵引用: {report['unknown_refs']} | 编号错位: {report['numbering_mismatch']}")
    print(f"  结论: {'PASS' if report['ok'] else 'FAIL'}（预期 FAIL：第三张是孤儿图）")

    # 同一份 tex 若不剔除「图表索引」，索引段的 \ref 会掩盖孤儿图
    loose = check_tex_figures(with_index, ignore_index=False)
    print(f"  不剔除索引段时: {loose['unreferenced']} → "
          f"{'PASS' if loose['ok'] else 'FAIL'}（假阴性，故默认剔除）")

    # 人工把第二张的编号写错，体检应报位置错位
    fragment = reg.tex_fragment()
    broken = fragment.replace(
        r"\caption{预测区间随预见期张开", r"\caption{图 7: 预测区间随预见期张开", 1)
    bad = check_tex_figures(broken)
    print(f"  手写编号改错后: {bad['numbering_mismatch']}")

    print("\n=== 编译（有引擎才跑）===")
    exe = find_engine()
    if not exe:
        print("  [skip] 未找到 xelatex；tex 已生成，可手动编译")
        return
    result = compile_paper(tex_path, passes=2)
    if not result["ok"]:
        print("  [FAIL]", result["error"])
        print("\n".join((result.get("log") or "").splitlines()[-20:]))
        raise SystemExit(1)
    pdf_report = check_pdf(result["pdf"])
    print(f"  pdf -> {result['pdf']}")
    print(f"  校验 -> {pdf_report}")
    if not pdf_report["ok"]:
        raise SystemExit("PDF 校验失败")


if __name__ == "__main__":
    main()
