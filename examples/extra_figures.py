# -*- coding: utf-8 -*-
"""extra_figures.py —— 扩展图型示例（14 张，合成数据）。

运行： python examples/extra_figures.py
产物： output/extra/*.pdf + *.png
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from mcmplot import charts, style

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "output", "extra")
os.makedirs(OUT, exist_ok=True)
style.use("mcm")
rng = np.random.default_rng(7)


def emit(fig, name, caption, number):
    style.add_caption(fig, caption, number)
    paths = style.save(fig, name, outdir=OUT)
    print("%-20s -> %s" % (name, ", ".join(os.path.basename(p) for p in paths)))


comp = pd.DataFrame({
    "Scenario": ["S1", "S2", "S3", "S4"],
    "Efficiency": [42, 55, 38, 61],
    "Cost": [28, 22, 35, 18],
    "Risk": [30, 23, 27, 21],
})
fig, ax = charts.stacked_bar(comp, "Scenario", ["Efficiency", "Cost", "Risk"],
                             title="Scenario composition", ylabel="Component score")
emit(fig, "01_stacked_bar", "Composition of each scenario", 1)

fig, ax = charts.stacked_bar(comp, "Scenario", ["Efficiency", "Cost", "Risk"],
                             normalize=True, title="100% stacked")
emit(fig, "02_stacked_100", "Relative composition of each scenario", 2)

years = pd.DataFrame({"Year": np.arange(2016, 2025)})
for i, c in enumerate(["A", "B", "C"]):
    years[c] = rng.uniform(10, 40, len(years)) * (1 + 0.1 * i)
fig, ax = charts.stacked_area(years, "Year", ["A", "B", "C"],
                              title="Composition over time", ylabel="Component volume")
emit(fig, "03_stacked_area", "Temporal evolution of composition", 3)

fig, ax = charts.signed_bars(["GDP", "Coach", "Host", "Events"],
                             [12.4, -6.8, 3.2, -1.1], title="Contribution signs",
                                  ylabel="Contribution to change")
emit(fig, "04_signed_bars", "Signed contributions of driving factors", 4)

dist = pd.DataFrame({
    "Group": np.repeat(["North", "South", "East"], 60),
    "Score": np.concatenate([rng.normal(60, 8, 60), rng.normal(52, 11, 60), rng.normal(68, 6, 60)]),
})
fig, ax = charts.violin_compare(dist, "Group", "Score", title="Score distributions")
emit(fig, "05_violin", "Distribution of scores by region", 5)

fig, ax = charts.swarm(dist, "Group", "Score", title="Jittered points")
emit(fig, "06_swarm", "Individual observations by region", 6)

fig, axes = charts.pair_matrix(pd.DataFrame({
    "GDP": rng.normal(size=80), "Coaching": rng.normal(size=80),
    "Events": rng.normal(size=80), "Medals": rng.normal(size=80),
}), cols=["GDP", "Coaching", "Events", "Medals"], fig_kind="tall")
emit(fig, "07_pair_matrix", "Pairwise scatter matrix of predictors", 7)

fig, ax = charts.ridge(dist, "Score", hue="Group", title="Ridgeline by group")
emit(fig, "08_ridge", "Ridgeline plot of score distributions", 8)

cases = pd.DataFrame({
    "Acc": [0.82, 0.74, 0.91], "Speed": [0.61, 0.89, 0.72],
    "Robust": [0.77, 0.68, 0.93], "Method": ["ARIMA", "RF", "Hybrid"],
})
fig, ax = charts.parallel_coords(cases, ["Acc", "Speed", "Robust"], hue="Method",
                                 title="Scenario profiles")
emit(fig, "09_parallel", "Parallel coordinates of model profiles", 9)

fig, ax = charts.treemap(["A", "B", "C", "D", "E"], [42, 28, 17, 9, 4],
                         title="Share treemap")
emit(fig, "10_treemap", "Treemap of relative shares", 10)

fig, ax = charts.funnel(["Visits", "Signups", "Active", "Converted"],
                        [100, 62, 31, 12], title="Conversion funnel")
emit(fig, "11_funnel", "Stage-wise conversion funnel", 11)

fig, ax = charts.sunburst(["Total", "A", "B", "C"], [None, "Total", "Total", "Total"],
                          [100, 45, 35, 20], title="Two-level sunburst")
emit(fig, "12_sunburst", "Two-level composition sunburst", 12)

x = np.linspace(-3, 3, 60)
y = np.linspace(-3, 3, 60)
X, Y = np.meshgrid(x, y)
Z = np.sin(np.sqrt(X**2 + Y**2))
fig, ax = charts.surface_3d(X, Y, Z, title="3D surface", cbar_label="Value")
emit(fig, "13_surface3d", "Three-dimensional surface of the field", 13)

# 词频为合成演示值，不代表任何真实语料统计
themes = {"policy": 42, "security": 35, "network": 30, "risk": 26, "model": 24,
          "data": 22, "system": 20, "attack": 18, "defense": 16, "traffic": 15,
          "protocol": 14, "encryption": 12, "access": 11, "audit": 10,
          "threat": 9, "privacy": 8, "resilience": 7, "monitor": 6,
          "response": 5, "recovery": 4}
fig, ax = charts.wordcloud(themes, title="Policy theme frequencies (synthetic)")
emit(fig, "14_wordcloud", "Word sizes map to synthetic term frequencies", 14)

print("\nAll 14 figures written to", OUT)
