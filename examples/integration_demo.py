# -*- coding: utf-8 -*-
"""integration_demo.py —— 从 plot_bank 吸收的能力落地演示。

覆盖三件事：
1. ``io`` 统一数据入口：CSV 只读、BOM 兼容、图与表同源；
2. ``diagnostics``：多方法一致性（保留排序矛盾）+ 双指标诊断；
3. ``extra`` 新图型：facet_panel / joint_scatter / kde_dist。

运行： python examples/integration_demo.py
产物： output/integration/*.pdf + *.png
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd

from mcmplot import charts, io, style

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output", "integration")
os.makedirs(OUT, exist_ok=True)
style.use("mcm")


def emit(fig, name, caption, number):
    style.add_caption(fig, caption, number)
    paths = style.save(fig, name, outdir=OUT)
    print("%-22s -> %s" % (name, ", ".join(os.path.basename(p) for p in paths)))


# ---- 1. 数据同源：先把表写到临时 data/，再用 io 读回（只读、BOM 兼容）
tmp = tempfile.mkdtemp(prefix="mcmplot_io_")
methods = pd.DataFrame({
    "Method": ["Exact decomposition", "Exact decomposition", "Exact decomposition",
               "TreeSHAP", "TreeSHAP", "TreeSHAP",
               "XGB gain", "XGB gain", "XGB gain",
               "LMDI", "LMDI", "LMDI"],
    "Factor": ["R", "C", "P"] * 4,
    "Value": [9.22, 12.41, 0.62,    # 分解给 C > R > P
              0.41, 0.27, 0.18,     # 关联解释给 R > C > P
              0.38, 0.25, 0.17,     # 同上
              9.10, 11.80, 0.55],
    "Kind": ["Additive"] * 3 + ["Association"] * 6 + ["Additive"] * 3,
})
methods.to_csv(os.path.join(tmp, "methods.csv"), index=False, encoding="utf-8-sig")
loaded = io.csv("methods.csv", root=tmp)
print("io.csv: %d rows, columns=%s" % (loaded.shape[0], list(loaded.columns)))

# 双指标表：高相关但高偏差的典型证据
dual = pd.DataFrame({
    "Anchor": ["2011", "2018", "2000", "2015"],
    "Pearson_r": [0.94, 0.89, 0.91, 0.86],
    "MAPE_pct": [46.2, 51.8, 43.5, 58.1],
})
dual.to_csv(os.path.join(tmp, "anchors.csv"), index=False, encoding="utf-8-sig")
anchors = io.csv("anchors.csv", root=tmp)

# ---- 2. 多方法一致性：各方法独立纵轴，排序矛盾原样展示
fig, axes = charts.method_consistency_panel(
    loaded, method="Method", category="Factor", value="Value", kind="Kind",
    title="Ranking conflict: decomposition gives C>R>P, association gives R>C>P",
    kind_colors={"Additive": "#2B5C8A", "Association": "#E08A3C"})
emit(fig, "01_consistency", "Four methods on separate scales; ranking conflict retained", 1)

fig, axes = charts.rank_disagreement(
    loaded, method="Method", category="Factor", value="Value",
    title="Rank disagreement across methods")
emit(fig, "02_rank_disagreement", "Per-method ranking of the same factors", 2)

fig, ax = charts.dual_metric_bars(
    anchors, category="Anchor", metric_a="Pearson_r", metric_b="MAPE_pct",
    label_a="Pearson r (pattern)", label_b="MAPE % (magnitude)",
    ylabel_a="Pearson r", ylabel_b="MAPE (%)",
    title="High correlation coexists with large bias")
emit(fig, "03_dual_metric", "Pattern agreement versus magnitude error", 3)

# ---- 3. 新图型
rng = np.random.default_rng(11)
long = pd.DataFrame({
    "Region": np.repeat(["North", "South", "East", "West"], 40),
    "Metric": ["Score"] * 160,
    "Value": np.concatenate([rng.normal(60, 8, 40), rng.normal(52, 10, 40),
                             rng.normal(68, 7, 40), rng.normal(57, 9, 40)]),
})
fig, ax = charts.kde_dist(long, "Value", hue="Region",
                          title="Kernel density by region")
emit(fig, "04_kde", "Kernel density estimates by region", 4)

pair = pd.DataFrame({"GDP": rng.normal(size=90), "Score": rng.normal(size=90)})
pair["Score"] = 0.7 * pair["GDP"] + rng.normal(0, 0.6, 90)
fig, axes = charts.joint_scatter(pair, "GDP", "Score",
                                 title="Joint distribution with marginals")
emit(fig, "05_joint", "Joint scatter with marginal densities", 5)

facet = pd.DataFrame({
    "Scenario": np.repeat(["A", "B"], 6),
    "Year": np.tile(np.arange(2019, 2025), 2),
    "Output": np.concatenate([np.arange(6) + rng.normal(0, 0.5, 6),
                              np.arange(6) * 1.3 + rng.normal(0, 0.5, 6)]),
})
fig, axes = charts.facet_panel(facet, x="Year", y="Output", col="Scenario",
                               kind="line", title="Faceted trend by scenario")
emit(fig, "06_facet", "Faceted line panels by scenario", 6)

print("\nbundle() sample keys:", list(io.bundle("*.csv", root=tmp).keys()))
print("All figures written to", OUT)
