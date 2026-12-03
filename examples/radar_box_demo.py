# -*- coding: utf-8 -*-
"""radar_box_demo.py —— 雷达图与箱线图进阶形态端到端演示。

四张图回答四类论文里常见的问题：
1. radar_facets     多方案六项指标，逐方案小多图且共用标尺
2. radar_delta      以 Baseline 为参照，直接读出各优劣方向
3. box_annotated    组间差异配上 Mann-Whitney 检验与 Bonferroni 校正
4. raincloud        分布形状 + 四分位 + 原始样本，避免箱线丢失双峰

数据为可复现的合成评价/观测数据，仅用于演示图型，不承载真实结论。
图题交给 LaTeX，脚本不调用 style.add_caption，避免双重编号。

运行： python examples/radar_box_demo.py
产物： output/radar_box/*.pdf + *.png
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from mcmplot import charts, style

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "output", "radar_box")
os.makedirs(OUT, exist_ok=True)
style.use("mcm")
rng = np.random.default_rng(20261201)


def emit(result, name):
    fig = result[0] if isinstance(result, tuple) else result
    paths = style.save(fig, name, outdir=OUT)
    print("%-24s -> %s" % (name, ", ".join(os.path.basename(p) for p in paths)))


# ---------------------------------------------------------------- 多准则雷达
metrics = ["Cost", "Robustness", "Coverage", "Response", "Equity", "Scalability"]
plans = ["Baseline", "Plan A", "Plan B", "Plan C"]
profile = np.array([
    [55, 50, 60, 45, 58, 52],
    [42, 72, 68, 66, 61, 58],
    [70, 45, 52, 58, 48, 76],
    [50, 66, 80, 60, 72, 50],
], dtype=float)
rad = pd.DataFrame(
    [(p, m, float(v)) for p, row in zip(plans, profile) for m, v in zip(metrics, row)],
    columns=["plan", "metric", "score"],
)
fig, _axes = charts.radar_facets(rad, "metric", "plan", "score",
                                 title="Multi-criteria comparison of four plans")
emit(fig, "01_radar_facets")
emit(charts.radar_delta(rad, "metric", "plan", "score", baseline="Baseline",
                        title="Deviation from baseline"),
     "02_radar_delta")

# ---------------------------------------------------------------- 箱线图进阶
methods = ["Baseline", "Scheme I", "Scheme II", "Scheme III"]
box = pd.DataFrame({
    "method": np.repeat(methods, 45),
    "score": np.concatenate([rng.normal(mu, 1.1, 45)
                             for mu in (10.0, 10.5, 11.9, 10.2)]),
})
emit(charts.box_annotated(box, "method", "score", control="Baseline",
                          showpoints=True, title="Method comparison with significance"),
     "03_box_annotated")

# 双峰混合让雨云图比箱线多给出的信息可见
regions = ["Upper", "Midstream", "Delta"]
models = ["Model 1", "Model 2"]
parts = []
for ri, reg in enumerate(regions):
    for mi, mod in enumerate(models):
        n = 70
        mask = rng.random(n) > 0.35
        draw = np.where(mask, rng.normal(6 + ri, 1.0, n),
                        rng.normal(11 + ri, 0.9, n))
        parts.append(pd.DataFrame({"region": reg, "model": mod, "flow": draw}))
rain = pd.concat(parts, ignore_index=True)
fig, _ax = charts.raincloud(rain, "region", "flow", hue="model",
                            title="Bimodal flow distribution by reach")
emit(fig, "04_raincloud")

for intent, data in (("multicriteria", rad), ("compare", box), ("distribution", rain)):
    recs = charts.recommend(data, intent, top=4)
    print("recommend[%s]: %s" % (intent, ", ".join(r.name for r in recs)))
