# -*- coding: utf-8 -*-
"""radar_variants_demo.py —— 雷达阵列、雷达矩阵、分位带雷达端到端演示。

三张图分别回答：
1. radar_array   方案在多个场景下是否保持优势（行=场景，列=方案）
2. radar_matrix  12 项指标按准则簇拆成小雷达，避免多边形缠绕
3. radar_band    重复观测下中位数 + 25--75% 分位带，展示评价不确定性

数据为可复现的合成评价数据，仅演示图型，不承载真实结论。
图题交给 LaTeX，脚本不调用 style.add_caption，避免双重编号。

运行： python examples/radar_variants_demo.py
产物： output/radar_variants/*.pdf + *.png
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from mcmplot import charts, style

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "output", "radar_variants")
os.makedirs(OUT, exist_ok=True)
style.use("mcm")
rng = np.random.default_rng(20261201)


def emit(result, name):
    fig = result[0] if isinstance(result, tuple) else result
    paths = style.save(fig, name, outdir=OUT)
    print("%-24s -> %s" % (name, ", ".join(os.path.basename(p) for p in paths)))


plans = ["Baseline", "Plan A", "Plan B", "Plan C"]
metrics6 = ["Cost", "Robustness", "Coverage", "Response", "Equity", "Scalability"]
metrics12 = metrics6 + ["Benefit", "Efficiency", "Acceptability", "Reliability"]

# 每个方案有独立的指标画像，避免"各方案在所有指标上同序"导致
# 归一化后形状重合；分值沿用 0--100 量纲，直接共用绝对标尺。
profile = np.array([
    [55, 48, 52, 45, 58, 50, 52, 46, 60, 50, 55, 48],
    [42, 72, 68, 66, 61, 58, 45, 70, 62, 66, 58, 63],
    [70, 45, 52, 58, 48, 76, 68, 50, 45, 60, 52, 72],
    [50, 66, 80, 60, 72, 50, 55, 62, 78, 58, 70, 52],
], dtype=float)

# 1. 场景 × 方案阵列：同一组指标在三种水文情景下各画一幅
rows = []
for si, scen in enumerate(("Dry", "Normal", "Wet")):
    for pi, plan in enumerate(plans):
        for mi, met in enumerate(metrics6):
            shift = (si - 1) * 4 + (si - 1) * (1 if pi % 2 == 0 else -1) * 2
            rows.append((scen, plan, met,
                         float(profile[pi, mi] + shift + rng.normal(0, 2.5))))
scen_df = pd.DataFrame(rows, columns=["scenario", "plan", "metric", "score"])
emit(charts.radar_array(scen_df, "metric", "plan", "score", "scenario",
                        max_series=len(plans), normalize=False,
                        title="Plan profiles across hydrological scenarios"),
     "01_radar_array")

# 2. 准则簇矩阵：12 项指标均分到三个簇，每簇 4 项
cluster_of = {}
for i, met in enumerate(metrics12):
    cluster_of[met] = ("Economic" if i < 4 else
                       "Technical" if i < 8 else "Social")
matrix_df = pd.DataFrame(
    [(p, met, cluster_of[met], float(profile[pi, i] + rng.normal(0, 2.5)))
     for pi, p in enumerate(plans) for i, met in enumerate(metrics12)],
    columns=["plan", "metric", "cluster", "score"],
)
emit(charts.radar_matrix(matrix_df, "metric", "plan", "score", "cluster",
                         max_metrics=4, normalize=False,
                         title="Criterion clusters of four plans"),
     "02_radar_matrix")

# 3. 分位带雷达：每个 (方案, 指标) 有 12 次重复评价
band_df = pd.DataFrame(
    [(p, met, float(profile[pi, mi] + rng.normal(0, 4)))
     for pi, p in enumerate(plans) for mi, met in enumerate(metrics6)
     for _ in range(12)],
    columns=["plan", "metric", "score"],
)
emit(charts.radar_band(band_df, "metric", "plan", "score", qlo=25, qhi=75,
                       title="Median score with interquartile band"),
     "03_radar_band")

for intent, data in (("multicriteria", scen_df), ("multicriteria", matrix_df),
                     ("multicriteria", band_df), ("uncertainty", band_df)):
    recs = charts.recommend(data, intent, top=4)
    print("recommend[%s]: %s" % (intent, ", ".join(r.name for r in recs)))
