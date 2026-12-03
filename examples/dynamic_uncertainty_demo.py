# -*- coding: utf-8 -*-
"""dynamic_uncertainty_demo.py —— 动态时序 + 不确定性图族端到端演示。

九张图按论文里的叙事顺序排列：
1. seasonal_decomposition  先把长期趋势与季节项分开
2. changepoint_line        再定位结构性转折
3. stage_heatmap           分组—时间的演化格局
4. evolution_snapshots     若干截面上各组量级对比（固定横轴）
5. fan_chart               预测区间随时间的收窄/扩张
6. ensemble_spread         多模型/多成员的分歧
7. forest_ci               分组效应量与 95% 区间
8. tornado                 参数扰动的相对影响排序
9. exceedance_curve        超越概率与风险阈值

数据为可复现的合成水文序列，仅用于演示图型，不承载真实结论。
图题交给 LaTeX，脚本不调用 style.add_caption，避免双重编号。

运行： python examples/dynamic_uncertainty_demo.py
产物： output/dynamic_uncertainty/*.pdf + *.png
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from mcmplot import charts, style

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "output", "dynamic_uncertainty")
os.makedirs(OUT, exist_ok=True)
style.use("mcm")
rng = np.random.default_rng(20261201)


def emit(result, name):
    fig = result[0] if isinstance(result, tuple) else result
    paths = style.save(fig, name, outdir=OUT)
    print("%-24s -> %s" % (name, ", ".join(os.path.basename(p) for p in paths)))


# ---------------------------------------------------------------- 动态时序
months = pd.date_range("2018-01-01", periods=72, freq="MS")
t = np.arange(len(months))
base = 120 + 0.45 * t + 18 * np.sin(2 * np.pi * t / 12)
flow = base + np.where(t >= 36, 14, 0) + rng.normal(0, 3.2, len(t))
ts = pd.DataFrame({"month": months, "flow": flow})
regions = pd.DataFrame({
    "month": np.tile(months, 3),
    "region": np.repeat(["Upper", "Midstream", "Delta"], len(months)),
    "flow": np.tile(flow, 3) * np.repeat([0.82, 1.0, 1.18], len(months))
    + rng.normal(0, 2.0, 3 * len(months)),
})

fig, _ax = charts.seasonal_decomposition(
    ts, "month", "flow", period=12,
    title="Seasonal decomposition of monthly flow")
emit(fig, "01_seasonal_decomposition")
emit(charts.changepoint_line(ts, "month", "flow", max_points=2,
                             title="Regime shift detection"),
     "02_changepoint_line")
emit(charts.stage_heatmap(regions, "month", "region", "flow", bins=12,
                          title="Spatiotemporal evolution by reach"),
     "03_stage_heatmap")
fig, _ax = charts.evolution_snapshots(regions, "region", "month", "flow",
                                      max_panels=3,
                                      title="Reach-wise snapshots")
emit(fig, "04_evolution_snapshots")

# ---------------------------------------------------------------- 不确定性
horizon = np.arange(1, 25)
fc = pd.DataFrame({
    "lead": horizon,
    "p50": 100 + 1.8 * horizon,
    "p10": 100 + 1.8 * horizon - (3 + 0.9 * horizon),
    "p25": 100 + 1.8 * horizon - (1.5 + 0.45 * horizon),
    "p75": 100 + 1.8 * horizon + (1.5 + 0.45 * horizon),
    "p90": 100 + 1.8 * horizon + (3 + 0.9 * horizon),
})
emit(charts.fan_chart(fc, "lead", "p50",
                      bands=[("p10", "p90"), ("p25", "p75")],
                      title="Forecast fan chart"),
     "05_fan_chart")

ens = pd.DataFrame({
    "month": np.repeat(months[:36], 4),
    "model": np.tile(["Model A", "Model B", "Model C", "Model D"], 36),
    "flow": np.tile(flow[:36], 4)
    + np.repeat(rng.normal(0, 5, 4), 36) + rng.normal(0, 2.5, 144),
})
emit(charts.ensemble_spread(ens, "month", "flow", member="model",
                            title="Ensemble spread"),
     "06_ensemble_spread")

ci = pd.DataFrame({
    "station": np.repeat(["S1", "S2", "S3", "S4", "S5", "S6"], 12),
    "effect": rng.normal(12, 3.5, 72) + np.repeat([0, 2, -1, 4, 1, -3], 12),
})
emit(charts.forest_ci(ci, "station", "effect",
                      title="Station effects with 95% CI"),
     "07_forest_ci")

tor = pd.DataFrame({
    "parameter": ["Precipitation", "Evaporation", "Roughness",
                  "Initial storage", "Routing", "Loss rate", "Snowmelt", "Area"],
    "low": [82, 94, 97, 95, 98, 96, 99, 98],
    "base": [100, 100, 100, 100, 100, 100, 100, 100],
    "high": [128, 107, 103, 106, 102, 104, 101, 102],
})
emit(charts.tornado(tor, title="One-at-a-time sensitivity"),
     "08_tornado")

peaks = np.r_[rng.lognormal(4.5, 0.35, 60), 320, 410]
emit(charts.exceedance_curve(peaks, thresholds=[220, 300], log=True,
                             xlabel="Annual peak flow (m3/s)",
                             title="Exceedance probability"),
     "09_exceedance_curve")

for intent in ("dynamic", "uncertainty"):
    recs = charts.recommend(regions if intent == "dynamic" else fc, intent, top=3)
    print("recommend[%s]: %s" % (intent, ", ".join(r.name for r in recs)))
