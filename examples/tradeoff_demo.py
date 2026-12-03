# -*- coding: utf-8 -*-
"""tradeoff_demo.py —— P3 敏感性 / 权衡标准版式。

三张图对应评审最常追问的三个问题：

1. ``tornado``       哪个参数最能撬动结果？（单因素扰动排序 + 条端数值）
2. ``fan_chart``     预测越远，不确定性扩大多少？（分位数扇形 + 终值区间）
3. ``pareto_front``  两个目标互相冲突时，哪些方案值得保留？（非支配前沿 + 拐点）

数据是合成的，且刻意做成「有问题」的样子：tornado 参数名使用完整英文、
fan 的区间随预见期张开、pareto 里放 3 个被支配方案作对照。
运行： python examples/tradeoff_demo.py
产物： output/tradeoff/*.pdf + *.png
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from mcmplot import charts, style

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output", "tradeoff")
os.makedirs(OUT, exist_ok=True)
style.use("mcm")
rng = np.random.default_rng(2026)


def emit(fig, name, caption, number):
    style.add_caption(fig, caption, number)
    paths = style.save(fig, name, outdir=OUT)
    print("%-22s -> %s" % (name, ", ".join(os.path.basename(p) for p in paths)))


# ---- 1. 单因素敏感性：完整参数名 + 条端变化量 + 基准值说明
sens = pd.DataFrame({
    "parameter": ["Precipitation", "Evaporation", "Initial storage",
                  "Loss rate", "Roughness coefficient", "Routing",
                  "Catchment area", "Snowmelt"],
    "low":   [8, 4, 9, 2, 8, 4, 8, 3],
    "base":  [10, 5, 10, 3, 10, 5, 10, 4],
    "high":  [13, 7, 11, 5, 12, 7, 11, 5],
})
fig, ax = charts.tornado(sens, "parameter", "low", "base", "high",
                         title="One-at-a-time sensitivity")
emit(fig, "01_tornado", "Parameter ranking by swing around the baseline", 1)

# ---- 2. 预测扇形：区间随预见期张开，最右端写终值区间
n = 30
lead = np.arange(1, n + 1)
center = 100 + 1.45 * lead
fan = pd.DataFrame({
    "lead": lead,
    "p10": center - 3 - 0.16 * lead,
    "p25": center - 1 - 0.05 * lead,
    "p50": center,
    "p75": center + 1 + 0.05 * lead,
    "p90": center + 3 + 0.16 * lead,
})
fig, ax = charts.fan_chart(fan, "lead", "p50",
                           bands=[("p10", "p90"), ("p25", "p75")],
                           title="Forecast uncertainty fan")
emit(fig, "02_fan", "Nested prediction intervals widen with forecast lead", 2)

# ---- 3. 双目标权衡：六个调度方案，其中 3 个被支配
plans = pd.DataFrame({
    "plan": ["Baseline", "Eco-first", "Balanced", "Speed-first", "Aggressive", "Cheap"],
    "cost": [10, 20, 15, 20, 30, 10],
    "efficiency": [50, 70, 55, 60, 80, 40],
})
fig, ax = charts.pareto_front(plans, "cost", "efficiency", "plan",
                              maximize_x=False, maximize_y=True,
                              title="Cost–efficiency trade-off of six plans",
                              show_labels=True)
emit(fig, "03_pareto_front", "Non-dominated plans and the knee solution", 3)

print("\nAll 3 figures written to", OUT)
