# -*- coding: utf-8 -*-
"""validation_demo.py —— 模型验证四件套（P2）。

评审追问「模型凭什么可信」时，四张图是标准答案：

1. ``residual_panel``  残差 vs 拟合值 / 观测顺序 / 分布；
2. ``qq_plot``         残差正态性（已有图型，这里直接复用）；
3. ``calibration_curve`` 概率校准（ECE + Brier）；
4. ``roc_curve``       判别能力（AUC + Youden 工作点）。

数据是**合成**的：回归部分故意做成「异方差 + 轻微弯曲」，分类部分故意
做成「系统性过度自信」，这样四张图都能展示"发现问题"的样子，而不是
摆四张完美曲线。运行： python examples/validation_demo.py
产物： output/validation/*.pdf + *.png
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from mcmplot import charts, style

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output", "validation")
os.makedirs(OUT, exist_ok=True)
style.use("mcm")
rng = np.random.default_rng(2026)


def emit(fig, name, caption, number):
    style.add_caption(fig, caption, number)
    paths = style.save(fig, name, outdir=OUT)
    print("%-22s -> %s" % (name, ", ".join(os.path.basename(p) for p in paths)))


# ---- 回归：y = 1.8 + 0.55x + 0.06x²，噪声随 x 放大（异方差是故意的）
n = 180
x = rng.uniform(0, 10, n)
y = 1.8 + 0.55 * x + 0.06 * x ** 2 + rng.normal(0, 0.35 + 0.05 * x)
# 用「漏掉二次项」的线性拟合——残差就会出现弯曲，正是诊断图该抓的东西
fit = np.polyval(np.polyfit(x, y, 1), x)
reg = pd.DataFrame({"observed": y, "fitted": fit})

fig, axes = charts.residual_panel(reg, "observed", "fitted",
                                  title=None)
emit(fig, "01_residuals", "Residual diagnostics of the fitted regression", 1)

fig, ax = charts.qq_plot((reg["observed"] - reg["fitted"]).to_numpy(),
                         title="Normal Q-Q of residuals")
style.add_caption(fig, "Residuals deviate at both tails: the linear fit misses curvature", 2)
style.save(fig, "02_qq", outdir=OUT)
print("%-22s -> 02_qq.pdf, 02_qq.png" % "02_qq")

# ---- 分类：真实概率 + 系统性过度自信（把 p 往 0/1 两端推）
m = 400
z = rng.normal(0, 1, m)
p_true = 1 / (1 + np.exp(-(1.4 * z)))
y_bin = (rng.uniform(size=m) < p_true).astype(int)
p_hat = np.clip(p_true ** 1.55, 0.005, 0.995)   # 幂变换 = 典型的重标定误差
clf = pd.DataFrame({"y": y_bin, "p": p_hat, "score": z + rng.normal(0, 0.35, m)})

fig, axes = charts.calibration_curve(clf, "y", "p", n_bins=10)
emit(fig, "03_calibration", "Probability calibration before re-scoring", 3)

fig, ax = charts.roc_curve(clf, "y", "score", show_operating_point=True)
emit(fig, "04_roc", "Discrimination of the classifier with the Youden operating point", 4)

print("\nAll 4 figures written to", OUT)
