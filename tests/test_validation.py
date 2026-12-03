# -*- coding: utf-8 -*-
"""验证四件套（P2）契约测试：残差 / 校准 / ROC。

关注两类事：
1. **数值正确**——AUC、ECE、Brier、R² 必须与手算一致，不能被"看起来对"糊过去；
2. **边界不静默**——单类标签、概率越界、样本过少必须报错，而不是画一张空图。
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mcmplot import charts, style
from mcmplot.tools.figure_audit import audit_figure

style.use("mcm")
rng = np.random.default_rng(7)


def _reg_frame(n=120):
    x = rng.uniform(0, 10, n)
    y = 2.0 + 0.4 * x + rng.normal(0, 0.3, n)
    return pd.DataFrame({"y": y, "fit": np.polyval(np.polyfit(x, y, 1), x)})


def _clf_frame(n=300, sep=1.6):
    z = rng.normal(0, 1, n)
    p = 1 / (1 + np.exp(-sep * z))
    y = (rng.uniform(size=n) < p).astype(int)
    return pd.DataFrame({"y": y, "p": p, "score": z})


def test_residual_panel_contract():
    df = _reg_frame()
    fig, axes = charts.residual_panel(df, "y", "fit")
    assert len(axes) == 3, "residual_panel 必须是三面板"
    # 总标题里要有可引用的统计量，不能只有一句"残差诊断"
    assert "R²" in fig._suptitle.get_text() and "RMSE" in fig._suptitle.get_text()

    # 完美拟合：残差方差为 0、R²=1，不能除零或出现 inf
    exact = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0],
                          "fit": [1.0, 2.0, 3.0, 4.0]})
    fig2, _ = charts.residual_panel(exact, "y", "fit")
    assert "R² = 1.000" in fig2._suptitle.get_text()
    plt.close(fig2)

    # 样本不足必须报错
    for bad in (pd.DataFrame({"y": [1.0, 2.0], "fit": [1.0, 2.0]}),):
        try:
            charts.residual_panel(bad, "y", "fit")
        except ValueError:
            pass
        else:
            raise AssertionError("残差诊断必须拒绝 <3 样本")

    rep = audit_figure(fig, "residuals")
    assert rep.ok, [(f.check, f.message) for f in rep.errors + rep.warnings]
    plt.close(fig)


def test_calibration_contract():
    df = _clf_frame()
    fig, axes = charts.calibration_curve(df, "y", "p", n_bins=10)
    assert len(axes) == 2, "校准图必须是主曲线 + 样本量直方图"

    # 手算 ECE / Brier，并与标题里的数字对账
    y = df["y"].to_numpy(float)
    p = df["p"].to_numpy(float)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
    ece = 0.0
    for b in range(10):
        m = idx == b
        if m.any():
            ece += m.sum() * abs(y[m].mean() - p[m].mean())
    ece /= len(p)
    head = axes[0].get_title()
    assert ("%.3f" % brier) in head, (head, brier)
    assert ("%.3f" % ece) in head, (head, ece)

    # 完全校准（p 就是真实频率的步长）时 ECE ≈ 0
    perfect = pd.DataFrame({"y": np.tile([0, 1], 50),
                            "p": np.tile([0.0, 1.0], 50)})
    fig2, _ = charts.calibration_curve(perfect, "y", "p", n_bins=5)
    assert "ECE = 0.000" in fig2.get_axes()[0].get_title()
    plt.close(fig2)

    # 概率越界、单类标签都必须报错
    for bad, msg in ((pd.DataFrame({"y": [0, 1, 1], "p": [0.2, 0.9, 1.4]}), "越界"),
                     (pd.DataFrame({"y": [1, 1, 1, 1, 1], "p": [0.2, 0.5, 0.8, 0.9, 0.3]}), "单类")):
        try:
            charts.calibration_curve(bad, "y", "p")
        except ValueError:
            pass
        else:
            raise AssertionError("校准曲线必须拒绝：" + msg)

    # 字符串标签 + 显式正类
    txt = pd.DataFrame({"label": np.where(df["y"] > 0, "hit", "miss"),
                        "p": df["p"]})
    fig3, _ = charts.calibration_curve(txt, "label", "p", positive="hit")
    assert fig3 is not None
    plt.close(fig3)

    rep = audit_figure(fig, "calibration")
    assert rep.ok, [(f.check, f.message) for f in rep.errors + rep.warnings]
    plt.close(fig)


def test_roc_contract():
    # 完美分离：AUC 必须正好 1.0
    sep = pd.DataFrame({"y": [0] * 40 + [1] * 40,
                        "s": list(rng.normal(0, 0.3, 40)) + list(rng.normal(2, 0.3, 40))})
    fig, ax = charts.roc_curve(sep, "y", "s", show_operating_point=True)
    assert "AUC = 1.000" in ax.get_title(), ax.get_title()
    line = ax.get_lines()[1]
    fpr, tpr = line.get_xdata(), line.get_ydata()
    assert (fpr[0], tpr[0]) == (0.0, 0.0) and (fpr[-1], tpr[-1]) == (1.0, 1.0)
    assert np.all(np.diff(tpr) >= -1e-9) and np.all(np.diff(fpr) >= -1e-9), "曲线必须单调"
    assert np.allclose(fpr, 0.0) or tpr[np.argmax(fpr > 0)] == 1.0

    # 分数完全并列：AUC = 0.5，且不能因为每个样本都成阈值而画出竖直假台阶
    ties = pd.DataFrame({"y": [0, 1, 0, 1, 0, 1], "s": [1, 1, 1, 1, 1, 1]})
    fig2, ax2 = charts.roc_curve(ties, "y", "s")
    assert "AUC = 0.500" in ax2.get_title(), ax2.get_title()
    assert len(ax2.get_lines()[1].get_xdata()) <= 3, "并列分数必须合并为一个阈值点"
    plt.close(fig2)

    # 手算 AUC 对账：梯形积分
    df = _clf_frame(sep=1.2)
    fig3, ax3 = charts.roc_curve(df, "y", "score")
    s = df["score"].to_numpy(float)
    y = df["y"].to_numpy(float)
    order = np.argsort(-s)
    y = y[order]
    s = s[order]
    last = np.r_[s[1:] != s[:-1], True]
    tp = np.cumsum(y)[last]
    fp = np.cumsum(1 - y)[last]
    tpr = np.r_[0, tp / y.sum()]
    fpr = np.r_[0, fp / (len(y) - y.sum())]
    if fpr[-1] < 1 or tpr[-1] < 1:
        fpr, tpr = np.r_[fpr, 1.0], np.r_[tpr, 1.0]
    auc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
    assert ("AUC = %.3f" % auc) in ax3.get_title(), (ax3.get_title(), auc)
    assert 0.5 < auc < 1.0

    # 单类标签必须报错，不能画一条 0.5 的假曲线
    try:
        charts.roc_curve(pd.DataFrame({"y": [1] * 10, "s": rng.normal(size=10)}), "y", "s")
    except ValueError:
        pass
    else:
        raise AssertionError("ROC 必须拒绝单类标签")

    for f in (fig, fig3):
        rep = audit_figure(f, "roc")
        assert rep.ok, [(c.check, c.message) for c in rep.errors + rep.warnings]
        plt.close(f)


def test_validation_products_exist():
    """示例产物必须落盘（docs 计数与论文配图都靠它）。"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, "output", "validation")
    for name in ("01_residuals.png", "02_qq.png", "03_calibration.png", "04_roc.png"):
        assert os.path.exists(os.path.join(out, name)), name
