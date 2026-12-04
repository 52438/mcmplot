# -*- coding: utf-8 -*-
"""validation.py —— 模型验证闭环的四件套（P2）。

评审看一篇建模论文，最先追问的是「你的模型凭什么可信」。四张图是标准答案：

1. 残差诊断（vs 拟合值 / vs 观测顺序 / 分布）——线性与同方差假设是否成立；
2. Q-Q 图（`distribution.qq_plot` 已有）——残差是否正态；
3. 校准曲线（reliability diagram）——概率输出是否「说 70% 就真约 70%」；
4. ROC + AUC（`matrix.confusion_matrix` 已有）——判别能力与阈值取舍。

本模块只做 1、3、4；QQ 与混淆矩阵复用已有图型，避免重复造轮子。
所有函数遵守库契约：DataFrame + 列名进，(fig, ax/axes) 出。
"""
from __future__ import annotations

from typing import Any, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .. import style, utils
from ._base import resolve_axes

__all__ = ["residual_panel", "calibration_curve", "roc_curve"]


# ---------------------------------------------------------------- 公共小工具

def _binary_labels(y: np.ndarray, positive: Optional[Any] = None):
    """把任意二值标签压成 0/1，返回 (y01, 正类名)。

    支持 0/1、True/False、"yes/no"；多于两类直接报错——ROC 只对二分类有定义，
    多分类要先 one-vs-rest，这是调用方该做的决定，不该由画图函数猜。
    """
    vals = pd.unique(pd.Series(y).dropna())
    if len(vals) != 2:
        raise ValueError("ROC/校准曲线只接受二分类标签，实际有 %d 类：%s"
                         % (len(vals), "、".join(str(v) for v in list(vals)[:6])))
    if positive is None:
        # 1/True/"yes"/"pos" 视为正类；其余按排序取后者
        pos = None
        for v in vals:
            s = str(v).strip().lower()
            if s in ("1", "1.0", "true", "yes", "y", "pos", "positive", "fraud", "default"):
                pos = v
                break
        if pos is None:
            pos = sorted(vals, key=lambda v: str(v))[-1]
    else:
        pos = positive
    y01 = (pd.Series(y) == pos).to_numpy(float)
    return y01, pos


def _roc_points(y01: np.ndarray, score: np.ndarray):
    """按阈值降序累计，返回 (fpr, tpr, thresholds) 与 AUC。

    不依赖 sklearn：把分数从高到低排序，逐个阈值累计 TP/FP 即可。
    相同分数必须合并成一个阈值点，否则曲线会出现竖直假台阶。
    """
    order = np.argsort(-score, kind="mergesort")
    s, y = score[order], y01[order]
    # 并列分数取**组末**累计：若取组首，同分组会被拆成"先算一半"的假台阶，
    # 全并列时 AUC 会掉到 0.333（实测），正确结果是 0.5。
    last = np.r_[s[1:] != s[:-1], True]
    tp = np.cumsum(y)[last]
    fp = np.cumsum(1 - y)[last]
    tpr = np.r_[0.0, tp / max(y.sum(), 1e-12)]
    fpr = np.r_[0.0, fp / max((1 - y).sum(), 1e-12)]
    ths = np.r_[np.inf, s[last]]
    # 端点补齐 (1,1)
    if fpr[-1] < 1.0 or tpr[-1] < 1.0:
        fpr = np.r_[fpr, 1.0]
        tpr = np.r_[tpr, 1.0]
    trapz = getattr(np, "trapezoid", None) or np.trapz
    auc = float(trapz(tpr, fpr))
    return fpr, tpr, ths, auc


def _pad_limits(ax, x=None, y=None, frac: float = 0.05):
    """按当前数据给坐标区留 5% 余量。

    散点压在坐标框上会被审查器判 ``clipped``（实测残差最小值 -2.6 正好
    贴在底边），而这些点恰恰是最该被看到的离群点。
    """
    for setter, getter, override in (
            (ax.set_xlim, ax.get_xlim, x), (ax.set_ylim, ax.get_ylim, y)):
        lo, hi = getter()
        if override is not None:
            if override[0] is not None:
                lo = override[0]
            if override[1] is not None:
                hi = override[1]
        span = (hi - lo) or 1.0
        setter((lo - frac * span, hi + frac * span))


# ---------------------------------------------------------------- 1. 残差诊断

def residual_panel(data: Any, y_true: str, y_pred: str,
                   trend_bins: int = 9,
                   title: Optional[str] = None,
                   fig_kind: str = "full",
                   palette: Optional[List[str]] = None):
    """残差三面板：vs 拟合值 / vs 观测顺序 / 残差分布。

    ``data`` 需含 ``y_true``、``y_pred`` 两列。图内不做任何剔除：
    离群点、喇叭口、弯曲趋势都原样保留——它们是「模型哪里不对」的证据。

    三面板各自回答一个问题：

    * 左：残差是否随拟合值系统变化（弯曲 = 缺非线性项，喇叭口 = 异方差）；
    * 中：残差是否随观测顺序漂移（U 形/单调 = 有时间趋势未建模）；
    * 右：残差分布是否对称、尾部是否过重（与 Q-Q 图互为印证）。

    返回 ``(fig, axes)``，axes 为一维长度 3 的数组。
    """
    cfg = style.ensure()
    df = utils.frame(data)
    utils.require_columns(df, [y_true, y_pred])
    yt = pd.to_numeric(df[y_true], errors="coerce").to_numpy(float)
    yp = pd.to_numeric(df[y_pred], errors="coerce").to_numpy(float)
    keep = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[keep], yp[keep]
    if yt.size < 3:
        raise ValueError("残差诊断至少需要 3 个有效样本，实际 %d" % yt.size)
    res = yt - yp
    idx = np.arange(res.size)
    sd = float(np.std(res, ddof=1)) or 1e-12
    sse = float(np.sum(res ** 2))
    sst = float(np.sum((yt - yt.mean()) ** 2)) or 1e-12
    r2 = 1.0 - sse / sst
    skew = float(np.mean(((res - res.mean()) / sd) ** 3))
    kurt = float(np.mean(((res - res.mean()) / sd) ** 4) - 3.0)

    color = (palette or cfg.palette(2))[0]
    fig, axes = plt.subplots(1, 3, figsize=(cfg.sizes[fig_kind][0],
                                            cfg.sizes[fig_kind][1] * 0.92),
                             squeeze=False)
    axes = np.asarray(axes).ravel()

    # (a) 残差 vs 拟合值
    ax = axes[0]
    ax.axhspan(-2 * sd, 2 * sd, color="#E8EEF6", zorder=1, lw=0)
    ax.scatter(yp, res, s=16, color=color, alpha=0.75, edgecolor="white",
               lw=0.4, zorder=3)
    ax.axhline(0, color="#333333", lw=0.9, zorder=2)
    # 分箱均值：弯曲比散点更早暴露「漏了二次项」
    qs = np.linspace(0, 1, min(trend_bins, max(3, res.size // 5)) + 1)
    edges = np.quantile(yp, qs)
    cx, cy = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (yp >= lo) & (yp <= hi)
        if m.sum() >= 2:
            cx.append(float(yp[m].mean()))
            cy.append(float(res[m].mean()))
    if len(cx) >= 2:
        ax.plot(cx, cy, "o-", ms=3.5, lw=cfg.line_width, color=cfg.semantic["negative"],
                zorder=4)
    _pad_limits(ax)
    ax.set_title("(a) residual vs fitted", fontsize=cfg.base_size)
    style.finalize(ax, xlabel="Fitted value", ylabel="Residual", legend=False)
    style.despine(ax)

    # (b) 残差 vs 观测顺序
    ax = axes[1]
    ax.axhline(0, color="#333333", lw=0.9, zorder=2)
    ax.plot(idx, res, "o", ms=2.6, lw=0, color=color, alpha=0.85, zorder=3,
            markeredgecolor="white", markeredgewidth=0.3)
    _pad_limits(ax)
    ax.set_title("(b) vs observation order", fontsize=cfg.base_size)
    style.finalize(ax, xlabel="Observation index", ylabel="Residual", legend=False)
    style.despine(ax)

    # (c) 残差分布 + 同均值同方差正态对照
    ax = axes[2]
    bins = int(min(30, max(8, np.sqrt(res.size))))
    ax.hist(res, bins=bins, density=True, color=color, alpha=0.60,
            edgecolor="white", lw=0.4, zorder=3)
    grid = np.linspace(res.min(), res.max(), 200)
    pdf = np.exp(-0.5 * ((grid - res.mean()) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
    ax.plot(grid, pdf, lw=cfg.line_width, color=cfg.semantic["negative"], zorder=4)
    _pad_limits(ax, y=(0, None))
    # 图例压在直方图上必然被审查器判 legend_cover（实测 18%），改写在面板标题里
    ax.set_title("(c) residual distribution", fontsize=cfg.base_size)
    style.finalize(ax, xlabel="Residual", ylabel="Density", legend=False)
    style.despine(ax)

    for a in axes:
        a.tick_params(labelsize=cfg.base_size - 2)
    stat = "R² = %.3f   RMSE = %.3f   skew = %+.2f   excess kurt = %+.2f" % (
        r2, np.sqrt(sse / res.size), skew, kurt)
    fig.suptitle(title or ("Residual diagnostics  |  " + stat),
                 fontsize=cfg.title_size)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig, axes


# ---------------------------------------------------------------- 2. 校准曲线

def calibration_curve(data: Any, y_true: str, prob: str,
                      n_bins: int = 10,
                      positive: Optional[Any] = None,
                      title: Optional[str] = None,
                      fig_kind: str = "column",
                      palette: Optional[List[str]] = None):
    """概率校准曲线（reliability diagram）：预测概率 vs 实际正例频率。

    上半幅：对角线为「完美校准」，折线越贴近对角线，概率越可信；
    下半幅：各概率区间的样本量，用来判断曲线尾部是否只是「没样本」。

    图内直接给出 ECE（期望校准误差，按箱内样本量加权）与 Brier 分数，
    两个数都要写进论文，不能只贴曲线。

    返回 ``(fig, axes)``，axes = [主图, 样本量直方图]。
    """
    cfg = style.ensure()
    df = utils.frame(data)
    utils.require_columns(df, [y_true, prob])
    y01, pos = _binary_labels(df[y_true].to_numpy(), positive)
    p = pd.to_numeric(df[prob], errors="coerce").to_numpy(float)
    keep = np.isfinite(p) & np.isfinite(y01)
    y01, p = y01[keep], p[keep]
    if p.size < 5:
        raise ValueError("校准曲线至少需要 5 个有效样本，实际 %d" % p.size)
    if p.min() < 0 or p.max() > 1:
        raise ValueError("概率列 %r 必须落在 [0, 1]，实际 [%.3g, %.3g]"
                         % (prob, p.min(), p.max()))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    xs, ys, ns = [], [], []
    for b in range(n_bins):
        m = which == b
        if not m.any():
            continue
        xs.append(float(p[m].mean()))
        ys.append(float(y01[m].mean()))
        ns.append(int(m.sum()))
    xs, ys, ns = np.asarray(xs), np.asarray(ys), np.asarray(ns)
    ece = float(np.sum(ns * np.abs(ys - xs)) / max(ns.sum(), 1))
    brier = float(np.mean((p - y01) ** 2))

    color = (palette or cfg.palette(2))[1]
    fig, (ax, axh) = plt.subplots(2, 1, sharex=True,
                                  figsize=(cfg.sizes[fig_kind][0],
                                           cfg.sizes[fig_kind][1] * 1.22),
                                  gridspec_kw={"height_ratios": [3.1, 1.0]})
    ax.plot([0, 1], [0, 1], ls="--", lw=0.9, color="#8A8A8A", zorder=2,
            label="Perfect calibration")
    ax.plot(xs, ys, "-o", ms=4.5, lw=cfg.line_width, color=color,
            markeredgecolor="white", markeredgewidth=0.5, zorder=4, label="Model")
    # 逐箱样本量写在点旁容易互压，量级改为下半幅条形——这也是标准校准图的画法
    ax.set_ylabel("Observed frequency", fontsize=cfg.base_size - 1)
    # 窄栏图幅下 title_size 会把一排数字撑到满宽，降一级更稳
    ax.set_title(title or ("Calibration  |  ECE = %.3f   Brier = %.3f" % (ece, brier)),
                 fontsize=cfg.title_size - 1)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="upper left", fontsize=cfg.legend_size, frameon=cfg.legend_frame)
    style.despine(ax)
    ax.tick_params(labelsize=cfg.base_size - 2)
    # 主轴不标 x 名（与下图共享），交给下半幅；审计器按豁免读取
    ax._mcm_skip_axis_labels = {"xlabel"}

    centers = (edges[:-1] + edges[1:]) / 2
    counts = np.bincount(which, minlength=n_bins).astype(float)
    axh.bar(centers, counts, width=1.0 / n_bins * 0.97, color=color, alpha=0.72,
            edgecolor="white", lw=0.3, zorder=3)
    axh.set_ylabel("Count", fontsize=cfg.base_size - 1)
    axh.set_xlabel("Predicted probability", fontsize=cfg.base_size - 1)
    axh.set_xlim(0, 1)
    style.despine(axh)
    axh.tick_params(labelsize=cfg.base_size - 2)
    fig.tight_layout()
    return fig, (ax, axh)


# ---------------------------------------------------------------- 3. ROC 曲线

def roc_curve(data: Any, y_true: str, score: str,
              positive: Optional[Any] = None,
              show_operating_point: bool = False,
              title: Optional[str] = None,
              ax=None, fig_kind: str = "square",
              palette: Optional[List[str]] = None):
    """ROC 曲线 + AUC，可选出 Youden 最优点。

    ``score`` 是连续判别分（概率或任意打分，方向须「越大越像正类」）。
    曲线按阈值降序累计 TP/FP，相同分数合并为一个阈值点——否则会出现
    竖直的假台阶，AUC 也会偏大。

    ``show_operating_point=True`` 时标出 Youden 指数最大（TPR−FPR）的点，
    并注明该阈值与对应的 TPR/FPR，方便论文写「取阈值 0.43 时…」。

    返回 ``(fig, ax)``。
    """
    cfg = style.ensure()
    df = utils.frame(data)
    utils.require_columns(df, [y_true, score])
    y01, pos = _binary_labels(df[y_true].to_numpy(), positive)
    s = pd.to_numeric(df[score], errors="coerce").to_numpy(float)
    keep = np.isfinite(s) & np.isfinite(y01)
    y01, s = y01[keep], s[keep]
    if y01.size < 5 or y01.sum() == 0 or y01.sum() == y01.size:
        raise ValueError("ROC 需要两类都有样本（当前正例 %d / 共 %d）"
                         % (int(y01.sum()), y01.size))
    fpr, tpr, ths, auc = _roc_points(y01, s)

    color = (palette or cfg.palette(2))[0]
    fig, ax, created = resolve_axes(ax, fig_kind)
    ax.plot([0, 1], [0, 1], ls="--", lw=0.9, color="#8A8A8A", zorder=2,
            label="Chance")
    ax.plot(fpr, tpr, "-", lw=cfg.line_width, color=color, zorder=4,
            label="Model")
    if show_operating_point:
        j = int(np.argmax(tpr - fpr))
        ax.plot([fpr[j]], [tpr[j]], "o", ms=6, color=cfg.semantic["negative"],
                markeredgecolor="white", zorder=5, label="_nolegend_")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_aspect("equal", adjustable="box")
    # 窄栏图里三行图例会横向撑出坐标区、压住 y 刻度（实测 "0.2" 被盖掉一半），
    # 因此图例只留两条短名，AUC 与阈值写进标题这一行。
    ax.legend(loc="lower right", fontsize=cfg.legend_size, frameon=cfg.legend_frame)
    head = "ROC curve  |  AUC = %.3f" % auc
    if show_operating_point:
        head += "  |  Youden thr = %.3g" % ths[j]
    style.finalize(ax, title=title or head,
                   xlabel="False positive rate", ylabel="True positive rate",
                   legend=False)
    style.despine(ax)
    ax.grid(True, alpha=cfg.grid_alpha)
    return fig, ax


