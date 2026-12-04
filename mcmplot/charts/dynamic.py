# -*- coding: utf-8 -*-
"""dynamic.py —— 动态时序图族：过程如何随时间演化。

与 ``timeseries.py`` 的分工
---------------------------
``timeseries`` 回答"趋势是什么、残差是否独立、参数扫描是否稳健"；
本模块回答"变化发生在何时、是否具有周期性、空间/分组格局如何随阶段迁移"：

====================  ================================================
函数                   回答的问题
====================  ================================================
seasonal_decomposition  观测值里趋势、季节项、残差各占多少
changepoint_line        趋势在哪些时刻发生结构性转折
stage_heatmap           分组—时间的演化热力图（Hovmöller 式）
evolution_snapshots     若干时间截面上各组的量级对比（固定横轴尺度）
====================  ================================================

四类图都不依赖 scikit-learn。所有函数只画图、不写盘，返回 ``(fig, ax/axes)``。
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from matplotlib.dates import AutoDateLocator, DateFormatter
from matplotlib.ticker import MaxNLocator

from .. import style, utils
from ._base import flatten, resolve_axes

__all__ = ["seasonal_decomposition", "changepoint_line", "stage_heatmap",
           "evolution_snapshots"]


def _sparse_time_axis(ax, values: pd.Series) -> None:
    """密集时间轴抽稀：日期用 AutoDateLocator，数值用 MaxNLocator。"""
    if pd.api.types.is_datetime64_any_dtype(values):
        ax.xaxis.set_major_locator(AutoDateLocator(minticks=3, maxticks=8))
        ax.xaxis.set_major_formatter(DateFormatter("%Y-%m"))
        return
    try:
        n_unique = int(pd.unique(values.dropna()).size)
    except TypeError:
        n_unique = len(values)
    if n_unique > 12:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
        for t in ax.get_xticklabels():
            t.set_rotation(25)
            t.set_horizontalalignment("right")


def _clean_series(data: Any, x: str, y: str,
                  value_as_number: bool = True) -> pd.DataFrame:
    df = utils.frame(data)
    utils.require_columns(df, [x, y])
    out = df.loc[:, [x, y]].dropna().copy()
    if value_as_number:
        out[y] = pd.to_numeric(out[y], errors="coerce")
        out = out.dropna(subset=[y])
    if out.empty:
        raise ValueError(f"{x}/{y} 没有可用的有限值")
    return out.sort_values(x)


def seasonal_decomposition(data: Any, x: str, y: str, period: Optional[int] = None,
                           model: str = "additive", title: Optional[str] = None,
                           fig_kind: str = "tall"):
    """经典季节分解三面板：观测+趋势 / 季节项 / 残差。

    ``period`` 缺省时按月数据取 12、短序列取 4；至少需要两个完整周期。
    趋势用居中滑动均值，季节项取各相位上去趋势后的均值（乘法模型取比值），
    再中心化，避免把趋势能量算进季节项。返回 ``(fig, axes)``。
    """
    cfg = style.ensure()
    df = _clean_series(data, x, y)
    n = len(df)
    if period is None:
        period = 12 if n >= 24 else (4 if n >= 8 else None)
    if period is None:
        raise ValueError("seasonal_decomposition 至少需要 2 个完整周期；"
                         "当前只有 %d 行数据，无法推断周期" % n)
    period = int(period)
    if period < 2 or period > max(2, n // 2):
        raise ValueError("seasonal_decomposition 需要样本数不小于 2 倍周期"
                         "（当前 n=%d, period=%d）" % (n, period))
    if model not in ("additive", "multiplicative"):
        raise ValueError("model 只能是 'additive'（加法）或 'multiplicative'（乘法）")

    xs = df[x].to_numpy()
    vals = df[y].to_numpy(float)
    t = np.arange(n)
    phases = t % period
    trend = (pd.Series(vals)
             .rolling(period, center=True, min_periods=max(2, period // 2))
             .mean().to_numpy(float))
    valid = np.isfinite(trend)
    if valid.sum() < period:
        raise ValueError("有效趋势点不足，无法估计季节项")

    if model == "additive":
        proxy = np.where(valid, vals - trend, np.nan)
        means = np.array([np.nanmean(proxy[phases == p]) for p in range(period)])
        means = means - np.nanmean(means)
        seasonal = means[phases]
        residual = vals - trend - seasonal
    else:
        ratio = np.where(valid & (np.abs(trend) > 1e-12), vals / trend, np.nan)
        means = np.array([np.nanmean(ratio[phases == p]) for p in range(period)])
        means = means / np.where(np.abs(np.nanmean(means)) > 1e-12,
                                 np.nanmean(means), 1.0)
        seasonal = means[phases]
        denom = trend * seasonal
        residual = np.where(np.abs(denom) > 1e-12, vals / denom, np.nan)

    fig, axes = style.figure(kind=fig_kind, nrows=3, ncols=1, sharex=True)
    w, h = fig.get_size_inches()
    fig.set_size_inches(w, h * 1.55)
    axes = np.asarray(axes).ravel()
    colors = cfg.palette(3)

    axes[0].plot(xs, vals, color="#9AA5B1", lw=1.0, label="Observed", zorder=2)
    axes[0].plot(xs, trend, color=colors[0], lw=cfg.line_width,
                 label="Trend", zorder=3)
    axes[1].plot(xs, seasonal, color=colors[1], lw=cfg.line_width, zorder=3)
    axes[1].axhline(0, color="#555555", lw=0.8, zorder=1)
    axes[2].plot(xs, residual, color=colors[2], lw=1.0, zorder=3)
    axes[2].axhline(0, color="#555555", lw=0.8, zorder=1)

    axes[0].set_title("Observed vs trend")
    axes[1].set_title("Seasonal component")
    axes[2].set_title("Residual")
    style.finalize(axes[0], ylabel=y, legend=True)
    style.finalize(axes[1], ylabel="Seasonal", legend=False)
    style.finalize(axes[2], xlabel=x, ylabel="Residual", legend=False)
    _sparse_time_axis(axes[-1], df[x])
    style.panel_labels(axes)
    if title:
        fig.suptitle(title, fontsize=cfg.title_size + 1)
    fig.tight_layout()
    return fig, axes


def _segment_sse(y: np.ndarray, a: int, b: int) -> float:
    """区间 [a, b) 内围绕常数的残差平方和（O(1) 计算）。"""
    s = float(y[a:b].sum())
    return float((y[a:b] ** 2).sum() - s * s / max(b - a, 1))


def changepoint_line(data: Any, x: str, y: str, max_points: int = 2,
                     min_seg: int = 8, threshold: float = 0.05,
                     title: Optional[str] = None, ax=None,
                     fig_kind: str = "full"):
    """折线 + 结构变点：二分搜索使段内平方误差下降最多的切点。

    只标 ``max_points`` 个变点（默认 2），且相邻标签错开高度；否则变点
    密集时文字必然互压。每段再叠一条最小二乘拟合线，展示斜率而非仅均值跳变。
    返回 ``(fig, ax)``。
    """
    cfg = style.ensure()
    df = _clean_series(data, x, y)
    n = len(df)
    if n < 4 or df[x].nunique(dropna=True) < 2:
        raise ValueError("changepoint_line 至少需要 4 个有限点且 x 至少有 2 个不同值")
    xs = df[x].to_numpy()
    vals = df[y].to_numpy(float)
    t = np.arange(n)
    max_points = int(np.clip(max_points, 0, 4))
    min_seg = max(3, int(min_seg))

    segments = [(0, n)]
    cps: list[int] = []
    for _ in range(max_points):
        best = None
        for si, (a, b) in enumerate(segments):
            if b - a < 2 * min_seg:
                continue
            base_sse = _segment_sse(vals, a, b)
            for s in range(a + min_seg, b - min_seg + 1):
                sse = _segment_sse(vals, a, s) + _segment_sse(vals, s, b)
                if best is None or sse < best[0]:
                    best = (sse, si, s, base_sse)
        if best is None:
            break
        sse, si, split, base_sse = best
        if (base_sse - sse) / max(base_sse, 1e-12) < threshold:
            break
        a, b = segments.pop(si)
        segments.extend([(a, split), (split, b)])
        segments.sort()
        cps.append(split)

    fig, ax, _ = resolve_axes(ax, fig_kind)
    colors = cfg.palette(2)
    ax.plot(xs, vals, color="#9AA5B1", lw=1.0, label=y, zorder=2)
    for i, (a, b) in enumerate(segments):
        if b - a < 2:
            continue
        slope, intercept = np.polyfit(t[a:b], vals[a:b], 1)
        fit = np.polyval([slope, intercept], t[a:b])
        ax.plot(xs[a:b], fit, color=colors[0], lw=cfg.line_width,
                ls="--" if i else "-",
                label="Piecewise fit" if i == 0 else None, zorder=3)

    # 变点竖线与文字放在 axes 坐标系：日期型 x 也能定位，且不会被数据遮挡。
    span = float(np.nanmax(vals) - np.nanmin(vals)) or 1.0
    ax.set_ylim(float(np.nanmin(vals)) - 0.06 * span,
                float(np.nanmax(vals)) + 0.22 * span)
    for i, s in enumerate(sorted(cps)):
        ax.axvline(xs[s], color=colors[1], lw=1.0, ls=":", zorder=1)
        # 两个变点靠得太近时只画线不写字，避免注释重叠
        if i and abs(float(t[s] - t[sorted(cps)[i - 1]])) / max(n, 1) < 0.10:
            continue
        ax.text(xs[s], 1.02 + 0.055 * (i % 2), f"CP{i + 1}",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=cfg.base_size - 1, color=colors[1])
    _sparse_time_axis(ax, df[x])
    style.finalize(ax, title=title, xlabel=x, ylabel=y, legend=True)
    return fig, ax


def stage_heatmap(data: Any, x: str, y: str, value: str, bins: int = 12,
                  cmap: Optional[str] = None, max_categories: int = 12,
                  title: Optional[str] = None, ax=None, fig_kind: str = "full"):
    """阶段演化热力图：横轴按时间/连续量分箱，纵轴为分组，颜色为均值。

    这是气候与水文论文里常用的 Hovmöller 式表达，比十几条折线更容易看出
    "哪个阶段的哪一组先变化"。格内不标数值——分箱后逐格标注必然压字，
    量级交给色条。返回 ``(fig, ax)``。
    """
    cfg = style.ensure()
    df = utils.frame(data)
    utils.require_columns(df, [x, y, value])
    sub = df.loc[:, [x, y, value]].dropna().copy()
    sub[value] = pd.to_numeric(sub[value], errors="coerce")
    sub = sub.dropna(subset=[value])
    if sub.empty:
        raise ValueError("stage_heatmap 没有可用数值")

    is_dt = pd.api.types.is_datetime64_any_dtype(sub[x])
    if is_dt:
        # pandas 2.x 的 Series.astype('int64') 对 datetime64 返回微秒，
        # 直接喂给 pd.to_datetime 会全部显示成 1970-01。用 Timestamp.value
        # 取纳秒整数才是日期刻度的正确输入。
        xv = sub[x].map(lambda v: pd.Timestamp(v).value).to_numpy(float)
    else:
        xv = pd.to_numeric(sub[x], errors="coerce").to_numpy(float)
    ok = np.isfinite(xv)
    sub, xv = sub.loc[ok].copy(), xv[ok]
    if len(sub) < 4:
        raise ValueError("stage_heatmap 至少需要 4 个有效样本")

    keep = list(sub[y].astype(str).value_counts().head(max_categories).index)
    sub = sub.loc[sub[y].astype(str).isin(keep)].copy()
    cats = [str(c)[:10] for c in keep]
    bins = int(np.clip(bins, 2, max(2, pd.unique(xv).size)))
    edges = np.linspace(float(xv.min()), float(xv.max()), bins + 1)
    sub["_bin"] = np.clip(np.digitize(xv, edges[1:-1]), 0, bins - 1)
    sub["_cat"] = sub[y].astype(str).map(lambda c: str(c)[:10])

    mat = np.full((len(cats), bins), np.nan)
    grouped = sub.groupby(["_cat", "_bin"])[value].mean()
    for (cat, b), v in grouped.items():
        mat[cats.index(cat), int(b)] = float(v)
    if not np.isfinite(mat).any():
        raise ValueError("stage_heatmap 分箱后没有有效均值")

    fig, ax, _ = resolve_axes(ax, fig_kind)
    im = ax.imshow(mat, aspect="auto", origin="lower",
                   cmap=cmap or cfg.sequential,
                   extent=[-0.5, bins - 0.5, -0.5, len(cats) - 0.5])

    tick_idx = np.unique(np.linspace(0, bins - 1, min(8, bins)).astype(int))
    if is_dt:
        tick_labels = [pd.to_datetime(int(edges[i + 1])).strftime("%Y-%m")
                       for i in tick_idx]
    else:
        tick_labels = [f"{edges[i + 1]:.0f}" if abs(edges[i + 1]) >= 10
                       else f"{edges[i + 1]:.1f}" for i in tick_idx]
    ax.set_xticks(tick_idx)
    ax.set_xticklabels(tick_labels, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(cats)))
    ax.set_yticklabels(cats)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"Mean {value}")
    style.finalize(ax, title=title, xlabel=x, ylabel=y, legend=False)
    return fig, ax


def evolution_snapshots(data: Any, group: str, y: str, value: str,
                        max_panels: int = 6, max_items: int = 8,
                        title: Optional[str] = None, ax=None,
                        fig_kind: str = "full"):
    """时间截面小多图：每个阶段一幅横向条形，横轴尺度全图统一。

    固定尺度是关键——各面板自适应横轴会让"增长"在视觉上消失。分组超过
    ``max_items`` 时按总体均值保留前几组，面板超过 ``max_panels`` 时等距抽样。
    返回 ``(fig, axes)``。
    """
    cfg = style.ensure()
    df = utils.frame(data)
    utils.require_columns(df, [group, y, value])
    sub = df.loc[:, [group, y, value]].dropna().copy()
    sub[value] = pd.to_numeric(sub[value], errors="coerce")
    sub = sub.dropna(subset=[value])
    if sub.empty:
        raise ValueError("evolution_snapshots 没有可用数值")

    groups = list(pd.unique(sub[group]))
    max_panels = max(1, int(max_panels))
    if len(groups) > max_panels:
        pick = np.unique(np.linspace(0, len(groups) - 1, max_panels).astype(int))
        groups = [groups[i] for i in pick]
    ranking = sub.groupby(y)[value].mean().sort_values(ascending=False)
    cats = [str(c)[:8] for c in ranking.head(max_items).index]
    sub["_cat"] = sub[y].astype(str).map(lambda c: str(c)[:8])

    means = []
    for g in groups:
        part = sub.loc[sub[group] == g].groupby("_cat")[value].mean().reindex(cats)
        means.append(part.to_numpy(float))
    lo = float(np.nanmin(np.concatenate(means)))
    hi = float(np.nanmax(np.concatenate(means)))
    pad = max((hi - lo) * 0.08, abs(hi) * 0.02, 1e-6)

    n_panels = len(groups)
    fig, axes, _ = resolve_axes(ax, fig_kind, nrows=1, ncols=n_panels,
                                sharex=True, sharey=True, squeeze=False)
    axes = flatten(axes)
    w, h = fig.get_size_inches()
    if n_panels > 1:
        fig.set_size_inches(w * min(1.55, 0.75 + 0.16 * n_panels), h)
    color = cfg.palette(1)[0]
    ticks = np.arange(len(cats))
    for i, (ax_i, g, vals) in enumerate(zip(axes, groups, means)):
        ax_i.barh(ticks, vals, height=0.68, color=color, zorder=3)
        ax_i.set_yticks(ticks)
        ax_i.set_yticklabels(cats)
        ax_i.invert_yaxis()
        ax_i.set_xlim(lo - pad, hi + pad)
        ax_i.set_title(str(g)[:12], fontsize=cfg.base_size)
        style.finalize(ax_i, xlabel=value if i == 0 else None, legend=False)
    if title:
        fig.suptitle(title, fontsize=cfg.title_size + 1)
    fig.tight_layout()
    return fig, axes if n_panels > 1 else axes[0]
