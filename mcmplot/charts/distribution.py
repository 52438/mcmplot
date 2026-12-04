# -*- coding: utf-8 -*-
"""distribution.py —— 分布与关系诊断（残差检验、回归关系）。"""
from __future__ import annotations

from typing import Any, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from .. import style, utils
from ._base import resolve_axes

__all__ = ["scatter_fit", "hist_kde", "qq_plot"]


def scatter_fit(data: Any, x: str, y: str, hue: Optional[str] = None,
                degree: int = 1, title: Optional[str] = None,
                xlabel: Optional[str] = None, ylabel: Optional[str] = None,
                ax=None, fig_kind: str = "column", palette: Optional[List[str]] = None):
    """散点 + 多项式拟合 + 置信带；输出拟合式到图例。"""
    cfg = style.ensure()
    df = utils.as_long(data, x, y, hue)
    if df.empty:
        raise ValueError("scatter_fit 没有可用的 (x, y) 有限值")
    fig, ax, created = resolve_axes(ax, fig_kind)
    groups = [(None, df)] if not hue else list(df.groupby(hue, sort=False, observed=True))
    colors = palette or cfg.palette(len(groups))
    for i, (name, sub) in enumerate(groups):
        xs, ys = sub[x].to_numpy(float), sub[y].to_numpy(float)
        ax.scatter(xs, ys, s=22, color=colors[i], alpha=0.75, edgecolor="white",
                   lw=0.4, label=str(name) if hue else None, zorder=3)
        if len(xs) >= degree + 2:
            fit = np.polyfit(xs, ys, degree)
            p = np.poly1d(fit)
            grid = np.linspace(xs.min(), xs.max(), 120)
            pred = p(grid)
            resid = ys - p(xs)
            se = np.std(resid, ddof=max(1, len(xs) - degree - 1))
            ax.plot(grid, pred, color=colors[i], lw=cfg.line_width, zorder=4)
            ax.fill_between(grid, pred - 1.96 * se, pred + 1.96 * se,
                            color=colors[i], alpha=0.13, zorder=2)
            if degree == 1 and not hue:
                ax.set_title("y = %.3gx %+.3f  (95%% CI)" % (fit[0], fit[1]))
    style.finalize(ax, title=title, xlabel=xlabel or x, ylabel=ylabel or y, legend=bool(hue))
    return fig, ax


def hist_kde(values: Any, by: Optional[Any] = None, bins: int = 25,
             kde: bool = True, title: Optional[str] = None,
             xlabel: Optional[str] = "Value", ylabel: Optional[str] = "Density",
             ax=None, fig_kind: str = "column", palette: Optional[List[str]] = None):
    """直方图 + 核密度曲线（可选分组）。"""
    cfg = style.ensure()
    vals = utils.to_array(values)
    if vals.size == 0:
        raise ValueError("hist_kde 没有可用的有限值")
    fig, ax, created = resolve_axes(ax, fig_kind)
    if by is None:
        colors = palette or cfg.palette(1)
        ax.hist(vals, bins=bins, density=True, color=colors[0], alpha=0.72,
                edgecolor="white", zorder=3)
        if kde and len(vals) > 2 and np.unique(vals).size > 1:
            x = np.linspace(vals.min(), vals.max(), 200)
            ax.plot(x, stats.gaussian_kde(vals)(x), color=colors[0],
                    lw=cfg.line_width, zorder=4)
    else:
        groups = pd.DataFrame({"value": vals, "group": np.asarray(by).ravel()})
        names = list(groups["group"].drop_duplicates())
        colors = palette or cfg.palette(len(names))
        for i, n in enumerate(names):
            v = groups.loc[groups["group"] == n, "value"].to_numpy(float)
            ax.hist(v, bins=bins, density=True, color=colors[i], alpha=0.45,
                    edgecolor="white", label=str(n), zorder=3)
            if kde and len(v) > 2 and np.unique(v).size > 1:
                x = np.linspace(v.min(), v.max(), 160)
                ax.plot(x, stats.gaussian_kde(v)(x), color=colors[i],
                        lw=cfg.line_width, zorder=4)
    style.finalize(ax, title=title, xlabel=xlabel, ylabel=ylabel, legend=by is not None)
    return fig, ax


def qq_plot(values: Any, dist: str = "norm", title: Optional[str] = None,
            ax=None, fig_kind: str = "column"):
    """Q-Q 图：残差正态性检验的标准证据图。"""
    cfg = style.ensure()
    vals = utils.to_array(values)
    if vals.size < 3:
        raise ValueError("qq_plot 至少需要 3 个有限值；当前只有 %d 个" % vals.size)
    if np.unique(vals).size < 2:
        raise ValueError("qq_plot 需要至少 2 个不同的值才能拟合分位数；"
                         "当前 %d 个值全部相同" % vals.size)
    (osm, osr), (slope, intercept, r) = stats.probplot(vals, dist=dist, fit=True)
    fig, ax, created = resolve_axes(ax, fig_kind)
    ax.scatter(osm, osr, s=20, color=cfg.palette(1)[0], alpha=0.8,
               edgecolor="white", lw=0.4, zorder=3)
    line = np.array([osm.min(), osm.max()])
    ax.plot(line, slope * line + intercept, color=cfg.semantic["negative"],
            lw=cfg.line_width, zorder=4)
    ax.set_title(title or "Q-Q plot (r = %.3f)" % r)
    style.finalize(ax, xlabel="Theoretical quantiles", ylabel="Ordered values", legend=False)
    return fig, ax
