# -*- coding: utf-8 -*-
"""timeseries.py —— 时序变化与不确定性表达。

O 奖论文常见做法：多曲线 + 半透明置信带 + 拐点引线标注；灵敏度分析
用 ±10% / ±20% 参数扫描面板；残差诊断用 ACF/PACF 双面板。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from .. import style, utils
from ._base import resolve_axes, flatten

__all__ = ["line_band", "sensitivity_sweep", "acf_pacf"]


def line_band(data: Any, x: str, y: str, ylo: Optional[str] = None,
              yhi: Optional[str] = None, hue: Optional[str] = None,
              marks: Optional[Sequence[Dict[str, Any]]] = None,
              title: Optional[str] = None, xlabel: Optional[str] = None,
              ylabel: Optional[str] = None, ax=None, fig_kind: str = "full",
              palette: Optional[List[str]] = None, legend: bool = True, **kwargs):
    """折线 + 置信带 + 锚点标注。

    * ``ylo/yhi`` 为长表中的上下界列名，存在时用 ``fill_between`` 画半透明带。
    * ``marks`` 形如 ``[{'x': 3, 'y': 9.2, 'text': 'Peak: 9.2 at t=3'}]``，
      在拐点处加引线与文字。
    """
    cfg = style.ensure()
    df = utils.frame(data)
    need = [x, y] + ([hue] if hue else []) + [c for c in (ylo, yhi) if c]
    utils.require_columns(df, need)
    df = df.dropna(subset=[x, y]).copy()
    if df.empty:
        raise ValueError("line_band 没有可用的 (x, y) 有限值")
    if df[x].nunique(dropna=True) < 2:
        raise ValueError("line_band 至少需要 2 个不同 x 值；当前只有 1 个")
    fig, ax, created = resolve_axes(ax, fig_kind)
    groups = [(None, df)] if not hue else list(df.groupby(hue, sort=False, observed=True))
    colors = palette or cfg.palette(len(groups))
    for i, (name, sub) in enumerate(groups):
        sub = sub.sort_values(x)
        xs = sub[x].to_numpy()
        ys = pd.to_numeric(sub[y], errors="coerce").to_numpy(float)
        label = str(name) if hue else None
        ax.plot(xs, ys, color=colors[i], lw=cfg.line_width, label=label, zorder=3, **kwargs)
        if ylo and yhi:
            lo = pd.to_numeric(sub[ylo], errors="coerce").to_numpy(float)
            hi = pd.to_numeric(sub[yhi], errors="coerce").to_numpy(float)
            ax.fill_between(xs, lo, hi, color=colors[i], alpha=0.16, lw=0, zorder=2)
    # 密集时间轴（如 144 个月的 AirPassengers）默认刻度会把标签挤成黑条。
    # 只保留约 8 个刻度，并轻微旋转，保证标签可读。
    if df[x].nunique() > 12:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
        for t in ax.get_xticklabels():
            t.set_rotation(25)
            t.set_horizontalalignment("right")
    if marks:
        for m in marks:
            mx, my, text = m["x"], m.get("y"), m.get("text", "")
            if my is None:
                continue
            ann = ax.annotate(text, xy=(mx, my),
                              xytext=(mx, my + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.10),
                              arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9),
                              fontsize=cfg.base_size - 0.5, ha="center", zorder=5)
            _lift = getattr(ax, "_mcm_lift_anns", None)
            if _lift is None:
                _lift = []
                ax._mcm_lift_anns = _lift
            _lift.append(ann)
            style.lift_annotation_above_data(fig, ax, ann)
    style.finalize(ax, title=title, xlabel=xlabel or x, ylabel=ylabel or y, legend=legend and bool(hue))
    return fig, ax


def sensitivity_sweep(data: Any, x: str, y: str, by: Optional[str] = None,
                      label_map: Optional[Dict[Any, str]] = None,
                      title: Optional[str] = None, xlabel: Optional[str] = None,
                      ylabel: Optional[str] = None, fig_kind: str = "full",
                      palette: Optional[List[str]] = None, sharey: bool = True,
                      ax=None, **kwargs):
    """参数扫描（±10% / ±20%）多面板图。

    输入长表：``x`` = 参数取值，``y`` = 输出，``by``（可选）= 分面变量。
    ``label_map`` 把分面值映射成 “+20% / baseline / -20%” 这类图例文字。
    """
    cfg = style.ensure()
    df = utils.as_long(data, x, y, by)
    facets = [None] if not by else list(df[by].drop_duplicates())
    fig, axes, created = resolve_axes(ax, fig_kind, nrows=1, ncols=len(facets),
                                      sharey=sharey, squeeze=False)
    axes = flatten(axes)
    colors = palette or cfg.palette(len(facets))
    for i, f in enumerate(facets):
        ax_i = axes[i]
        sub = df if f is None else df[df[by] == f]
        sub = sub.sort_values(x)
        lab = label_map.get(f, str(f)) if label_map else (None if f is None else str(f))
        ax_i.plot(sub[x], pd.to_numeric(sub[y], errors="coerce"),
                  color=colors[i], lw=cfg.line_width, marker="o", ms=3.5,
                  label=lab, zorder=3, **kwargs)
        if lab:
            ax_i.legend(loc=cfg.legend_loc, frameon=cfg.legend_frame)
        style.finalize(ax_i, title=lab, xlabel=xlabel or x, ylabel=ylabel or y if i == 0 else None,
                       legend=False)
    if title:
        fig.suptitle(title, fontsize=cfg.title_size + 1)
    if cfg.panel_labels and len(facets) > 1:
        style.panel_labels(axes)
    fig.tight_layout()
    return fig, axes if len(facets) > 1 else axes[0]


def _acf(x: np.ndarray, lags: int) -> np.ndarray:
    x = x - x.mean()
    n = len(x)
    denom = np.dot(x, x)
    if denom == 0:
        return np.zeros(lags + 1)
    return np.array([np.dot(x[:n - k], x[k:]) / denom for k in range(lags + 1)])


def _pacf(x: np.ndarray, lags: int) -> np.ndarray:
    """Levinson-Durbin 递推。"""
    r = _acf(x, lags)
    phi = np.zeros(lags + 1)
    for k in range(1, lags + 1):
        if k == 1:
            phi[k] = r[k]
        else:
            num = r[k] - np.dot(phi[1:k], r[k - 1:0:-1])
            den = 1 - np.dot(phi[1:k], r[1:k])
            phi[k] = num / den if abs(den) > 1e-12 else 0
            phi[1:k] = phi[1:k] - phi[k] * phi[k - 1:0:-1]
    return phi


def acf_pacf(series: Any, lags: int = 20, alpha: float = 0.05,
             title: Optional[str] = None, fig_kind: str = "column",
             color: Optional[str] = None, ax=None):
    """残差诊断双面板：ACF 与 PACF，含 95% 置信带（O 奖论文常见图型）。"""
    cfg = style.ensure()
    x = utils.to_array(series)
    n = len(x)
    if n < 3:
        raise ValueError("series 至少需要 3 个有限值；当前只有 %d 个" % n)
    lags = min(lags, n - 2)
    a, p = _acf(x, lags), _pacf(x, lags)
    bound = 1.96 / np.sqrt(n)
    c = color or cfg.palette(1)[0]
    fig, axes, created = resolve_axes(ax, fig_kind, nrows=2, ncols=1, sharex=True)
    axes = flatten(axes)
    for ax_i, vals, name in zip(axes, [a[1:], p[1:]], ["ACF", "PACF"]):
        ks = np.arange(1, lags + 1)
        ax_i.axhspan(-bound, bound, color="#9CB6CE", alpha=0.35, zorder=1)
        ax_i.vlines(ks, 0, vals, color=c, lw=1.5, zorder=3)
        ax_i.plot(ks, vals, "o", ms=3.5, color=c, zorder=4)
        ax_i.axhline(0, color="#333333", lw=0.8)
        ax_i.set_title(name)
        ax_i.set_ylabel(name)
    style.finalize(axes[-1], xlabel="Lag", legend=False)
    if title:
        fig.suptitle(title, fontsize=cfg.title_size + 1)
    fig.tight_layout()
    return fig, axes
