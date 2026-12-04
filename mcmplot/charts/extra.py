# -*- coding: utf-8 -*-
"""extra.py —— 扩展图型：构成、贡献、分布矩阵与三维图。

补齐 plot_bank 中已验证、但 mcmplot 首版尚未覆盖的高价值图型：
堆叠柱/面积、正负柱、小提琴、蜂群、成对散点矩阵、峰峦、平行坐标、
矩形树图、漏斗图、旭日图、三维曲面。

约定与主图型一致：输入 DataFrame/序列，返回 ``(fig, ax)``，不落盘。
"""
from __future__ import annotations

import warnings
from typing import Any, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon, Rectangle, Wedge

from .. import style, utils
from ._base import resolve_axes

__all__ = [
    "stacked_bar", "stacked_area", "signed_bars", "violin_compare",
    "swarm", "pair_matrix", "ridge", "parallel_coords", "treemap",
    "funnel", "sunburst", "surface_3d", "kde_dist", "joint_scatter",
    "facet_panel", "wordcloud",
]


def stacked_bar(data: Any, x: str, cols: Sequence[str], normalize: bool = False,
                title: Optional[str] = None, xlabel: Optional[str] = None,
                ylabel: Optional[str] = None, ax=None, fig_kind: str = "full",
                palette: Optional[List[str]] = None, legend: bool = True,
                **kwargs):
    """构成堆叠柱状图。``cols`` 为宽表中的构成列；normalize=True 画 100% 堆叠。

    图例默认置于坐标区**上方**（不在数据区内），避免压住柱形。
    """
    cfg = style.ensure()
    df = utils.frame(data)
    utils.require_columns(df, [x] + list(cols))
    vals = df[list(cols)].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    if normalize:
        row = vals.sum(axis=1, keepdims=True)
        vals = np.divide(vals, row, out=np.zeros_like(vals), where=row != 0) * 100
    fig, ax, _ = resolve_axes(ax, fig_kind)
    colors = palette or cfg.palette(len(cols))
    bottom = np.zeros(len(df))
    for i, c in enumerate(cols):
        ax.bar(df[x].astype(str), vals[:, i], bottom=bottom, label=str(c),
               color=colors[i], width=0.82, zorder=3, **kwargs)
        bottom += vals[:, i]
    # 顶部留白，给图例腾出空间（堆叠柱常顶到 100%，图例会压住）
    top = float(np.nanmax(bottom)) if len(bottom) else 1.0
    ax.set_ylim(0, top * 1.16 if top > 0 else 1.0)
    style.finalize(ax, title=title, xlabel=xlabel or x,
                   ylabel=ylabel or ("Share (%)" if normalize else None),
                   legend=False)
    if legend:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=min(len(cols), 4),
                  frameon=cfg.legend_frame)
        if title:
            ax.set_title(title, pad=34)
    return fig, ax


def stacked_area(data: Any, x: str, cols: Sequence[str],
                 title: Optional[str] = None, xlabel: Optional[str] = None,
                 ylabel: Optional[str] = None, ax=None, fig_kind: str = "full",
                 palette: Optional[List[str]] = None):
    """堆叠面积图（构成随时间演化）。输入宽表，先按 x 排序。

    图例置于坐标区上方，避免压住面积区。
    """
    cfg = style.ensure()
    df = utils.frame(data)
    utils.require_columns(df, [x] + list(cols))
    df = df.sort_values(x)
    vals = [df[c].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float) for c in cols]
    fig, ax, _ = resolve_axes(ax, fig_kind)
    colors = palette or cfg.palette(len(cols))
    ax.stackplot(df[x], vals, labels=[str(c) for c in cols], colors=colors,
                 alpha=0.9, edgecolor="none")
    # 无 ylabel 时审查器报 missing_axis_label：构成图也要交代纵轴量纲。
    style.finalize(ax, title=title, xlabel=xlabel or x,
                   ylabel=ylabel or "Value", legend=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncol=min(len(cols), 4), frameon=cfg.legend_frame)
    if title:
        ax.set_title(title, pad=34)
    return fig, ax


def signed_bars(labels: Sequence[str], values: Sequence[float],
                title: Optional[str] = None, xlabel: Optional[str] = None,
                ylabel: Optional[str] = None, fmt: str = "auto",
                annotate: bool = True, ax=None, fig_kind: str = "full", **kwargs):
    """正负贡献柱状图：正=蓝、负=橙（避开红绿语义对撞）。"""
    cfg = style.ensure()
    labels = list(labels)
    vals = np.asarray(values, dtype=float)
    fig, ax, _ = resolve_axes(ax, fig_kind)
    colors = [cfg.semantic["positive"] if v >= 0 else cfg.semantic["negative"] for v in vals]
    bars = ax.bar(np.arange(len(vals)), vals, color=colors, width=0.62, zorder=3, **kwargs)
    ax.set_xticks(np.arange(len(vals)), labels)
    if annotate:
        span = float(np.nanmax(np.abs(vals))) or 1.0
        off = 0.02 * span
        spec = utils._auto_fmt(vals) if fmt == "auto" else fmt
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (off if v >= 0 else -off),
                    format(v, spec), ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=cfg.base_size - 0.5)
    style.finalize(ax, title=title, xlabel=xlabel, ylabel=ylabel, legend=False, zero_line=True)
    return fig, ax


def violin_compare(data: Any, x: str, y: str, hue: Optional[str] = None,
                   title: Optional[str] = None, xlabel: Optional[str] = None,
                   ylabel: Optional[str] = None, showmeans: bool = True,
                   ax=None, fig_kind: str = "full", palette: Optional[List[str]] = None):
    """小提琴图（核密度形态对比）。``hue`` 存在时按组并排。"""
    cfg = style.ensure()
    df = utils.as_long(data, x, y, hue)
    fig, ax, _ = resolve_axes(ax, fig_kind)
    cats = list(df[x].drop_duplicates())
    names = list(df[hue].drop_duplicates()) if hue else [None]
    colors = palette or cfg.palette(len(names))
    width = 0.78 / max(len(names), 1)
    positions, groups, labels = [], [], []
    for i, c in enumerate(cats):
        for j, s in enumerate(names):
            sub = df[df[x] == c]
            if hue:
                sub = sub[sub[hue] == s]
            arr = utils.to_array(sub[y])
            if arr.size < 2:
                continue
            positions.append(i + (j - (len(names) - 1) / 2) * width)
            groups.append(arr)
            labels.append(str(s) if hue else str(c))
    if not groups:
        plt.close(fig)
        raise ValueError("violin_compare 每组至少需要 2 个有限值")
    vp = ax.violinplot(groups, positions=positions, widths=width * 0.9,
                       showmeans=showmeans, showextrema=False, points=80)
    for j, body in enumerate(vp["bodies"]):
        body.set_facecolor(colors[j % len(names)])
        body.set_alpha(0.55)
        body.set_edgecolor("none")
    if showmeans and "cmeans" in vp:
        vp["cmeans"].set_color([colors[j % len(names)] for j in range(len(groups))])
        vp["cmeans"].set_linewidth(2.0)
    ax.set_xticks(np.arange(len(cats)), cats)
    style.finalize(ax, title=title, xlabel=xlabel or x, ylabel=ylabel or y, legend=False)
    return fig, ax


def swarm(data: Any, x: str, y: str, hue: Optional[str] = None,
          size: float = 12, seed: int = 7, title: Optional[str] = None,
          xlabel: Optional[str] = None, ylabel: Optional[str] = None,
          ax=None, fig_kind: str = "column", palette: Optional[List[str]] = None):
    """蜂群散点：确定性抖动，避免依赖 seaborn 的 swarmplot。"""
    cfg = style.ensure()
    df = utils.as_long(data, x, y, hue)
    fig, ax, _ = resolve_axes(ax, fig_kind)
    cats = list(df[x].drop_duplicates())
    names = list(df[hue].drop_duplicates()) if hue else [None]
    colors = palette or cfg.palette(len(names))
    rng = np.random.default_rng(seed)
    for i, c in enumerate(cats):
        for j, s in enumerate(names):
            sub = df[df[x] == c]
            if hue:
                sub = sub[sub[hue] == s]
            arr = utils.to_array(sub[y])
            if arr.size == 0:
                continue
            jitter = rng.uniform(-0.20, 0.20, arr.size)
            offset = (j - (len(names) - 1) / 2) * 0.34
            ax.scatter(np.full(arr.size, i + offset) + jitter, arr, s=size,
                       color=colors[j], alpha=0.75, edgecolor="white", lw=0.4,
                       label=str(s) if (hue and i == 0) else None, zorder=3)
    ax.set_xticks(np.arange(len(cats)), cats)
    style.finalize(ax, title=title, xlabel=xlabel or x, ylabel=ylabel or y, legend=bool(hue))
    return fig, ax


def pair_matrix(data: Any, cols: Optional[Sequence[str]] = None,
                hue: Optional[str] = None, fig_kind: str = "tall",
                palette: Optional[List[str]] = None):
    """成对散点矩阵：对角为分布密度，非对角为散点（下三角）。

    返回 ``(fig, axes)``；不写盘。"""
    cfg = style.ensure()
    df = utils.frame(data)
    cols = list(cols) if cols is not None else [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    utils.require_columns(df, cols)
    n = len(cols)
    if n < 2:
        raise ValueError("pair_matrix 至少需要 2 个数值列")
    fig, axes = plt.subplots(n, n, figsize=cfg.sizes[fig_kind])
    colors = palette or cfg.palette(len(df[hue].drop_duplicates()) if hue else 1)
    groups = list(df[hue].drop_duplicates()) if hue else [None]
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if i == j:
                for k, g in enumerate(groups):
                    sub = df if g is None else df[df[hue] == g]
                    v = utils.to_array(sub[cols[i]])
                    if v.size > 2:
                        dens = np.exp(-0.5 * ((np.linspace(v.min(), v.max(), 100) - v.mean()) / (v.std() or 1)) ** 2)
                        grid = np.linspace(v.min(), v.max(), 100)
                        ax.plot(grid, dens, color=colors[k], lw=cfg.line_width)
                ax.set_yticks([])
            elif i > j:
                for k, g in enumerate(groups):
                    sub = df if g is None else df[df[hue] == g]
                    ax.scatter(sub[cols[j]], sub[cols[i]], s=7, alpha=0.55,
                               color=colors[k], edgecolor="none",
                               label=str(g) if (hue and i == n - 1 and j == 0) else None)
            else:
                ax.axis("off")
            if i == n - 1:
                ax.set_xlabel(cols[j], fontsize=cfg.base_size - 1)
            if j == 0:
                ax.set_ylabel(cols[i], fontsize=cfg.base_size - 1)
            # 共享坐标的矩阵图只在最外圈标变量名：底行标 x，左列标 y
            skip = set()
            if i != n - 1:
                skip.add("xlabel")
            if j != 0:
                skip.add("ylabel")
            if skip:
                ax._mcm_skip_axis_labels = skip
            ax.tick_params(labelsize=cfg.base_size - 2)
    if hue:
        axes[n - 1, 0].legend(loc="upper right", frameon=cfg.legend_frame, fontsize=cfg.legend_size)
    fig.tight_layout()
    return fig, axes


def ridge(data: Any, x: str, hue: Optional[str] = None, n_bins: int = 30,
          overlap: float = 0.85, title: Optional[str] = None,
          ax=None, fig_kind: str = "full", palette: Optional[List[str]] = None):
    """峰峦图（ridgeline）：多组分布沿 y 轴错位叠加。"""
    cfg = style.ensure()
    df = utils.frame(data)
    utils.require_columns(df, [x] + ([hue] if hue else []))
    groups = [(None, df)] if not hue else list(df.groupby(hue, sort=False, observed=True))
    fig, ax, _ = resolve_axes(ax, fig_kind)
    colors = palette or cfg.palette(len(groups))
    for i, (name, sub) in enumerate(groups):
        v = utils.to_array(sub[x])
        if v.size == 0:
            continue
        counts, edges = np.histogram(v, bins=n_bins, density=True)
        if counts.max() > 0:
            counts = counts / counts.max()
        centers = (edges[:-1] + edges[1:]) / 2
        base = i * overlap
        ax.fill_between(centers, base, base + counts * 0.8, color=colors[i],
                        alpha=0.72, edgecolor="white", lw=0.5)
        ax.plot(centers, base + counts * 0.8, color=colors[i], lw=0.9)
        # 组名放坐标区左外侧：放在 centers[0]（密度曲线起点）会被曲线穿过，
        # 反馈闭环 v5 实测 "M" 被折线穿。
        ax.text(-0.012, base, str(name), transform=ax.transAxes,
                fontsize=max(cfg.base_size - 2, 8.0), ha="right", va="center")
    ax.set_yticks([])
    ax.set_xlabel(x, fontsize=cfg.base_size - 1)
    ax.set_title(title) if title else None
    ax.spines["left"].set_visible(False)
    ax.grid(False, axis="y")
    return fig, ax


def parallel_coords(data: Any, cols: Sequence[str], hue: Optional[str] = None,
                    title: Optional[str] = None, ax=None, fig_kind: str = "full",
                    palette: Optional[List[str]] = None):
    """平行坐标图：多情景/多指标对比，各指标按列做 Min-Max 归一化。"""
    cfg = style.ensure()
    df = utils.frame(data)
    utils.require_columns(df, list(cols))
    fig, ax, _ = resolve_axes(ax, fig_kind)
    xs = np.arange(len(cols))
    # 归一化必须在全表上做：若按 hue 分组，每组可能只有 1 行，min==max 会退化成 0.5
    norm = df.copy()
    for c in cols:
        norm[c] = utils.normalize_minmax(pd.to_numeric(norm[c], errors="coerce").to_numpy(float))
    groups = [(None, norm)] if not hue else list(norm.groupby(hue, sort=False, observed=True))
    colors = palette or cfg.palette(len(groups))
    for i, (name, sub) in enumerate(groups):
        ys = [sub[c].to_numpy(float) for c in cols]
        for k, row in enumerate(np.column_stack(ys)):
            ax.plot(xs, row, color=colors[i], alpha=0.55, lw=cfg.line_width * 0.7,
                    label=str(name) if (hue and k == 0) else None)
    ax.set_xticks(xs, cols)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("Normalized value", fontsize=cfg.base_size - 1)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles[:len(groups)], labels[:len(groups)],
                  loc=cfg.legend_loc, frameon=cfg.legend_frame)
    style.finalize(ax, title=title, legend=False)
    return fig, ax


def treemap(labels: Sequence[str], values: Sequence[float],
            title: Optional[str] = None, min_label_size: float = 0.03,
            ax=None, fig_kind: str = "square", palette: Optional[List[str]] = None):
    """矩形树图：按面积递归二分排列，矩形的面积与数值成正比。"""
    cfg = style.ensure()
    labels = list(labels)
    vals = np.abs(np.asarray(values, dtype=float))
    total = vals.sum()
    if total <= 0:
        raise ValueError("values 的绝对值之和必须大于 0")
    order = np.argsort(-vals)
    labels, vals = [labels[i] for i in order], vals[order]
    fig, ax, _ = resolve_axes(ax, fig_kind)
    ax._mcm_no_axis_labels = True   # 非直角坐标图型，无 x/y 量纲
    colors = palette or cfg.palette(len(vals))

    def split(sizes, x, y, dx, dy, out):
        if not len(sizes):
            return
        if len(sizes) == 1:
            out.append((x, y, dx, dy))
            return
        s = sum(sizes)
        acc, cut = 0.0, 1
        for i, v in enumerate(sizes):
            acc += v
            cut = i + 1
            if acc / s >= 0.5:
                break
        first, second = sizes[:cut], sizes[cut:]
        if dx >= dy:
            w = dx * sum(first) / s
            split(first, x, y, w, dy, out)
            split(second, x + w, y, dx - w, dy, out)
        else:
            h = dy * sum(first) / s
            split(first, x, y, dx, h, out)
            split(second, x, y + h, dx, dy - h, out)

    rects: List[Tuple[float, float, float, float]] = []
    split(list(vals), 0.0, 0.0, 1.0, 1.0, rects)
    for i, (rx, ry, rw, rh) in enumerate(rects):
        ax.add_patch(Rectangle((rx, ry), rw, rh, facecolor=colors[i],
                               edgecolor="white", lw=0.8))
        if rw * rh >= min_label_size:
            ax.text(rx + rw / 2, ry + rh / 2, labels[i], ha="center", va="center",
                    fontsize=cfg.base_size - 2, color="white", wrap=True)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(title) if title else None
    return fig, ax


def funnel(stages: Sequence[str], values: Sequence[float],
           title: Optional[str] = None, ax=None, fig_kind: str = "column",
           palette: Optional[List[str]] = None):
    """漏斗图：阶段转化率示意。宽度与 value 成正比。"""
    cfg = style.ensure()
    stages = list(stages)
    vals = np.abs(np.asarray(values, dtype=float))
    fig, ax, _ = resolve_axes(ax, fig_kind)
    ax._mcm_no_axis_labels = True   # 非直角坐标图型，无 x/y 量纲
    colors = palette or cfg.palette(len(vals))
    vmax = vals.max() if vals.size else 1.0
    for i in range(len(vals) - 1):
        w0, w1 = vals[i] / vmax, vals[i + 1] / vmax
        poly = Polygon([(-w0 / 2, i), (w0 / 2, i), (w1 / 2, i + 1), (-w1 / 2, i + 1)],
                       closed=True, facecolor=colors[i], edgecolor="white", lw=0.8)
        ax.add_patch(poly)
        ax.text(0, i + 0.5, "%s  %.3g" % (stages[i], vals[i]), ha="center", va="center",
                fontsize=cfg.base_size - 1, color="white")
    if vals.size:
        ax.text(0, vals.size - 0.5, "%s  %.3g" % (stages[-1], vals[-1]),
                ha="center", va="center", fontsize=cfg.base_size - 1, color="white")
    ax.set_xlim(-0.62, 0.62)
    ax.set_ylim(-0.15, max(len(vals) - 0.85, 0.8))
    ax.axis("off")
    ax.set_title(title) if title else None
    return fig, ax


def sunburst(labels: Sequence[str], parents: Sequence[Optional[str]],
             values: Sequence[float], title: Optional[str] = None,
             ax=None, fig_kind: str = "square", palette: Optional[List[str]] = None):
    """两层旭日图：内圈为父节点，外圈为子节点（比例由 value 决定）。"""
    cfg = style.ensure()
    labels = list(labels)
    parents = list(parents)
    vals = np.asarray(values, dtype=float)
    roots = [i for i, p in enumerate(parents) if p is None or p == ""]
    children = {i: [] for i in roots}
    for i, p in enumerate(parents):
        if i in roots:
            continue
        key = next((r for r in roots if labels[r] == p), None)
        if key is not None:
            children[key].append(i)
    fig, ax, _ = resolve_axes(ax, fig_kind)
    ax._mcm_no_axis_labels = True   # 非直角坐标图型，无 x/y 量纲
    colors = palette or cfg.palette(len(labels))
    root_total = sum(vals[children[r]].sum() if children[r] else vals[r] for r in roots)
    theta = 0.0
    for ri, r in enumerate(roots):
        span = 360.0 * (vals[children[r]].sum() if children[r] else vals[r]) / (root_total or 1)
        ax.add_patch(Wedge((0, 0), 0.52, theta, theta + span, width=0.28,
                           facecolor=colors[ri % len(colors)], edgecolor="white", lw=0.9))
        t = ax.text(0.38 * np.cos(np.radians(theta + span / 2)),
                    0.38 * np.sin(np.radians(theta + span / 2)), labels[r],
                    ha="center", va="center", fontsize=cfg.base_size - 2, color="white")
        # 环内居中标注是旭日图的设计意图，不算压数据
        t._mcm_label_on_data = True
        sub = children[r]
        if sub:
            sub_total = vals[sub].sum() or 1
            start = theta
            for j, c in enumerate(sub):
                w = span * vals[c] / sub_total
                ax.add_patch(Wedge((0, 0), 0.84, start, start + w, width=0.30,
                                   facecolor=colors[(ri + j + 1) % len(colors)],
                                   edgecolor="white", lw=0.9, alpha=0.85))
                start += w
        theta += span
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title) if title else None
    return fig, ax


def surface_3d(X: Any, Y: Any, Z: Any, title: Optional[str] = None,
               cmap: str = "viridis", cbar_label: Optional[str] = None,
               stride: int = 1, fig_kind: str = "column"):
    """三维曲面图：X/Y 为网格或 1D 坐标，Z 为二维高度场。返回 (fig, ax)。"""
    cfg = style.ensure()
    X, Y, Z = np.asarray(X, float), np.asarray(Y, float), np.asarray(Z, float)
    if Z.ndim != 2:
        raise ValueError("surface_3d 的 Z 必须是二维高度场；当前 Z 是 %d 维。"
                         "请先把 (lon, lat, value) 网格化成二维矩阵再传入" % Z.ndim)
    if X.ndim == 1 and Y.ndim == 1:
        X, Y = np.meshgrid(X, Y)
    if X.shape != Z.shape or Y.shape != Z.shape:
        raise ValueError("surface_3d 的 X/Y 网格形状 %s 与 Z 的 %s 不一致"
                         % (str(X.shape), str(Z.shape)))
    fig = plt.figure(figsize=cfg.sizes[fig_kind])
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(X, Y, Z, cmap=cmap, rstride=stride, cstride=stride,
                           linewidth=0, antialiased=True, alpha=0.95)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.tick_params(labelsize=cfg.base_size - 2)
    cb = fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.1)
    if cbar_label:
        cb.set_label(cbar_label, fontsize=cfg.base_size - 1)
    ax.set_title(title) if title else None
    return fig, ax


def kde_dist(data: Any, x: str, hue: Optional[str] = None, fill: bool = True,
             title: Optional[str] = None, xlabel: Optional[str] = None,
             ax=None, fig_kind: str = "column", palette: Optional[List[str]] = None):
    """核密度分布图（hist_kde 的纯密度版本，可分组）。

    与 ``hist_kde`` 的区别：不画直方图，只画平滑密度曲线，适合多条分布叠放比较。
    """
    from scipy import stats as _stats
    cfg = style.ensure()
    df = utils.frame(data)
    utils.require_columns(df, [x] + ([hue] if hue else []))
    fig, ax, _ = resolve_axes(ax, fig_kind)
    groups = [(None, df)] if not hue else list(df.groupby(hue, sort=False, observed=True))
    colors = palette or cfg.palette(len(groups))
    drawn = 0
    for i, (name, sub) in enumerate(groups):
        v = utils.to_array(sub[x])
        if v.size < 2 or np.unique(v).size < 2:
            continue
        drawn += 1
        grid = np.linspace(v.min(), v.max(), 200)
        try:
            dens = _stats.gaussian_kde(v)(grid)
        except (ValueError, np.linalg.LinAlgError):
            dens = np.zeros_like(grid)
        ax.plot(grid, dens, color=colors[i], lw=cfg.line_width,
                label=str(name) if hue else None)
        if fill:
            ax.fill_between(grid, dens, color=colors[i], alpha=0.16)
    if drawn == 0:
        plt.close(fig)
        raise ValueError("kde_dist 至少需要 2 个有限值且不能全为常数；当前没有可绘制的组")
    style.finalize(ax, title=title, xlabel=xlabel or x,
                   ylabel="Density", legend=bool(hue))
    return fig, ax


def joint_scatter(data: Any, x: str, y: str, hue: Optional[str] = None,
                  title: Optional[str] = None, fig_kind: str = "square",
                  palette: Optional[List[str]] = None):
    """联合散点图：中心散点 + 上方/右侧边际密度。

    返回 ``(fig, axes)``，axes 为 2×2 数组（左上边际、右上空白、
    左下散点、右下边际）。不写盘。
    """
    from scipy import stats as _stats
    cfg = style.ensure()
    df = utils.frame(data)
    utils.require_columns(df, [x, y] + ([hue] if hue else []))
    fig, axes = plt.subplots(2, 2, figsize=cfg.sizes[fig_kind],
                             gridspec_kw={"width_ratios": [4, 1],
                                          "height_ratios": [1, 4]})
    scatter_ax, top_ax, right_ax = axes[1, 0], axes[0, 0], axes[1, 1]
    axes[0, 1].axis("off")
    groups = [(None, df)] if not hue else list(df.groupby(hue, sort=False, observed=True))
    colors = palette or cfg.palette(len(groups))
    drawn = 0
    for i, (name, sub) in enumerate(groups):
        xv = pd.to_numeric(sub[x], errors="coerce").to_numpy(float)
        yv = pd.to_numeric(sub[y], errors="coerce").to_numpy(float)
        mask = np.isfinite(xv) & np.isfinite(yv)
        xv, yv = xv[mask], yv[mask]
        if xv.size < 2:
            continue
        drawn += 1
        c = colors[i]
        scatter_ax.scatter(xv, yv, s=14, alpha=0.6, color=c, edgecolor="none",
                           label=str(name) if hue else None)
        for vals, ax, horizontal in ((xv, top_ax, False), (yv, right_ax, True)):
            grid = np.linspace(vals.min(), vals.max(), 120)
            try:
                dens = _stats.gaussian_kde(vals)(grid)
            except (ValueError, np.linalg.LinAlgError):
                dens = np.zeros_like(grid)
            if horizontal:
                ax.plot(dens, grid, color=c, lw=cfg.line_width)
                ax.fill_betweenx(grid, dens, color=c, alpha=0.15)
            else:
                ax.plot(grid, dens, color=c, lw=cfg.line_width)
                ax.fill_between(grid, dens, color=c, alpha=0.15)
    if drawn == 0:
        plt.close(fig)
        raise ValueError("joint_scatter 至少需要 2 行 (x, y) 同时有限的数据")
    style.finalize(scatter_ax, title=title, xlabel=x, ylabel=y, legend=bool(hue))
    for ax in (top_ax, right_ax):
        ax.tick_params(labelleft=False, labelbottom=False)
        ax.grid(False)
        style.despine(ax)
    top_ax.set_ylabel("")
    right_ax.set_xlabel("")
    fig.tight_layout()
    return fig, axes


def facet_panel(data: Any, x: str, y: str, row: Optional[str] = None,
                col: Optional[str] = None, hue: Optional[str] = None,
                kind: str = "bar", title: Optional[str] = None,
                fig_kind: str = "full", palette: Optional[List[str]] = None):
    """分面网格：按 ``row``/``col`` 拆成多面板，每面板画同一种图型。

    ``kind`` 支持 bar/line/scatter/kde——对应 plot_bank.facet_panel 的
    论文多面板主力版式。返回 ``(fig, axes)``，axes 形状 (nrow, ncol)。
    """
    cfg = style.ensure()
    df = utils.frame(data)
    utils.require_columns(df, [x, y] + [c for c in (row, col, hue) if c])
    rows = list(df[row].drop_duplicates()) if row else [None]
    cols = list(df[col].drop_duplicates()) if col else [None]
    nr, nc = len(rows), len(cols)
    fig, axes = plt.subplots(nr, nc,
                             figsize=(cfg.sizes[fig_kind][0] * max(nc, 1) / 2,
                                      cfg.sizes[fig_kind][1] * max(nr, 1)),
                             squeeze=False)
    hues = list(df[hue].drop_duplicates()) if hue else [None]
    colors = palette or cfg.palette(len(hues))
    for i, rv in enumerate(rows):
        for j, cv in enumerate(cols):
            ax = axes[i, j]
            sub = df
            if row:
                sub = sub[sub[row] == rv]
            if col:
                sub = sub[sub[col] == cv]
            for k, hv in enumerate(hues):
                g = sub if not hue else sub[sub[hue] == hv]
                g = g.dropna(subset=[x, y])
                if g.empty:
                    continue
                xv = g[x].to_numpy()
                yv = pd.to_numeric(g[y], errors="coerce").to_numpy(float)
                label, c = (str(hv) if hue else None), colors[k]
                if kind == "bar":
                    ax.bar(xv.astype(str), yv, color=c, alpha=0.9, label=label, zorder=3)
                elif kind == "line":
                    ax.plot(xv, yv, marker="o", ms=3, lw=cfg.line_width, color=c, label=label)
                elif kind == "scatter":
                    ax.scatter(xv, yv, s=12, alpha=0.6, color=c, label=label)
                elif kind == "kde":
                    v = utils.to_array(yv)
                    if v.size > 2:
                        from scipy import stats as _stats
                        grid = np.linspace(v.min(), v.max(), 120)
                        try:
                            ax.plot(grid, _stats.gaussian_kde(v)(grid),
                                    color=c, lw=cfg.line_width, label=label)
                        except (ValueError, np.linalg.LinAlgError):
                            pass
                else:
                    raise ValueError("kind 只支持 bar/line/scatter/kde")
            strip = " / ".join(str(v) for v in (rv, cv) if v is not None)
            if strip:
                ax.set_title(strip, fontsize=cfg.base_size)
            # 分面网格沿用论文版式：量纲名只标在最外圈，内部面板不重复
            skip = set()
            if i == nr - 1:
                ax.set_xlabel(x, fontsize=cfg.base_size - 1)
            else:
                skip.add("xlabel")
            if j == 0:
                ax.set_ylabel(y, fontsize=cfg.base_size - 1)
            else:
                skip.add("ylabel")
            if skip:
                ax._mcm_skip_axis_labels = skip
            ax.tick_params(labelsize=cfg.base_size - 2)
            handles, labels = ax.get_legend_handles_labels()
            if handles and (i == 0 and j == nc - 1):
                ax.legend(handles, labels, fontsize=cfg.legend_size,
                          frameon=cfg.legend_frame)
    fig.suptitle(title or "", fontsize=cfg.title_size)
    fig.tight_layout()
    return fig, axes


def wordcloud(data: Any, word: str = "word", weight: Optional[str] = None,
              max_words: int = 60, agg: str = "sum",
              min_size: float = 9.0, max_size: float = 32.0,
              rotate_every: int = 0, pad: float = 2.0,
              title: Optional[str] = None, ax=None, fig_kind: str = "full",
              palette: Optional[List[str]] = None, **kwargs):
    """词云：词频/权重映射字号，**确定性螺旋布局**，词与词不重叠。

    与其它图型一样接收 ``DataFrame + 列名``；也接受 ``{词: 权重}`` 映射。
    ``weight=None`` 时按出现次数计频；给了权重列则按 ``agg`` 聚合重复词
    （默认 ``sum``，即词频语义；权重是评分时应传 ``agg="mean"``）。

    实现要点：
    * 不引入 wordcloud 等额外依赖，纯 matplotlib 文本 + 自写避让；
    * 无随机数，同一份数据两次出图完全一致（符合库的可复现约定）；
    * 字号下限硬性抬到 8 pt，避免审查器 ``tiny_font``；
    * 放不下时**跳过并告警**，不缩到看不清、也不互相压字。
    """
    cfg = style.ensure()
    if isinstance(data, Mapping):
        df = pd.DataFrame({word: list(data.keys()), "_w": list(data.values())})
        weight = "_w"
    else:
        df = utils.frame(data)
    utils.require_columns(df, [word])
    terms = df[word].astype(str).str.strip()
    if weight is None:
        counts = terms[terms != ""].value_counts()
        items = [(str(k), float(v)) for k, v in counts.items()]
    else:
        utils.require_columns(df, [weight])
        if agg not in ("sum", "mean", "max", "min"):
            raise ValueError("agg 只支持 sum/mean/max/min")
        tmp = pd.DataFrame({"_t": terms,
                            "_w": pd.to_numeric(df[weight], errors="coerce")})
        tmp = tmp[(tmp["_t"] != "") & tmp["_w"].notna()]
        grouped = tmp.groupby("_t", sort=False)["_w"].agg(agg)
        items = [(str(k), float(v)) for k, v in grouped.items()]
    items = [(t, w) for t, w in items if w > 0]
    if not items:
        raise ValueError("词云需要至少一个正权重词；当前数据为空或权重全为非正数")
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    items = items[:max(1, int(max_words))]

    lo, hi = max(float(min_size), 8.0), max(float(max_size), max(float(min_size), 8.0) + 1.0)
    vals = np.sqrt(np.array([w for _, w in items], float))
    sizes = utils.normalize_minmax(vals, lo, hi) if vals.max() > vals.min() \
        else np.full(len(vals), (lo + hi) / 2.0)

    fig, ax, _ = resolve_axes(ax, fig_kind)
    ax._mcm_no_axis_labels = True   # 非直角坐标图型，无 x/y 量纲
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    colors = palette or cfg.palette(len(items))
    fig.canvas.draw()
    box = ax.get_window_extent()
    x0, y0 = float(box.x0), float(box.y0)
    aw, ah = float(box.width), float(box.height)

    # 一次性量出每个词在最终字号下的真实渲染尺寸（含旋转），
    # 之后的避让只用矩形运算，不必反复重绘。
    probes, spans = [], []
    for i, (term, _) in enumerate(items):
        rot = 90 if (rotate_every and (i + 1) % int(rotate_every) == 0) else 0
        t = ax.text(0.5, 0.5, term, transform=ax.transAxes, fontsize=float(sizes[i]),
                    rotation=rot, ha="center", va="center")
        probes.append(t)
    fig.canvas.draw()
    for t in probes:
        bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
        spans.append((float(bb.width), float(bb.height)))
    for t in probes:
        t.remove()

    placed: List[Tuple[float, float, float, float]] = []
    spots: List[Tuple[int, float, float]] = []
    skipped: List[str] = []
    inset = 2.0
    for i, (term, _) in enumerate(items):
        w, h = spans[i]
        rot = 90 if (rotate_every and (i + 1) % int(rotate_every) == 0) else 0
        spot = None
        for k in range(4000):
            theta = 0.12 * k
            r = 1.7 * theta
            # x 方向按画幅宽高比拉伸，让螺旋贴合横向画布而不是挤成竖条
            px = x0 + aw / 2.0 + r * np.cos(theta) * (aw / ah)
            py = y0 + ah / 2.0 + r * np.sin(theta)
            rx0, ry0, rx1, ry1 = px - w / 2, py - h / 2, px + w / 2, py + h / 2
            if rx0 < x0 + inset or rx1 > x0 + aw - inset:
                continue
            if ry0 < y0 + inset or ry1 > y0 + ah - inset:
                continue
            hit = any(rx0 - pad < bx1 and rx1 + pad > bx0 and
                      ry0 - pad < by1 and ry1 + pad > by0
                      for bx0, by0, bx1, by1 in placed)
            if not hit:
                spot = (px, py, rx0, ry0, rx1, ry1)
                break
        if spot is None:
            skipped.append(term)
            continue
        px, py, rx0, ry0, rx1, ry1 = spot
        placed.append((rx0, ry0, rx1, ry1))
        spots.append((i, px, py))

    # 螺旋只保证"放得下"，词少时会缩在画布中央留下大片空白。
    # 这里把整簇等比放大到贴合画幅：矩形与间距同比缩放，不会新增重叠，
    # 字号只增不减，因此不会破坏 8pt 下限。
    scale = 1.0
    if placed:
        ux0 = min(r[0] for r in placed)
        uy0 = min(r[1] for r in placed)
        ux1 = max(r[2] for r in placed)
        uy1 = max(r[3] for r in placed)
        uw, uh = ux1 - ux0, uy1 - uy0
        if uw > 0 and uh > 0:
            scale = min((aw - 2 * inset) / uw, (ah - 2 * inset) / uh, 1.8)
            scale = max(scale, 1.0)
        ucx, ucy = (ux0 + ux1) / 2.0, (uy0 + uy1) / 2.0
    else:
        ucx, ucy = x0 + aw / 2.0, y0 + ah / 2.0
    for i, px, py in spots:
        term = items[i][0]
        rot = 90 if (rotate_every and (i + 1) % int(rotate_every) == 0) else 0
        fx = (x0 + aw / 2.0 + (px - ucx) * scale - x0) / aw
        fy = (y0 + ah / 2.0 + (py - ucy) * scale - y0) / ah
        ax.text(fx, fy, term, transform=ax.transAxes,
                fontsize=float(sizes[i]) * scale, rotation=rot,
                ha="center", va="center", color=colors[i % len(colors)], **kwargs)

    if skipped:
        warnings.warn("词云有 %d 个词放不下已跳过：%s。可减小 max_words、"
                      "调低 max_size 或换更大画幅。"
                      % (len(skipped), "、".join(skipped[:5])),
                      UserWarning, stacklevel=2)
    # 词云的文字本身就是数据；显式声明，供审查器区分"空白图"与"纯文字图"。
    ax._mcm_text_is_data = True
    ax._mcm_wordcloud_placed = [t for t, _ in items if t not in skipped]
    ax._mcm_wordcloud_skipped = skipped
    style.finalize(ax, title=title, legend=False, grid=False)
    ax.set_axis_off()
    return fig, ax
