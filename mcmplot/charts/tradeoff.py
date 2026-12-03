# -*- coding: utf-8 -*-
"""tradeoff.py —— 多目标权衡图：帕累托前沿。

与 ``comparison.pareto`` 的区别
------------------------------
``pareto`` 是"贡献排序 + 累计占比"的二八图（一个目标、按类别分解）；
本模块的 ``pareto_front`` 是**多目标优化**里的非支配解前沿：横轴一个
目标、纵轴另一个目标，每个点是一个候选方案，前沿上的点是"再改进一个
目标就必然牺牲另一个"的方案。这是选址 / 调度 / 资源配置类建模题的核心
交付图。

只画图、不写盘，返回 ``(fig, ax)``；不依赖 scipy / sklearn。
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from .. import style, utils
from ._base import resolve_axes

__all__ = ["pareto_front"]


def _frontier_mask(sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
    """非支配解掩码。``sx/sy`` 已统一成"越大越好"，O(n²) 判定。"""
    n = sx.size
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        # j 支配 i：两个目标都不差，且至少一个严格更好
        dominated = ((sx >= sx[i]) & (sy >= sy[i]) &
                     ((sx > sx[i]) | (sy > sy[i])))
        if dominated.any():
            keep[i] = False
    return keep


def _knee_index(sx: np.ndarray, sy: np.ndarray, keep: np.ndarray) -> int:
    """拐点：前沿上到理想点 (1, 1) 归一化距离最小的解。

    前沿上 x 单调，理想点通常不在前沿上；取距理想点最近者作为"性价比"
    最优点，比取端点更有决策意义。输入 ``sx/sy`` 已归一化到 0..1。
    """
    idx = np.flatnonzero(keep)
    dist = np.hypot(1.0 - sx[idx], 1.0 - sy[idx])
    return int(idx[int(np.argmin(dist))])


def pareto_front(data: Any, x: str, y: str, label: Optional[str] = None,
                 maximize_x: bool = False, maximize_y: bool = True,
                 show_knee: bool = True, show_labels: bool = False,
                 max_labels: int = 12, title: Optional[str] = None,
                 xlabel: Optional[str] = None, ylabel: Optional[str] = None,
                 ax=None, fig_kind: str = "full"):
    """帕累托前沿：两目标权衡下的非支配解 + 拐点。

    参数为 ``data`` 的长表，``x`` / ``y`` 是两个目标列；``label`` 给定则
    每个点是一个候选方案的语义名。``maximize_x / maximize_y`` 指明各目标
    方向（默认 x 取最小如成本、y 取最大如效益），内部统一成"越大越好"
    再判定支配关系，因此四种方向组合都支持。

    前沿点用强调色实心圆并用折线相连（按 x 目标排序），被支配点淡灰；
    拐点（距理想点最近的前沿解）用星形单独标出。``show_labels=True`` 时
    给前沿点标 ``label`` 名，超过 ``max_labels`` 个只标拐点与两端。
    返回 ``(fig, ax)``。
    """
    cfg = style.ensure()
    df = utils.frame(data)
    cols = [x, y] + ([label] if label else [])
    utils.require_columns(df, cols)
    sub = df.loc[:, cols].dropna(subset=[x, y]).copy()
    for c in (x, y):
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.dropna(subset=[x, y])
    if len(sub) < 2:
        raise ValueError("pareto_front 至少需要 2 个候选方案")

    xv = sub[x].to_numpy(float)
    yv = sub[y].to_numpy(float)
    sx = xv if maximize_x else -xv
    sy = yv if maximize_y else -yv
    keep = _frontier_mask(sx, sy)
    if not keep.any():
        keep[np.argmax(sx + sy)] = True  # 数值退化时的兜底

    # 归一化到 0..1 只用于拐点判定；画图仍用原目标值
    def _norm(a: np.ndarray) -> np.ndarray:
        lo, hi = float(a.min()), float(a.max())
        return (a - lo) / (hi - lo) if hi > lo else np.ones_like(a)

    knee = _knee_index(_norm(sx), _norm(sy), keep)

    fig, ax, _ = resolve_axes(ax, fig_kind)
    front_color = cfg.palette(1)[0]
    dom = ~keep
    if dom.any():
        ax.scatter(xv[dom], yv[dom], s=34, color="#B8BCC2", alpha=0.85,
                   edgecolors="white", linewidths=0.5, label="Dominated", zorder=2)
    # 前沿折线：按 x 目标在"越大越好"分数上的顺序连（视觉上单调）
    order = np.flatnonzero(keep)[np.argsort(sx[keep])]
    ax.plot(xv[order], yv[order], color=front_color, lw=cfg.line_width,
            alpha=0.85, zorder=3, label="Pareto front")
    ax.scatter(xv[keep], yv[keep], s=72, color=front_color, edgecolors="white",
               linewidths=0.7, label="Non-dominated", zorder=4)
    if show_knee:
        ax.scatter([xv[knee]], [yv[knee]], s=200, marker="*",
                   color=cfg.semantic["highlight"], edgecolors="#7A5A00",
                   linewidths=0.6, label="Knee point", zorder=5)

    # 候选方案名：默认只标拐点；show_labels 且数量不多时标全部前沿点，
    # 避免长名单互相压字触发 text_over_text。
    names = [str(v) for v in sub[label]] if label else []
    if show_labels and label:
        pick = set(np.flatnonzero(keep).tolist())
        if len(pick) > max_labels:
            pick = {int(order[0]), int(order[-1]), knee}
        for i in pick:
            # 前沿线单调上升：折线从点的左下来、向右上去，因此左上与右下
            # 才是垂直于折线的安全区。右上/左下都会被折线穿过（实测）。
            # 标签抬到点左上方，留 6pt 间隙会显得"悬空"，补一条极细引线
            # （0.4pt 浅灰、两端各留 shrink）把名字锚回数据点。
            ax.annotate(names[i], xy=(xv[i], yv[i]),
                        xytext=(-6, 7), textcoords="offset points",
                        ha="right", va="bottom",
                        fontsize=cfg.base_size - 0.5, color="#333333", zorder=6,
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="#9A9A9A",
                                        shrinkA=1.5, shrinkB=2.5))
    elif show_knee and label:
        ax.annotate(names[knee], xy=(xv[knee], yv[knee]), xytext=(-6, 8),
                    textcoords="offset points", ha="right", va="bottom",
                    fontsize=cfg.base_size - 0.5, color="#7A5A00",
                    fontweight="bold", zorder=6,
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="#B08A3A",
                                    shrinkA=1.5, shrinkB=2.5))

    xdir = "max" if maximize_x else "min"
    ydir = "max" if maximize_y else "min"
    style.finalize(ax, title=title, xlabel=xlabel or "%s (%s)" % (x, xdir),
                   ylabel=ylabel or "%s (%s)" % (y, ydir), legend=True)
    ax.set_xlim(ax.get_xlim()[0] - 0.04 * (xv.max() - xv.min() + 1e-9),
                ax.get_xlim()[1] + 0.04 * (xv.max() - xv.min() + 1e-9))
    ax.set_ylim(ax.get_ylim()[0] - 0.05 * (yv.max() - yv.min() + 1e-9),
                ax.get_ylim()[1] + 0.05 * (yv.max() - yv.min() + 1e-9))
    return fig, ax
