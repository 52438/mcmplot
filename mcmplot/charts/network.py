# -*- coding: utf-8 -*-
"""network.py —— 关系网络与流量关系图。

* ``network_graph``：节点—边网络，节点大小映射度/属性，颜色映射社群，
  边宽映射权重；默认 spring 布局，可传入固定坐标。
* ``flow_diagram``：轻量桑基式流向图（纯 matplotlib 贝塞尔色带），
  用于“因素→指标→结论”的传导关系，避免额外依赖 plotly。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.path import Path
from matplotlib.patches import PathPatch, FancyBboxPatch

from .. import style, utils
from ._base import resolve_axes

__all__ = ["network_graph", "flow_diagram"]


def network_graph(nodes: Any, edges: Any, node_id: str = "id",
                  group: Optional[str] = None, size: Optional[str] = None,
                  source: str = "source", target: str = "target",
                  weight: Optional[str] = None, pos: Optional[Dict[Any, Tuple[float, float]]] = None,
                  layout: str = "spring", seed: int = 7, labels: bool = True,
                  node_scale: float = 90, edge_alpha: float = 0.45,
                  title: Optional[str] = None, ax=None, fig_kind: str = "square",
                  palette: Optional[List[str]] = None, **kwargs):
    """网络关系图。

    输入
    ----
    nodes : DataFrame，至少含 ``node_id``；可含 ``group`` / ``size`` 列。
    edges : DataFrame，至少含 ``source`` / ``target``；可含 ``weight`` 列。

    输出：``(fig, ax)``。
    """
    cfg = style.ensure()
    nd = utils.frame(nodes)
    ed = utils.frame(edges)
    utils.require_columns(nd, [node_id])
    utils.require_columns(ed, [source, target])
    G = nx.Graph()
    for _, r in nd.iterrows():
        attrs = {k: r[k] for k in (group, size) if k and k in nd.columns}
        G.add_node(r[node_id], **attrs)
    for _, r in ed.iterrows():
        w = float(r[weight]) if weight and weight in ed.columns and pd.notna(r[weight]) else 1.0
        G.add_edge(r[source], r[target], weight=w)
    if pos is None:
        if layout == "circular":
            pos = nx.circular_layout(G)
        elif layout == "kamada_kawai":
            pos = nx.kamada_kawai_layout(G)
        else:
            pos = nx.spring_layout(G, seed=seed, k=0.6)
    fig, ax, created = resolve_axes(ax, fig_kind)
    ax._mcm_no_axis_labels = True   # 非直角坐标图型，无 x/y 量纲
    wt = np.array([d.get("weight", 1) for *_, d in G.edges(data=True)], dtype=float)
    widths = utils.normalize_minmax(wt, 0.5, 3.0) if len(wt) else np.array([])
    nx.draw_networkx_edges(G, pos, ax=ax, width=widths, alpha=edge_alpha,
                           edge_color="#6E7B8B")
    groups = list(nd[group].drop_duplicates()) if group and group in nd.columns else [None]
    colors = palette or cfg.palette(len(groups))
    sizes = {}
    deg = dict(G.degree())
    for n in G.nodes:
        s = float(nd.loc[nd[node_id] == n, size].iloc[0]) if size and size in nd.columns and (nd[node_id] == n).any() else deg.get(n, 1)
        sizes[n] = utils.normalize_minmax(np.array([s]), 40, 40 + node_scale)[0]
    for i, g in enumerate(groups):
        sel = [n for n in G.nodes if (g is None or G.nodes[n].get(group) == g)]
        if not sel:
            continue
        nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=sel,
                               node_size=[sizes[n] for n in sel],
                               node_color=colors[i], edgecolors="white",
                               linewidths=0.8, label=str(g) if g is not None else None)
    if labels:
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=cfg.base_size - 1,
                                font_color="#1A1A1A")
    ax.set_title(title) if title else None
    ax.axis("off")
    if group and len(groups) > 1:
        ax.legend(loc=cfg.legend_loc, frameon=cfg.legend_frame)
    return fig, ax


def flow_diagram(flows: Any, source: str = "source", target: str = "target",
                 value: str = "value", title: Optional[str] = None,
                 node_width: float = 0.025, gap: float = 0.02,
                 ax=None, fig_kind: str = "full", palette: Optional[List[str]] = None,
                 **kwargs):
    """轻量桑基图：左列来源 → 右列去向，带宽与 value 成正比。

    flows：DataFrame(source, target, value)。同一节点可出现在两侧。
    """
    cfg = style.ensure()
    df = utils.frame(flows)
    utils.require_columns(df, [source, target, value])
    df = df.dropna(subset=[source, target, value]).copy()
    df[value] = pd.to_numeric(df[value], errors="coerce")
    df = df[df[value] > 0]
    left = df.groupby(source, sort=False, observed=True)[value].sum().sort_values(ascending=False)
    right = df.groupby(target, sort=False, observed=True)[value].sum().sort_values(ascending=False)
    colors = palette or cfg.palette(max(len(left), len(right)))
    lmax, rmax = float(left.max()), float(right.max())
    ly = {n: 1.0 - (i + 0.5) / len(left) for i, n in enumerate(left.index)}
    ry = {n: 1.0 - (i + 0.5) / len(right) for i, n in enumerate(right.index)}
    fig, ax, created = resolve_axes(ax, fig_kind)
    ax._mcm_no_axis_labels = True   # 非直角坐标图型，无 x/y 量纲
    x0, x1 = 0.0, 1.0

    # 节点柱
    for i, (n, v) in enumerate(left.items()):
        h = 0.86 * v / lmax
        ax.add_patch(FancyBboxPatch((x0, ly[n] - h / 2), node_width, h,
                                    boxstyle="round,pad=0.002",
                                    facecolor=colors[i % len(colors)], edgecolor="none", zorder=4))
        ax.text(x0 - 0.01, ly[n], str(n), ha="right", va="center", fontsize=cfg.base_size - 0.5)
    for i, (n, v) in enumerate(right.items()):
        h = 0.86 * v / rmax
        ax.add_patch(FancyBboxPatch((x1 - node_width, ry[n] - h / 2), node_width, h,
                                    boxstyle="round,pad=0.002",
                                    facecolor=colors[(i + 2) % len(colors)], edgecolor="none", zorder=4))
        ax.text(x1 + 0.01, ry[n], str(n), ha="left", va="center", fontsize=cfg.base_size - 0.5)

    # 累积偏移
    loff = {n: ly[n] - 0.43 * v / lmax for n, v in left.items()}
    roff = {n: ry[n] - 0.43 * v / rmax for n, v in right.items()}
    for _, r in df.sort_values(value, ascending=False).iterrows():
        s, t, v = r[source], r[target], float(r[value])
        hl, hr = 0.86 * v / lmax, 0.86 * v / rmax
        y0, y1 = loff[s], roff[t]
        loff[s] += hl
        roff[t] += hr
        verts = [
            (x0 + node_width, y0), (x0 + node_width + gap, y0),
            (x1 - node_width - gap, y1), (x1 - node_width, y1),
            (x1 - node_width, y1 + hr), (x1 - node_width - gap, y1 + hr),
            (x0 + node_width + gap, y0 + hl), (x0 + node_width, y0 + hl),
            (x0 + node_width, y0),
        ]
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
                 Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
        src_color = colors[list(left.index).index(s) % len(colors)]
        ax.add_patch(PathPatch(Path(verts, codes), facecolor=src_color,
                               alpha=0.28, edgecolor="none", zorder=2, **kwargs))
    ax.set_xlim(-0.22, 1.22)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(title) if title else None
    return fig, ax
