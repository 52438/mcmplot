# -*- coding: utf-8 -*-
"""diagnostics.py —— 方法一致性与双指标诊断图。

从 plot_bank/rusle.py 泛化而来，保留其最核心的设计约束：

1. **不同量纲不共用纵轴**：分解量（亿 t）与 SHAP/gain（相对重要性）
   画在同一轴上会造成视觉误导；多方法对比必须各自独立纵轴。
2. **负面结果必须可见**：排序矛盾、负相关、高相关但高偏差——
   这些不是「噪声」，而是论文里最值得讨论的结论，必须画出来。
3. **颜色承载方法性质，不承载正负**：正负由柱高符号表达；
   同一颜色在不同面板里表示同一类方法。

这些约束对美赛同样成立：多个模型给出的排名不一致、两指标一好一坏，
正是评委关心的「模型评价」证据。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .. import style, utils
from ._base import resolve_axes

__all__ = ["method_consistency_panel", "dual_metric_bars", "rank_disagreement"]


def method_consistency_panel(data: Any, method: str, category: str, value: str,
                             kind: Optional[str] = None,
                             show_rank: bool = True,
                             title: Optional[str] = None,
                             fig_kind: str = "full",
                             palette: Optional[List[str]] = None,
                             kind_colors: Optional[Dict[str, str]] = None):
    """多方法一致性面板：每个方法一个子图，**独立纵轴**。

    输入长表需含 ``method``（方法名）、``category``（如 R/C/P 或 Model A/B）、
    ``value``（该方法给出的数值）；``kind`` 为可选的性质列（如「分解 / 关联解释」），
    用于按性质着色。同一类别在各面板保持相同顺序，排序差异一眼可见。

    返回 ``(fig, axes)``；axes 为一维数组。

    注意：本图**不做任何数值加工**，也不隐藏排序矛盾——若某方法给出相反排序，
    它会被原样展示，并在子图标题中标注该方法内部的降序类别。
    """
    cfg = style.ensure()
    df = utils.as_long(data, category, value, method)
    # 重复行（同一 method+category 出现多次）会让 set_index().reindex() 直接报
    # "cannot reindex on an axis with duplicate labels"；一致性面板要求每个
    # 方法对每个类别只有一个数，重复行先去重，不做静默平均。
    df = df.drop_duplicates(subset=[method, category, value]).reset_index(drop=True)
    if kind and kind in utils.frame(data).columns:
        extra = utils.frame(data)[[method, kind]].drop_duplicates(subset=[method])
        df = df.merge(extra, on=method, how="left")
        kinds = list(extra[kind].dropna().unique())
    else:
        kinds = []
        df = df.copy()
        df["_kind"] = ""
        kind = "_kind"

    methods = list(df[method].drop_duplicates())
    cats = list(df[category].drop_duplicates())
    n = len(methods)
    fig, axes = plt.subplots(1, n, figsize=(cfg.sizes[fig_kind][0],
                                            cfg.sizes[fig_kind][1] * 1.05),
                             squeeze=False)
    axes = np.asarray(axes).ravel()
    palette = palette or cfg.palette(max(n, 2))
    colors = dict(kind_colors or {})
    for i, m in enumerate(methods):
        ax = axes[i]
        sub = df[df[method] == m].set_index(category).reindex(cats)
        vals = pd.to_numeric(sub[value], errors="coerce").to_numpy(float)
        k = str(sub[kind].iloc[0]) if kind in sub.columns and len(sub) else ""
        color = colors.get(k, palette[i % len(palette)])
        bars = ax.bar(cats, vals, color=color, width=0.6, zorder=3)
        span = float(np.nanmax(np.abs(vals))) if np.isfinite(vals).any() else 1.0
        fmt_v = utils._auto_fmt(vals)
        for b, v in zip(bars, vals):
            if not np.isfinite(v):
                continue
            ax.text(b.get_x() + b.get_width() / 2,
                    v + (0.03 * span if v >= 0 else -0.03 * span),
                    format(v, fmt_v), ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=cfg.base_size - 2)
        ax.axhline(0, color="#333333", lw=0.8)
        # 各面板同一量纲：只在最左面板标 y 轴名，其余面板豁免
        if i == 0:
            ax.set_ylabel(value, fontsize=cfg.base_size - 1)
        else:
            ax._mcm_skip_axis_labels = {"ylabel"}
        label = str(m)
        if show_rank:
            order = sub[value].sort_values(ascending=False)
            rank = ">".join(str(x) for x in order.index[np.isfinite(order.to_numpy(float))])
            label = "%s\n(%s)" % (m, rank)
        ax.set_title(label, fontsize=cfg.base_size)
        ax.tick_params(labelsize=cfg.base_size - 2)
        style.despine(ax)
        ax.grid(False, axis="y")
    # 性质图例（颜色 → 方法性质），与正负语义解耦
    if kinds:
        handles = [Line2D([], [], color=colors.get(k, palette[j % len(palette)]),
                          marker="s", ls="", label=str(k)) for j, k in enumerate(kinds)]
        fig.legend(handles=handles, loc="upper right", ncol=min(len(kinds), 3),
                   fontsize=cfg.legend_size, bbox_to_anchor=(0.98, 0.99))
    if title:
        fig.suptitle(title, fontsize=cfg.title_size + 1, y=1.02)
    fig.tight_layout()
    return fig, axes


def dual_metric_bars(data: Any, category: str, metric_a: str, metric_b: str,
                     label_a: Optional[str] = None, label_b: Optional[str] = None,
                     ref_b: Optional[float] = None,
                     agg: str = "mean",
                     title: Optional[str] = None,
                     xlabel: Optional[str] = None,
                     ylabel_a: Optional[str] = None,
                     ylabel_b: Optional[str] = None,
                     ax=None, fig_kind: str = "full",
                     palette: Optional[List[str]] = None):
    """双指标并置图：柱=指标 A（左轴），线=指标 B（右轴）。

    典型用途：

    * 相关系数 r（格局一致性） vs MAPE（绝对偏差）——高相关不等于量级准；
    * 区间半宽（精度） vs 覆盖率（可靠性）——两者常相互制约。

    两个指标量纲不同，**强制使用双轴**；``ref_b`` 可在右轴画一条参考线
    （如 90% 覆盖率目标）。

    ``agg``：当同一 ``category`` 下有多行时，先按 ``category`` 聚合
    （``'mean' | 'sum' | 'median' | 'max' | 'min' | 'first'``），
    否则会把每行都画成一根柱，柱与数值标注互相压字。

    返回 ``(fig, ax)``。
    """
    cfg = style.ensure()
    df = utils.frame(data)
    utils.require_columns(df, [category, metric_a, metric_b])
    df = df.dropna(subset=[category, metric_a, metric_b])
    if df.empty:
        raise ValueError("dual_metric_bars 没有可用数值：category/metric 至少需要一行有限值")
    if df[category].duplicated().any():
        how = {"mean": "mean", "sum": "sum", "median": "median",
               "max": "max", "min": "min", "first": "first"}[agg]
        df = (df.groupby(category, observed=True)[[metric_a, metric_b]]
                .agg(how).reset_index())
    cats = df[category].astype(str).tolist()
    a = pd.to_numeric(df[metric_a], errors="coerce").to_numpy(float)
    b = pd.to_numeric(df[metric_b], errors="coerce").to_numpy(float)
    colors = palette or cfg.palette(2)
    fig, ax, _ = resolve_axes(ax, fig_kind)
    # 类别多或名称长时：增高画幅 + 旋转标签 + 关闭逐点标注，
    # 否则 X 轴文字与两套数值标注会互相压字（15 个厂商名实测不可读）。
    long_labels = max((len(s) for s in cats), default=0) > 8
    rotate = len(cats) >= 8 or long_labels
    dense = len(cats) > 10
    if dense:
        fig.set_size_inches(fig.get_size_inches()[0],
                            fig.get_size_inches()[1] * 1.25)
    x = np.arange(len(cats))
    bars = ax.bar(x, a, width=0.62, color=colors[0], zorder=3,
                  label=label_a or metric_a)
    fmt_a, fmt_b = utils._auto_fmt(a), utils._auto_fmt(b)
    lifts_a = []
    if not dense:
        # 柱值写在柱内顶端（白字）：双轴图里柱顶外侧是折线的地盘，
        # 两套数字都往外写必然互压（实测 0.86 与 58.10 重叠 94%）。
        span_a = float(np.nanmax(a)) if np.isfinite(a).any() else 1.0
        for xi, v in zip(x, a):
            t = ax.text(xi, v - 0.035 * span_a, format(v, fmt_a), ha="center",
                        va="top", fontsize=cfg.base_size - 2, color="white", zorder=5)
            t._mcm_label_on_data = True   # 柱内标注属设计意图
            lifts_a.append(t)
    ax.set_xticks(x, cats)
    ax.set_ylabel(ylabel_a or metric_a)
    if np.isfinite(a).any():
        ax.set_ylim(0, np.nanmax(a) * 1.18)   # 顶部留白给柱顶/折线标注
    ax2 = ax.twinx()
    ax2.plot(x, b, "o-", ms=4, lw=cfg.line_width, color=colors[1],
             label=label_b or metric_b, zorder=4)
    if np.isfinite(b).any():
        lo, hi = float(np.nanmin(b)), float(np.nanmax(b))
        pad = max((hi - lo) * 0.25, 0.05)
        ax2.set_ylim(lo - pad, hi + pad)
    lifts_b = []
    if not dense:
        span_b = (float(np.nanmax(b)) - float(np.nanmin(b))) or 1.0
        for xi, v in zip(x, b):
            t = ax2.text(xi, v + 0.035 * span_b, format(v, fmt_b),
                         ha="center", va="bottom", zorder=6,
                         fontsize=cfg.base_size - 2, color=colors[1],
                         bbox=dict(facecolor="white", edgecolor="none",
                                   alpha=0.88, pad=1.1))
            # 折线常从柱面上方经过，橙字直接压在蓝柱上不可读；白底板保证对比度
            t._mcm_label_on_data = True
            lifts_b.append(t)
    if ref_b is not None:
        ax2.axhline(ref_b, ls="--", lw=0.8, color="#777777", zorder=2)
    ax2.set_ylabel(ylabel_b or metric_b, color=colors[1])
    ax2.tick_params(axis="y", colors=colors[1])
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncol=2, frameon=cfg.legend_frame)
    style.finalize(ax, title=None, xlabel=xlabel or category, legend=False,
                   xrot=42 if rotate else 0)
    # 折线数字要避开折线自身；柱内数字不抬（抬了就跑出柱面）
    ax2._mcm_lift_anns = lifts_b
    for t in lifts_b:
        style.lift_annotation_above_data(fig, ax2, t)
    if title:
        ax.set_title(title, pad=42)
    return fig, ax


def rank_disagreement(data: Any, method: str, category: str, value: str,
                      top: int = 8, title: Optional[str] = None,
                      fig_kind: str = "full", palette: Optional[List[str]] = None):
    """排名分歧图：把各方法给出的类别排序画成并列横条，突出名次冲突。

    当两个方法对同一组对象的排序不一致时，普通柱状图很难一眼看出；
    本图对每种方法按自身数值降序排列，并在左侧标出名次，
    使「同一对象在不同方法里名次差多少」直接可见。

    返回 ``(fig, axes)``。
    """
    cfg = style.ensure()
    df = utils.as_long(data, category, value, method)
    methods = list(df[method].drop_duplicates())
    cats = list(df[category].drop_duplicates())
    n = len(methods)
    # 画幅高度只跟"每个面板有几条"有关，跟并排几个方法无关：
    # 原式按方法数放大，3 条 × 4 方法会被拉成 1.8 倍高，下半幅全是空白。
    n_bars = min(len(cats), top)
    h_factor = max(0.80, min(1.50, n_bars / 7.0))
    fig, axes = plt.subplots(1, n, figsize=(cfg.sizes[fig_kind][0],
                                            cfg.sizes[fig_kind][1] * h_factor),
                             squeeze=False)
    axes = np.asarray(axes).ravel()
    colors = palette or cfg.palette(n)
    label_sets = []
    for i, m in enumerate(methods):
        sub = df[df[method] == m].groupby(category, observed=True)[value].mean()
        sub = sub.sort_values(ascending=False).head(top)
        axes[i].barh(sub.index.astype(str), sub.to_numpy(float), color=colors[i])
        axes[i].invert_yaxis()
        axes[i].set_title(str(m), fontsize=cfg.base_size)
        axes[i].tick_params(labelsize=cfg.base_size - 2)
        vals_i = sub.to_numpy(float)
        # 全整数时不写 .00；符号保留，因为本图看的正是正负分歧
        digits = 0 if np.allclose(vals_i, np.round(vals_i)) else 2
        texts = []
        for xi, v in enumerate(vals_i):
            texts.append(axes[i].text(v, xi, (" %+." + str(digits) + "f") % v,
                                      va="center", fontsize=cfg.base_size - 2))
        label_sets.append((axes[i], texts, vals_i))
        axes[i].set_xlabel(value, fontsize=cfg.base_size - 1)
        style.despine(axes[i])
        axes[i].grid(True, axis="x", alpha=cfg.grid_alpha)
    fig.suptitle(title or "Ranking disagreement across methods",
                 fontsize=cfg.title_size)
    fig.tight_layout()
    # 数值标签写在条形右端之外，留白必须按**实测字宽**算，而且要按精确解：
    # 设右端外扩 d 个数据单位、坐标区宽 W 像素、标签宽 need 像素，
    # 加宽 xlim 会同时缩小刻度比例，故 need ≤ d·W/(span·1.02+d)，
    # 解得 d = need·span·1.02/(W-need)。旧公式 d = span·(frac+0.04) 按旧比例
    # 折算，实际只留到 (need+0.04W)/(1.04+frac) 像素——字体一变宽就不够
    # （Linux 的 DejaVu Serif 比 Times New Roman 宽，标签出界 13%）。
    def _fit_value_labels(f):
        f.canvas.draw()
        renderer = f.canvas.get_renderer()
        for ax_i, texts, vals_i in label_sets:
            lo = float(min(0.0, vals_i.min()))
            hi = float(max(0.0, vals_i.max()))
            span = (hi - lo) or 1.0
            ax_i.set_xlim(lo - 0.02 * span, hi + 0.02 * span)
            f.canvas.draw()
            ab = ax_i.get_window_extent()
            need = max((t.get_window_extent(renderer).width for t in texts), default=0.0)
            w = max(ab.width, 1.0)
            frac = min(need / w, 0.95)
            d = 1.02 * span * frac / max(1.0 - frac, 1e-6)
            ax_i.set_xlim(lo - 0.02 * span, hi + d + 0.04 * span)
    _fit_value_labels(fig)
    # 图注会再次压缩坐标区，落盘前按最终尺寸重算
    fig._mcm_pre_save = [_fit_value_labels]
    return fig, axes
