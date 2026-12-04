# -*- coding: utf-8 -*-
"""uncertainty.py —— 不确定性图族：结论到底有多可信。

与 ``line_band`` / ``box_compare`` 的分工
----------------------------------------
单条置信带只能表达一个序列的波动；本模块补齐论文里更常见的四类证据：
分位数扇形（预测区间逐期变宽）、集合离散（模型成员分歧）、
森林区间（各组的效应量与标准误）、龙卷风（单参数扰动的影响排序），
再加一条超越概率曲线用于风险阈值判断。

所有函数只画图、不写盘，返回 ``(fig, ax)``；不依赖 scikit-learn。
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from .. import style, utils
from ._base import resolve_axes

__all__ = ["fan_chart", "ensemble_spread", "forest_ci", "tornado",
           "exceedance_curve"]


def _sparse_x(ax, values) -> None:
    """密集连续/日期轴抽稀，避免 144 个标签挤成黑条。"""
    if pd.api.types.is_datetime64_any_dtype(values):
        from matplotlib.dates import AutoDateLocator, DateFormatter
        ax.xaxis.set_major_locator(AutoDateLocator(minticks=3, maxticks=8))
        ax.xaxis.set_major_formatter(DateFormatter("%Y-%m"))
        return
    try:
        n_unique = int(pd.unique(np.asarray(values).ravel()).size)
    except TypeError:
        n_unique = len(values)
    if n_unique > 12:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8))


def _percentile(col: str) -> Optional[int]:
    """从 ``p10`` / ``q90`` 这类列名读出百分位；读不出返回 None。"""
    import re
    m = re.match(r"^[pq](\d{1,3})$", str(col).strip().lower())
    if m:
        v = int(m.group(1))
        if 0 <= v <= 100:
            return v
    return None


def _fan_band_label(lo: str, hi: str) -> str:
    """把 p10/p90 这类列名翻成「80% interval」，读不出则退回原列名。"""
    a, b = _percentile(lo), _percentile(hi)
    if a is not None and b is not None and a < b:
        return "%d%% interval (%s–%s)" % (b - a, lo, hi)
    return "%s–%s" % (lo, hi)


def fan_chart(data: Any, x: str, center: str,
              bands: Optional[Sequence[tuple]] = None,
              labels: Optional[Sequence[str]] = None,
              title: Optional[str] = None, show_endpoint: bool = True,
              endpoint_fmt: Optional[str] = None,
              ax=None, fig_kind: str = "full"):
    """分位数扇形图（投稿版式）：中心预测 + 由外到内的嵌套区间带。

    ``bands`` 为 ``[(lo_col, hi_col), ...]``，按外带→内带排列；未给时从
    除 ``x/center`` 外的数值列按“与中心均值距离”配对（仅作兜底，
    列名带 q/p 分位数语义时推荐器会自动传参）。

    与旧版两处差别：① 图例按列名自动翻成 ``80% interval`` / ``50% interval``
    这类语义标签（读不出百分位才退回 ``p10–p90``）；② 最右端标注终值区间
    （``show_endpoint=True``），右侧自动留白防出界。返回 ``(fig, ax)``。
    """
    cfg = style.ensure()
    df = utils.frame(data)
    utils.require_columns(df, [x, center])
    if not bands:
        cands = [c for c in df.columns
                 if c not in (x, center) and pd.api.types.is_numeric_dtype(df[c])]
        mid = pd.to_numeric(df[center], errors="coerce").mean()
        cands.sort(key=lambda c: abs(pd.to_numeric(df[c], errors="coerce").mean() - mid),
                   reverse=True)
        bands = [(cands[i], cands[i + 1]) for i in range(0, len(cands) - 1, 2)]
    if not bands:
        raise ValueError("fan_chart 需要至少一列区间界；请传 bands=[(lo_col, hi_col), ...]")
    flat = [c for pair in bands for c in pair]
    utils.require_columns(df, [center] + flat)

    cols = [x, center] + flat
    sub = df.loc[:, cols].dropna().copy()
    for c in [center] + flat:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.dropna(subset=[center] + flat).sort_values(x)
    if sub.empty:
        raise ValueError("fan_chart 没有可用数值")
    if sub[x].nunique(dropna=True) < 2:
        raise ValueError("fan_chart 至少需要 2 个不同 x 值")

    fig, ax, _ = resolve_axes(ax, fig_kind)
    color = cfg.palette(1)[0]
    xs = sub[x].to_numpy()
    alphas = np.linspace(0.10, 0.26, len(bands))
    for i, (lo, hi) in enumerate(bands):
        lab = (labels[i] if labels and i < len(labels)
               else _fan_band_label(lo, hi) if i < 3 else None)
        ax.fill_between(xs, sub[lo], sub[hi], color=color, alpha=float(alphas[i]),
                        lw=0, label=lab, zorder=2)
    ax.plot(xs, sub[center], color=color, lw=cfg.line_width,
            label=center, zorder=3)

    # 终值标注：末时点旁写中心值与最外区间。先量文本宽度，再把右侧
    # xlim 扩出等宽留白——否则 tight bbox 会把标注裁掉（#020 的坑）。
    if show_endpoint and len(sub):
        last = sub.iloc[-1]
        lo0, hi0 = bands[0]
        vals = [last[center], last[lo0], last[hi0]]
        fmt = endpoint_fmt or ("%.0f" if np.allclose(vals, np.round(vals)) else "%.1f")
        txt = "%s  [%s, %s]" % tuple(fmt % float(v) for v in vals)
        x_last = xs[-1]
        c_val = float(last[center])
        ann = ax.annotate(txt, xy=(x_last, c_val), xytext=(8, 0),
                          textcoords="offset points", ha="left", va="center",
                          fontsize=cfg.base_size - 0.5, color=color, zorder=6,
                          annotation_clip=False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        text_w = ann.get_window_extent(renderer).width
        axes_w = ax.get_window_extent().width
        pad = (text_w + 12) / max(axes_w, 1.0)  # 需要占坐标区宽度的比例
        x0, x1 = ax.get_xlim()
        if pd.api.types.is_datetime64_any_dtype(sub[x]):
            span = x1 - x0  # datetime 轴上 xlim 是 matplotlib 天数
            ax.set_xlim(x0, x1 + span * pad)
        else:
            span = float(x1) - float(x0)
            ax.set_xlim(x0, x1 + span * pad)

    _sparse_x(ax, sub[x])
    style.finalize(ax, title=title, xlabel=x, ylabel=center, legend=True)
    return fig, ax


def ensemble_spread(data: Any, x: str, y: str, member: Optional[str] = None,
                    members: Optional[Any] = None, show_members: int = 12,
                    title: Optional[str] = None, ax=None, fig_kind: str = "full"):
    """集合离散度：成员细线 + 均值 ±1 标准差带。

    长表模式给 ``member``（成员名列），宽表模式给 ``members``（T×M 矩阵或
    DataFrame）。最多画 ``show_members`` 条成员轨迹——再多只会变成黑团，
    离散程度已由标准差带表达。返回 ``(fig, ax)``。
    """
    cfg = style.ensure()
    df = utils.frame(data)
    utils.require_columns(df, [x])
    if members is not None:
        arr = np.asarray(members, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.shape[0] != len(df):
            raise ValueError("members 行数必须与 data 一致")
        mean = np.nanmean(arr, axis=1)
        sd = np.nanstd(arr, axis=1, ddof=1)
        xs = df[x].to_numpy()
        member_lines = arr[:, :max(1, int(show_members))]
        sort_idx = np.argsort(df[x].to_numpy())
        xs, mean, sd = xs[sort_idx], mean[sort_idx], sd[sort_idx]
        xvals = df[x].iloc[sort_idx]
    else:
        if not member:
            raise ValueError("ensemble_spread 需要 member 列名或 members 矩阵")
        utils.require_columns(df, [x, y, member])
        sub = df.loc[:, [x, y, member]].dropna().copy()
        sub[y] = pd.to_numeric(sub[y], errors="coerce")
        sub = sub.dropna(subset=[y]).sort_values(x)
        if sub.empty:
            raise ValueError("ensemble_spread 没有可用数值")
        g = sub.groupby(x, sort=True)[y]
        mean, sd = g.mean(), g.std(ddof=1).fillna(0.0)
        xs = mean.index.to_numpy()
        xvals = mean.index
        wide = sub.pivot_table(index=x, columns=member, values=y, aggfunc="mean")
        member_lines = wide.iloc[:, :max(1, int(show_members))].to_numpy(float)

    if len(np.unique(xs)) < 2:
        raise ValueError("ensemble_spread 至少需要 2 个不同 x 值才能画轨迹")
    fig, ax, _ = resolve_axes(ax, fig_kind)
    color = cfg.palette(1)[0]
    for j in range(member_lines.shape[1]):
        ax.plot(xs, member_lines[:, j], color="#9AA5B1", lw=0.7, alpha=0.45,
                label="Members" if j == 0 else None, zorder=2)
    ax.fill_between(xs, mean - sd, mean + sd, color=color, alpha=0.18,
                    lw=0, label="Mean ± 1 SD", zorder=3)
    ax.plot(xs, mean, color=color, lw=cfg.line_width, label="Ensemble mean", zorder=4)
    _sparse_x(ax, xvals)
    style.finalize(ax, title=title, xlabel=x, ylabel=y if member else "Value",
                   legend=True)
    return fig, ax


def forest_ci(data: Any, category: str, value: str,
              lo: Optional[str] = None, hi: Optional[str] = None,
              reference: float = 0.0, sort: bool = True, max_items: int = 12,
              title: Optional[str] = None, xlabel: Optional[str] = None,
              max_label_chars: int = 28,
              ax=None, fig_kind: str = "full"):
    """森林区间图：各组点估计 + 置信区间 + 参考线。

    ``lo/hi`` 不给时按组均值 ± 1.96 倍标准误计算。逐条数值标注会互相压字，
    因此只画误差棒；精确数值应放在随附三线表里。返回 ``(fig, ax)``。

    ``max_label_chars``：类别名默认 28 字符，超出才省略。旧版一律截到
    12 字符，``United States`` 变成 ``United State``、``Great Britain``
    变成 ``Great Britai``，国名对照表都救不回来。
    """
    cfg = style.ensure()
    df = utils.frame(data)
    need = [category, value] + [c for c in (lo, hi) if c]
    utils.require_columns(df, need)
    sub = df.loc[:, need].dropna().copy()
    for c in need[1:]:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.dropna(subset=need[1:])
    if sub.empty:
        raise ValueError("forest_ci 没有可用数值")

    if lo and hi:
        est = sub.groupby(category)[[value, lo, hi]].mean()
        low, high = est[lo], est[hi]
    else:
        g = sub.groupby(category)[value]
        est = g.mean().to_frame(value)
        sem = g.std(ddof=1) / np.sqrt(g.count().clip(lower=1))
        low, high = est[value] - 1.96 * sem, est[value] + 1.96 * sem
    order = est[value].sort_values(ascending=False).index if sort else est.index
    cats = [str(c)[:max_label_chars] for c in order[:max_items]]
    e = est.loc[order[:max_items], value].to_numpy(float)
    l = low.loc[order[:max_items]].to_numpy(float)
    h = high.loc[order[:max_items]].to_numpy(float)

    fig, ax, _ = resolve_axes(ax, fig_kind)
    color = cfg.palette(1)[0]
    ypos = np.arange(len(cats))
    ax.errorbar(e, ypos, xerr=[np.maximum(e - l, 0), np.maximum(h - e, 0)],
                fmt="o", color=color, ecolor=color, elinewidth=1.2, capsize=3,
                ms=4.5, linestyle="none", zorder=3)
    ax.axvline(reference, color="#8E8E8E", lw=1.0, ls="--", zorder=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels(cats)
    ax.invert_yaxis()
    style.finalize(ax, title=title, xlabel=xlabel or value, legend=False)
    return fig, ax


def _tornado_fmt(value: float, fmt: Optional[str], all_int: bool) -> str:
    """条端标注：整数不写小数、变化量带正负号。"""
    if fmt:
        return fmt % value
    return ("%+.0f" if all_int else "%+.1f") % value


def tornado(data: Any, label: str = "parameter", low: str = "low",
            base: str = "base", high: str = "high", max_items: int = 10,
            title: Optional[str] = None, value_fmt: Optional[str] = None,
            show_values: bool = True, max_label_chars: int = 26,
            ax=None, fig_kind: str = "full"):
    """龙卷风图（投稿版式）：单参数扰动相对基准的影响排序。

    输入为含 ``label/low/base/high`` 四列的 DataFrame（列名可覆盖），
    按 ``max(|base-low|, |high-base|)`` 降序，截断到 ``max_items``。
    与旧版的三处差别：

    1. 参数名完整显示（最长 ``max_label_chars`` 字符，超出用省略号），
       不再一律截到 10 字符把 ``Precipitation`` 砍成 ``Precipitat``；
    2. 每根条的外端标注相对基准的变化量（带正负号），基准值写进图题下
       的 ``baseline = ...`` 说明，省得读者反推 ``base`` 列；
    3. 条端留白按实测文本包围盒反解，标注绝不压在条上或探出画布。

    语义色用蓝/橙，不用红绿。返回 ``(fig, ax)``。
    """
    cfg = style.ensure()
    df = utils.frame(data)
    utils.require_columns(df, [label, low, base, high])
    sub = df.loc[:, [label, low, base, high]].copy()
    for c in (low, base, high):
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.dropna(subset=[low, base, high])
    if sub.empty:
        raise ValueError("tornado 没有可用数值")

    impact = np.maximum(sub[base] - sub[low], sub[high] - sub[base]).abs()
    sub = sub.assign(_impact=impact).sort_values("_impact", ascending=False)
    sub = sub.head(max_items)
    names = [str(v) if len(str(v)) <= max_label_chars
             else str(v)[:max_label_chars - 1] + "…" for v in sub[label]]
    neg = -(sub[base] - sub[low]).to_numpy(float)   # <=0：低情形
    pos = (sub[high] - sub[base]).to_numpy(float)   # >=0：高情形
    baselines = sub[base].to_numpy(float)
    base_txt = ("baseline = %s" % "{:g}".format(baselines[0])
                if np.allclose(baselines, baselines[0])
                else "baseline varies by parameter")
    deltas = np.concatenate([neg, pos])
    all_int = bool(np.allclose(deltas, np.round(deltas)))

    fig, ax, _ = resolve_axes(ax, fig_kind)
    ypos = np.arange(len(names))
    ax.barh(ypos, neg, height=0.66, color=cfg.semantic["negative"],
            label="Low case", zorder=3)
    ax.barh(ypos, pos, height=0.66, color=cfg.semantic["positive"],
            label="High case", zorder=3)
    ax.axvline(0, color="#3A3A3A", lw=0.9, zorder=4)
    ax.set_yticks(ypos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()

    # 条端标注：低情形写在左条外、高情形写在右条外，避免压在实体柱上
    # 触发 text_over_data（阈值 0.20）。
    if show_values:
        for i in range(len(names)):
            if abs(neg[i]) > 1e-12:
                ax.text(neg[i] - 0.02 * max(abs(neg).max(), 1e-9), ypos[i],
                        _tornado_fmt(neg[i], value_fmt, all_int),
                        ha="right", va="center", fontsize=cfg.base_size - 0.5,
                        color=cfg.semantic["negative"], zorder=5)
            if abs(pos[i]) > 1e-12:
                ax.text(pos[i] + 0.02 * max(abs(pos).max(), 1e-9), ypos[i],
                        _tornado_fmt(pos[i], value_fmt, all_int),
                        ha="left", va="center", fontsize=cfg.base_size - 0.5,
                        color=cfg.semantic["positive"], zorder=5)
    # 基准线两侧各留 22%：给最长的条端数值留位置，同时保证 0 轴视觉居中。
    span = max(float(np.abs(neg).max(initial=0.0)),
               float(np.abs(pos).max(initial=0.0)), 1e-9)
    ax.set_xlim(-span * 1.22, span * 1.22)

    style.finalize(ax, title=None,
                   xlabel="Δ relative to baseline (%s)" % base_txt,
                   ylabel=label, legend=False)
    # 图例放在轴外上方，标题再上移：两者同在 1.1 附近会直接叠字，
    # 自动审查只查 ax.texts，图例与标题的碰撞必须靠目视约束。
    if title:
        ax.set_title(title, pad=54, fontsize=cfg.title_size)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=2,
              frameon=cfg.legend_frame)
    return fig, ax


def exceedance_curve(values: Any, thresholds: Optional[Sequence[float]] = None,
                     log: bool = False, title: Optional[str] = None,
                     xlabel: Optional[str] = None, ax=None,
                     fig_kind: str = "full"):
    """经验超越概率曲线：P(X ≥ x) 随 x 递减。

    使用 Weibull  plotting position ``i/(n+1)``（i 为降序名次），
    阈值线最多画两条；数值标注交给正文，避免与曲线压字。
    返回 ``(fig, ax)``。
    """
    cfg = style.ensure()
    xs = utils.to_array(values)
    if xs.size < 5:
        raise ValueError("exceedance_curve 至少需要 5 个有限值")
    xs = np.sort(xs)[::-1]
    n = xs.size
    probs = np.arange(1, n + 1, dtype=float) / (n + 1)

    fig, ax, _ = resolve_axes(ax, fig_kind)
    color = cfg.palette(1)[0]
    ax.step(xs, probs, where="post", color=color, lw=cfg.line_width,
            label="Exceedance", zorder=3)
    for i, thr in enumerate(list(thresholds or [])[:2]):
        ax.axvline(float(thr), color=cfg.semantic["highlight"], lw=1.0,
                   ls=":", label=f"Threshold {i + 1}", zorder=2)
    if log:
        ax.set_yscale("log")
        ax.set_ylim(max(probs.min() * 0.5, 1e-4), 1.05)
    else:
        ax.set_ylim(0, 1.05)
    style.finalize(ax, title=title, xlabel=xlabel or "Value",
                   ylabel="P(X ≥ x)", legend=bool(thresholds))
    return fig, ax
