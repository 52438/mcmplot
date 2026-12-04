# -*- coding: utf-8 -*-
"""comparison.py —— 统计对比类图型。

每个函数签名统一：``(data, ..., ax=None, fig_kind='full', palette=None) -> (fig, ax)``。
只画图、不写文件；样式由 ``style.use()`` 统一控制。
"""
from __future__ import annotations

from typing import Any, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from matplotlib.patches import Patch

from .. import style, utils
from ._base import resolve_axes

__all__ = ["grouped_bar", "ranking_bar", "box_compare", "radar_compare",
           "waterfall", "pareto", "radar_facets", "radar_delta",
           "radar_array", "radar_matrix", "radar_band",
           "box_annotated", "raincloud"]


def _stats(df: pd.DataFrame, x: str, y: str, hue: Optional[str], error: Optional[str]):
    """→ (categories, series_names, matrix(mean), matrix(err))"""
    if hue:
        g = df.groupby([x, hue], sort=False, observed=True)[y]
        mean = g.mean().unstack(hue)
        cats = list(mean.index)
        names = list(mean.columns)
        if isinstance(error, str) and error in df.columns:
            err = df.groupby([x, hue], sort=False, observed=True)[error].mean().unstack(hue).reindex(
                index=mean.index, columns=mean.columns)
        elif error in (None, "sd", "se"):
            sd = g.std().unstack(hue).reindex(index=mean.index, columns=mean.columns)
            cnt = g.count().unstack(hue).reindex(index=mean.index, columns=mean.columns)
            err = sd / np.sqrt(cnt) if error == "se" else sd
        else:
            err = pd.DataFrame(0, index=mean.index, columns=mean.columns)
        return cats, names, mean.to_numpy(float), err.to_numpy(float)
    g = df.groupby(x, sort=False, observed=True)[y]
    mean = g.mean()
    cats = list(mean.index)
    names = [""] if not error else [""]
    if isinstance(error, str) and error in df.columns:
        err = df.groupby(x, sort=False, observed=True)[error].mean().reindex(mean.index)
    elif error in (None, "sd", "se"):
        sd, cnt = g.std(), g.count()
        err = sd / np.sqrt(cnt) if error == "se" else sd
    else:
        err = pd.Series(0, index=mean.index)
    return cats, names, mean.to_numpy(float).reshape(-1, 1), err.to_numpy(float).reshape(-1, 1)


def grouped_bar(data: Any, x: str, y: str, hue: Optional[str] = None,
                orient: str = "v", sort_by: Optional[str] = None,
                error: Optional[str] = None, annotate: bool = False,
                fmt: str = ".2f", title: Optional[str] = None,
                xlabel: Optional[str] = None, ylabel: Optional[str] = None,
                ax=None, fig_kind: str = "full", palette: Optional[List[str]] = None,
                legend: bool = True, **kwargs):
    """分组/单组柱状图（带误差棒）。

    输入：长表 DataFrame，列 = ``x`` + ``y`` (+ ``hue`` + ``error`` 列名)。
    ``error`` 可传 ``'sd' | 'se' | 列名 | None``。
    """
    cfg = style.ensure()
    df = utils.as_long(data, x, y, hue)
    if sort_by:
        df = utils.order_by(df, sort_by)
    cats, names, means, errs = _stats(df, x, y, hue, error)
    ncat, nser = means.shape
    colors = palette or cfg.palette(nser)
    fig, ax, created = resolve_axes(ax, fig_kind)
    idx = np.arange(ncat)
    width = 0.78 / max(nser, 1)
    for j in range(nser):
        vals = means[:, j]
        err = errs[:, j] if errs is not None else None
        pos = idx + (j - (nser - 1) / 2) * width
        label = names[j] if hue else None
        if orient == "v":
            bars = ax.bar(pos, vals, width, yerr=err, color=colors[j], label=label,
                          capsize=3, ecolor="#3A3A3A", zorder=3, **kwargs)
        elif orient == "h":
            bars = ax.barh(pos, vals, width, xerr=err, color=colors[j], label=label,
                           capsize=3, ecolor="#3A3A3A", zorder=3, **kwargs)
        else:
            raise ValueError("orient 只能是 'v'（竖向）或 'h'（横向）")
        if annotate:
            utils.annotate_values(ax, bars, fmt=fmt, errors=err,
                                  horizontal=(orient == "h"))
    if orient == "v":
        ax.set_xticks(idx, cats)
    else:
        ax.set_yticks(idx, cats)
        ax.invert_yaxis()
    style.finalize(ax, title=title, xlabel=xlabel or x, ylabel=ylabel or y, legend=legend and bool(hue))
    return fig, ax


def ranking_bar(data: Any, category: str, value: str, top: Optional[int] = None,
                ascending: bool = False, highlight: int = 0, error: Optional[str] = None,
                agg: Optional[str] = "mean",
                annotate: bool = True, fmt: str = "auto", title: Optional[str] = None,
                xlabel: Optional[str] = None, ax=None, fig_kind: str = "full",
                max_bars: int = 30, **kwargs):
    """排序条形图（O 奖论文最常见的“国家/指标排名”图）。

    ``agg``：同一 ``category`` 下有多行时先聚合（``'mean' | 'sum' | 'median'
    | 'max' | 'min' | 'first'``；传 ``None`` 表示不聚合，每行一项）。

    ``error``：``'sd' | 'se' | 列名 | None``。当发生聚合时，
    ``'sd'/'se'`` 由原始行重新计算（不会因聚合丢失误差棒），
    列名则按均值聚合。

    ``max_bars``：条目过多时（> ``max_bars``）默认只画前 N 条，并关闭
    逐条数值标注与刻度字号收缩，避免条形与标注互相压字。
    """
    cfg = style.ensure()
    # 误差棒列必须显式保留（as_long 默认只留 x/y）
    err_col = error if isinstance(error, str) and error not in ("sd", "se") else None
    df = utils.as_long(data, category, value, extra=[err_col] if err_col else None)
    if agg and df[category].duplicated().any():
        how = {"mean": "mean", "sum": "sum", "median": "median",
               "max": "max", "min": "min", "first": "first"}[agg]
        g = df.groupby(category, observed=True)[value]
        agg_series = g.agg(how)
        if error in ("sd", "se"):
            # 由原始行重算离散度，避免聚合把误差棒悄悄丢掉
            sd, cnt = g.std(), g.count()
            err_series = sd / np.sqrt(cnt) if error == "se" else sd
        elif isinstance(error, str) and error in df.columns:
            err_series = df.groupby(category, observed=True)[error].mean()
        else:
            err_series = None
        df = agg_series.reset_index(name=value)
        if err_series is not None:
            df["__err__"] = err_series.reindex(df[category]).to_numpy()
    elif error in ("sd", "se"):
        # 未聚合时也支持 'sd'/'se' 语义（此前只有列名生效）
        g = df.groupby(category, observed=True)[value]
        sd, cnt = g.std(), g.count()
        err_series = sd / np.sqrt(cnt) if error == "se" else sd
        df = df.copy()
        df["__err__"] = err_series.reindex(df[category]).to_numpy()
    df = utils.order_by(df, value, ascending, top)
    dense = len(df) > max_bars
    if dense and top is None:
        df = df.head(max_bars)
    vals = df[value].to_numpy(float)
    cats = df[category].astype(str).tolist()
    if "__err__" in df.columns:
        errs = df["__err__"].to_numpy(float)
    elif error and error in df.columns:
        errs = df[error].to_numpy(float)
    else:
        errs = None
    colors = [cfg.semantic["highlight"] if i < highlight else cfg.palette(1)[0]
              for i in range(len(df))]
    fig, ax, created = resolve_axes(ax, fig_kind)
    if created:
        # 条目多时按每条约 0.22 in 增高画幅，否则条形被压成细线
        n = len(df)
        base_h = cfg.sizes.get(fig_kind, (7.0, 4.2))[1]
        want_h = max(base_h, 1.4 + 0.22 * n)
        fig.set_size_inches(fig.get_size_inches()[0], want_h)
    bars = ax.barh(np.arange(len(df)), vals, xerr=errs, color=colors, capsize=3,
                   zorder=3, **kwargs)
    if annotate and not dense:
        utils.annotate_values(ax, bars, fmt=fmt, errors=errs, horizontal=True)
    ax.set_yticks(np.arange(len(df)), cats)
    ax.invert_yaxis()
    style.finalize(ax, title=title, xlabel=xlabel or value, legend=False, grid=True)
    # 标注挪到误差棒之外后，右侧要留出字宽，否则最长的数字会顶出画布
    if annotate and not dense and len(vals):
        hi = float(np.nanmax(vals + (errs if errs is not None else 0.0)))
        lo = float(np.nanmin(np.minimum(vals - (errs if errs is not None else 0.0), 0.0)))
        span = max(hi - lo, 1e-9)
        ax.set_xlim(lo - 0.02 * span, hi + 0.14 * span)
    if cfg.grid_axis == "y":
        ax.grid(False, axis="y")
        ax.grid(True, axis="x", alpha=cfg.grid_alpha)
    if dense:
        # 条目过密时加大画幅高度（每条约 0.22 in），字号只降到印刷下限 8 pt
        # 为止；旧版降到 4 pt 会让排名图在纸面上不可读。
        ax.tick_params(axis="y", labelsize=max(cfg.base_size - 3.0, 8.0))
        for t in ax.get_yticklabels():
            t.set_fontsize(max(cfg.base_size - 3.0, 8.0))
    return fig, ax


def box_compare(data: Any, x: str, y: str, hue: Optional[str] = None,
                title: Optional[str] = None, xlabel: Optional[str] = None,
                ylabel: Optional[str] = None, ax=None, fig_kind: str = "full",
                palette: Optional[List[str]] = None, showpoints: bool = False, **kwargs):
    """箱线图对比；``hue`` 存在时按组并排。可选叠加抖动点。"""
    cfg = style.ensure()
    df = utils.as_long(data, x, y, hue)
    colors = palette or cfg.palette()
    fig, ax, created = resolve_axes(ax, fig_kind)
    cats = list(df[x].drop_duplicates())
    names = list(df[hue].drop_duplicates()) if hue else [""]
    buckets = []
    pos, labels = [], []
    for i, c in enumerate(cats):
        for j, s in enumerate(names):
            sel = df[df[x] == c]
            if hue:
                sel = sel[sel[hue] == s]
            arr = utils.to_array(sel[y])
            if arr.size == 0:
                continue
            buckets.append(arr)
            pos.append(i + (j - (len(names) - 1) / 2) * (0.72 / len(names)))
            labels.append(c)
    if not buckets:
        plt.close(fig)
        raise ValueError("box_compare 没有可绘制的有限值")
    bp = ax.boxplot(buckets, positions=pos, widths=0.72 / max(len(names), 1),
                    patch_artist=True, showfliers=False, zorder=3, **kwargs)
    for k, patch in enumerate(bp["boxes"]):
        j = k % len(names)
        patch.set_facecolor(colors[j])
        patch.set_alpha(0.8)
    for key in ("whiskers", "caps", "medians"):
        for item in bp[key]:
            item.set_color("#222222")
            item.set_linewidth(1.0)
    if showpoints:
        rng = np.random.default_rng(7)
        for arr, p, j in zip(buckets, pos, [k % len(names) for k in range(len(buckets))]):
            jitter = rng.uniform(-0.08, 0.08, arr.size)
            ax.scatter(np.full(arr.size, p) + jitter, arr, s=10, color=colors[j],
                       alpha=0.55, edgecolor="none", zorder=4)
    ax.set_xticks(np.arange(len(cats)), cats)
    style.finalize(ax, title=title, xlabel=xlabel or x, ylabel=ylabel or y, legend=False)
    return fig, ax


def radar_compare(data: Any, category: str, series: str, value: str,
                  normalize: bool = True, baseline: float = 1.0,
                  ci: Optional[Any] = None, fill_alpha: float = 0.16,
                  title: Optional[str] = None, ax=None, fig_kind: str = "square",
                  palette: Optional[List[str]] = None, **kwargs):
    """雷达图：多维归一化 + 基准参考圈 + 半透明填充（可叠置信带）。

    输入：长表 ``(category, series, value)``；``ci`` 为同结构长表，
    含 ``value`` 表示下界、``upper`` 表示上界。
    """
    cfg = style.ensure()
    df = utils.as_long(data, category, value, series)
    df = df.groupby([series, category], observed=True, as_index=False)[value].mean()
    mat = df.pivot(index=series, columns=category, values=value)
    cats = list(mat.columns)
    names = list(mat.index)
    vals = mat.to_numpy(float)
    if normalize:
        vals = np.column_stack([utils.normalize_minmax(vals[:, i], 0, 100) for i in range(vals.shape[1])])
        baseline = 100.0
    n = len(cats)
    if n < 3 or len(names) < 1:
        raise ValueError("radar_compare 至少需要 3 个 category 和 1 个 series")
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]
    if ax is None:
        fig, ax = plt.subplots(subplot_kw={"polar": True}, figsize=cfg.sizes[fig_kind])
    else:
        fig = ax.figure
    colors = palette or cfg.palette(len(names))
    for i, name in enumerate(names):
        y = list(vals[i]) + [vals[i][0]]
        ax.plot(angles, y, color=colors[i], lw=cfg.line_width, label=str(name), **kwargs)
        ax.fill(angles, y, color=colors[i], alpha=fill_alpha, zorder=2)
        if ci is not None:
            cdf = utils.frame(ci)
            utils.require_columns(cdf, [series, category, value, "upper"])
            sub = cdf[cdf[series] == name].set_index(category).reindex(cats)
            lo = utils.normalize_minmax(sub[value].to_numpy(float), 0, 100) if normalize else sub[value].to_numpy(float)
            hi = utils.normalize_minmax(sub["upper"].to_numpy(float), 0, 100) if normalize else sub["upper"].to_numpy(float)
            ax.fill_between(angles, list(lo) + [lo[0]], list(hi) + [hi[0]],
                            color=colors[i], alpha=0.10, zorder=1)
    ax.plot(angles, [baseline] * len(angles), ls="--", lw=1.0,
            color="#777777", label="Reference")
    ax.set_xticks(angles[:-1], cats)
    ax.set_ylim(0, baseline * 1.12)
    ax.grid(True, alpha=cfg.grid_alpha)
    ax.set_title(title) if title else None
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc=cfg.legend_loc, frameon=cfg.legend_frame,
                  bbox_to_anchor=(1.18, 1.08))
    return fig, ax


def waterfall(labels: Sequence[str], values: Sequence[float], start: float = 0.0,
              title: Optional[str] = None, xlabel: Optional[str] = None,
              ylabel: Optional[str] = None, annotate: bool = True, fmt: str = ".2f",
              ax=None, fig_kind: str = "full", **kwargs):
    """贡献瀑布图：各因子依次累加到净变化。输入为标签序列 + 数值序列。"""
    cfg = style.ensure()
    labels = list(labels)
    vals = np.asarray(values, dtype=float)
    cum = np.concatenate([[start], start + np.cumsum(vals)])
    fig, ax, created = resolve_axes(ax, fig_kind)
    colors = [cfg.semantic["positive"] if v >= 0 else cfg.semantic["negative"] for v in vals]
    total_color = cfg.semantic["baseline"]
    for i, (lab, v) in enumerate(zip(labels, vals)):
        ax.bar(i, v, bottom=cum[i], color=colors[i], width=0.62, zorder=3, **kwargs)
        if i < len(labels) - 1:
            ax.plot([i + 0.31, i + 0.69], [cum[i + 1], cum[i + 1]],
                    color="#555555", lw=0.8, ls="--", zorder=2)
        if annotate:
            ax.annotate(format(v, fmt), (i, cum[i + 1]),
                        xytext=(0, 4 if v >= 0 else -12), textcoords="offset points",
                        ha="center", fontsize=cfg.base_size - 0.5)
    ax.bar(len(labels), cum[-1] - start, bottom=start if start <= cum[-1] else cum[-1],
           color=total_color, width=0.62, zorder=3)
    ax.set_xticks(list(range(len(labels) + 1)), labels + ["Net"])
    ax.axhline(start, color="#333333", lw=0.8)
    style.finalize(ax, title=title, xlabel=xlabel, ylabel=ylabel, legend=False, zero_line=False)
    return fig, ax


def pareto(labels: Sequence[str], values: Sequence[float], top: Optional[int] = None,
           title: Optional[str] = None, xlabel: Optional[str] = None,
           ylabel: Optional[str] = None, ax=None, fig_kind: str = "full", **kwargs):
    """帕累托图：贡献排序柱 + 累计占比折线（右轴）。"""
    cfg = style.ensure()
    order = np.argsort(-np.abs(np.asarray(values, dtype=float)))
    if top:
        order = order[:top]
    labs = [list(labels)[i] for i in order]
    vals = np.asarray(values, dtype=float)[order]
    cum = np.cumsum(vals) / np.sum(vals) * 100
    fig, ax, created = resolve_axes(ax, fig_kind)
    bars = ax.bar(np.arange(len(labs)), vals, color=cfg.palette(1)[0], width=0.65, zorder=3, **kwargs)
    ax.set_xticks(np.arange(len(labs)), labs)
    ax2 = ax.twinx()
    ax2.plot(np.arange(len(labs)), cum, color=cfg.semantic["negative"], marker="o",
             ms=4, lw=1.5, zorder=4, label="Cumulative %")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Cumulative (%)")
    ax2.grid(False)
    ax2.spines["top"].set_visible(False)
    # 顶部留白：给累计曲线与图例腾位置，避免压在柱形上
    ax.set_ylim(0, float(np.nanmax(np.abs(vals))) * 1.18 if len(vals) else 1.0)
    style.finalize(ax, title=title, xlabel=xlabel, ylabel=ylabel, legend=False,
                   xrot=32 if (len(labs) > 10 or
                               max((len(s) for s in labs), default=0) > 8) else 0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    # 图例放在坐标区上方（不在数据区内），避免压住最后一根柱
    ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncol=2, frameon=cfg.legend_frame)
    if title:
        ax.set_title(title, pad=34)
    return fig, ax


# ---------------------------------------------------------------- 雷达图进阶
# 基础版 radar_compare 把所有方案叠在一张图上，方案数超过 3 条就互相遮挡；
# 进阶版拆成小多图（radar_facets）或改画相对基准的差值（radar_delta）。

def _radar_pivot(data, category: str, series: str, value: str) -> pd.DataFrame:
    df = utils.as_long(data, category, value, series)
    return (df.groupby([series, category], observed=True, as_index=False)[value]
              .mean().pivot(index=series, columns=category, values=value))


def radar_facets(data: Any, category: str, series: str, value: str,
                 normalize: bool = True, max_series: int = 6,
                 max_categories: int = 10, title: Optional[str] = None,
                 fig_kind: str = "full", palette: Optional[List[str]] = None):
    """多方案雷达小多图：每个 ``series`` 一个极坐标面板，共用同一标尺。

    所有面板按 **全局** min-max 归一化到 0--100，避免各面板自成尺度后
    失去可比性。输入为长表 ``(category, series, value)``。返回 ``(fig, axes)``。
    """
    cfg = style.ensure()
    mat = _radar_pivot(data, category, series, value)
    cats = [str(c) for c in mat.columns][:max_categories]
    names = list(mat.index)[:max_series]
    vals = mat.loc[names, mat.columns[:len(cats)]].to_numpy(float)
    if vals.shape[0] == 0 or vals.shape[1] < 3:
        raise ValueError("radar_facets 至少需要 1 个 series 和 3 个 category")
    vals = np.where(np.isnan(vals), 0.0, vals)
    if normalize:
        # 逐指标、跨方案归一化：同一指标在所有方案上共用 0--100
        vals = np.column_stack([utils.normalize_minmax(vals[:, i], 0, 100)
                                for i in range(vals.shape[1])])
        top = 112.0
    else:
        top = float(np.nanmax(vals)) * 1.12 if np.nanmax(vals) > 0 else 1.0
    colors = palette or cfg.palette(len(names))
    # 4 个方案按 2×2 排，避免 3+1 时 (d) 单独占一行、右半张画布全空
    ncols = 2 if len(names) == 4 else min(3, len(names))
    nrows = int(np.ceil(len(names) / ncols))
    W = cfg.sizes[fig_kind][0] * 1.30
    left, right = 0.23, 0.95
    wsp, hsp = 0.50, 0.30
    top_ax = 0.90 if title else 0.94
    bottom = 0.10
    # 与 radar_array 同理：极坐标轴不能 set_box_aspect，靠反解高度让面板成正方形
    panel_w = (right - left) * W / (ncols + (ncols - 1) * wsp)
    H = panel_w * (nrows + (nrows - 1) * hsp) / (top_ax - bottom)
    fig, axes = plt.subplots(nrows, ncols, subplot_kw={"polar": True},
                             figsize=(W, H))
    axes_arr = np.asarray(axes, dtype=object).ravel()
    for ax in axes_arr[len(names):]:
        ax.set_visible(False)
    angles = np.linspace(0, 2 * np.pi, len(cats), endpoint=False).tolist()
    angles += angles[:1]
    for i, (ax, name) in enumerate(zip(axes_arr, names)):
        y = list(vals[i]) + [vals[i][0]]
        ax.plot(angles, y, color=colors[i], lw=cfg.line_width, zorder=3)
        ax.fill(angles, y, color=colors[i], alpha=0.18, zorder=2)
        ax.set_xticks(angles[:-1], cats, fontsize=_fs(cfg, 2.5))
        ax.set_ylim(0, top)
        ax.set_yticks([top * 0.5])
        ax.set_yticklabels([_radar_tick(top, normalize)],
                           fontsize=_fs(cfg, 2.5))
        ax.grid(True, alpha=cfg.grid_alpha)
        # 面板编号并入子图标题：再叠一层 panel_labels 会与标题和顶部类别标签三向压字
        ax.set_title("(%s) %s" % (chr(ord("a") + i), name),
                     fontsize=cfg.base_size, pad=12)
    if title:
        fig.suptitle(title, fontsize=cfg.title_size, y=0.985)
    fig.subplots_adjust(left=left, right=right, top=top_ax, bottom=bottom,
                        hspace=hsp, wspace=wsp)
    return fig, axes


def radar_delta(data: Any, category: str, series: str, value: str,
                baseline: Any, percent: bool = True, title: Optional[str] = None,
                fig_kind: str = "square", palette: Optional[List[str]] = None):
    """差值雷达：各方案相对 ``baseline`` 的偏离，取代"归一化后大家都接近满圈"。

    极坐标原点下移，使 0 差圈位于内侧：正差值向外，负差值向内，
    不会像直接用负半径那样把折线翻到对侧。输入为长表。返回 ``(fig, ax)``。
    """
    cfg = style.ensure()
    mat = _radar_pivot(data, category, series, value)
    base_row = next((n for n in mat.index if str(n) == str(baseline)), None)
    if base_row is None:
        raise ValueError("找不到基准 series %r；现有 series：%s"
                         % (baseline, "、".join(str(s) for s in mat.index)))
    names = [n for n in mat.index if n is not base_row and str(n) != str(baseline)]
    if not names or mat.shape[1] < 3:
        raise ValueError("radar_delta 需要一个基准 series 加至少 1 个对比 series，"
                         "且 category 不少于 3 个")
    cats = [str(c) for c in mat.columns]
    base = mat.loc[base_row].to_numpy(float)
    # 基准为 0 的指标改用全表量级作分母，避免除零产生无穷大的假偏离
    scale = np.where(np.abs(base) > 1e-9, np.abs(base),
                     np.nanmax(np.abs(base)) if np.nanmax(np.abs(base)) > 0 else 1.0)
    alpha = 100.0 if percent else 1.0
    deltas = np.array([(mat.loc[n].to_numpy(float) - base) / scale * alpha for n in names])
    deltas = np.where(np.isnan(deltas), 0.0, deltas)
    span = float(np.nanmax(np.abs(deltas))) or 1.0
    lo, hi = -span * 1.10, span * 1.10
    fig = plt.figure(figsize=cfg.sizes[fig_kind])
    ax = fig.add_subplot(111, polar=True)
    colors = palette or cfg.palette(len(names))
    angles = np.linspace(0, 2 * np.pi, len(cats), endpoint=False).tolist()
    angles += angles[:1]
    for i, name in enumerate(names):
        y = list(deltas[i]) + [deltas[i][0]]
        ax.plot(angles, y, color=colors[i], lw=cfg.line_width,
                label=str(name), zorder=3)
        ax.fill(angles, y, color=colors[i], alpha=0.12, zorder=2)
    ax.plot(angles, [0] * len(angles), ls="--", lw=1.0, color="#555555",
            label="Baseline", zorder=4)
    ax.set_xticks(angles[:-1], cats, fontsize=cfg.base_size - 1)
    ax.set_rorigin(lo)
    ax.set_ylim(lo, hi)
    unit = "%" if percent else ""
    ax.set_rticks([0, hi])
    ax.set_yticklabels(["0", "+%s%s" % (_one(hi), unit)], fontsize=_fs(cfg, 2.5))
    ax.grid(True, alpha=cfg.grid_alpha)
    ax.set_title(title or "Deviation from %s" % base_row, pad=14)
    # 图例移到坐标区右侧：放在正上方会与标题和顶部类别标签同时重叠
    ax.legend(loc="center left", bbox_to_anchor=(1.10, 0.5),
              frameon=cfg.legend_frame)
    return fig, ax


# ------------------------------------------------------- 雷达图变体（阵列/矩阵/带）

def _radar_angles(n: int) -> List[float]:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    return a + a[:1]


def _radar_labels(items, maxlen: int = 13) -> List[str]:
    out = []
    for v in items:
        s = str(v)
        out.append(s if len(s) <= maxlen else s[:maxlen - 1] + "…")
    return out


def _radar_codes(items, maxlen: int = 5) -> List[str]:
    """给密集小多图用的短码：取能互相区分的最短前缀（Coverage→Cov、Cost→Cost）。

    4 列及以上时，完整的角标签会横向伸进相邻面板（"Cost"/"Response"
    互相压成 "Cost Respons" 并被裁掉），靠缩字号只能糊过去。改成
    "短码上轴 + 图下一行图注写全名"，既不压字也不牺牲字号。
    """
    base = [str(v).strip() for v in items]
    codes: List[str] = []
    for i, s in enumerate(base):
        cand = s
        for n in range(2, maxlen + 1):
            cand = s if len(s) <= n else s[:n]
            others = [base[j][:min(n, len(base[j]))] for j in range(len(base)) if j != i]
            if all(cand.lower() != o.lower() for o in others):
                break
        codes.append(cand)
    uniq: List[str] = []
    for i, c in enumerate(codes):
        while any(c.lower() == u.lower() for u in uniq):
            c = "%s%d" % (c, i + 1)
        uniq.append(c)
    return uniq


def _one(x: float) -> str:
    """一位小数并去掉无意义的 .0：47.1728 -> 47.2，100.0 -> 100。"""
    s = "%.1f" % float(x)
    return s[:-2] if s.endswith(".0") else s


def _fs(cfg, drop: float, floor: float = 8.0) -> float:
    """面板内文字字号：随面板数递减，但不低于印刷可读下限 8 pt。"""
    return max(float(cfg.base_size) - drop, floor)


def _radar_tick(top: float, normalize: bool) -> str:
    """径向刻度标签：归一化时固定 50，绝对标尺保留一位小数。"""
    return "50" if normalize else _one(top * 0.5)


def _radar_global_scale(values: np.ndarray, normalize: bool):
    """按指标列共用一套 min/max；常量列落到中点，不产生除零。"""
    a = np.asarray(values, dtype=float)
    if not normalize:
        hi = float(np.nanmax(np.abs(a))) if np.isfinite(a).any() else 1.0
        return a, max(hi, 1.0) * 1.12
    mn = np.nanmin(a, axis=0)
    mx = np.nanmax(a, axis=0)
    flat = np.isclose(mx, mn)
    span = np.where(flat, 1.0, mx - mn)
    scaled = np.where(flat, 50.0, (a - mn) / span * 100.0)
    return scaled, 112.0


def radar_array(data: Any, category: str, series: str, value: str,
                condition: str, normalize: bool = True,
                max_categories: int = 8, max_series: int = 3,
                max_conditions: int = 3, title: Optional[str] = None,
                fig_kind: str = "full", palette: Optional[List[str]] = None):
    """二维雷达阵列：行 = 场景/年份，列 = 方案，每格一幅完整画像。

    ``radar_facets`` 只沿方案方向展开；这里多一层 ``condition``，
    用来回答"同一方案在不同场景下是否保持优势"。所有面板按指标列
    共用全局 min-max，跨场景、跨方案都可比。返回 ``(fig, axes)``。
    """
    cfg = style.ensure()
    df = utils.as_long(data, category, value, series, extra=[condition])
    for c in (category, series, condition):
        df[c] = df[c].astype(str)
    cats = list(dict.fromkeys(df[category]))[:max_categories]
    names = list(dict.fromkeys(df[series]))[:max_series]
    conds = list(dict.fromkeys(df[condition]))[:max_conditions]
    if len(cats) < 3 or not names or not conds:
        raise ValueError("radar_array 至少需要 3 个 category，且要同时给 series 与 condition")
    raw = np.full((len(conds) * len(names), len(cats)), np.nan)
    for i, cond in enumerate(conds):
        for j, name in enumerate(names):
            sub = df[(df[condition] == cond) & (df[series] == name)]
            g = sub.groupby(category, observed=True)[value].mean()
            raw[i * len(names) + j] = [g.get(c, np.nan) for c in cats]
    col_mean = np.nanmean(raw, axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
    raw = np.where(np.isnan(raw), col_mean, raw)
    scaled, top = _radar_global_scale(raw, normalize)

    nrows, ncols = len(conds), len(names)
    w, h = cfg.sizes[fig_kind]
    # 极坐标的 0°/180° 标签向左右各伸出半个词宽；4 列时按默认列距
    # 会和邻面板的标签互压。按列数加宽画幅与间距，不靠缩字号糊过去。
    dense = ncols >= 4
    w_factor = 1.02 if ncols <= 3 else 1.02 + 0.16 * (ncols - 3)
    W = w * w_factor
    # 极坐标轴不能 set_box_aspect（会与 get_data_ratio 冲突报 ValueEror），
    # 改为在画幅层反解高度：让每个面板的框正好是正方形，雷达才不会成椭圆。
    left, right = 0.13, 0.96
    wsp = 0.70 if dense else 0.42
    hsp = 0.58
    top_ax = 0.84 if title else 0.90
    bottom_ax = 0.15 if dense else 0.08
    panel_w = (right - left) * W / (ncols + (ncols - 1) * wsp)
    H = panel_w * (nrows + (nrows - 1) * hsp) / (top_ax - bottom_ax)
    fig, axes = plt.subplots(nrows, ncols, subplot_kw={"polar": True},
                             figsize=(W, H))
    axes_arr = np.asarray(axes, dtype=object).ravel()
    colors = palette or cfg.palette(ncols)
    angles = _radar_angles(len(cats))
    labels = _radar_labels(cats)
    tick_labels = _radar_codes(cats) if dense else labels
    for k, ax in enumerate(axes_arr):
        y = np.r_[scaled[k], scaled[k, 0]]
        ax.plot(angles, y, color=colors[k % ncols], lw=cfg.line_width, zorder=3)
        ax.fill(angles, y, color=colors[k % ncols], alpha=0.16, zorder=2)
        ax.set_xticks(angles[:-1], tick_labels, fontsize=_fs(cfg, 3.2))
        ax.set_ylim(0, top)
        ax.set_yticks([top * 0.5])
        ax.set_yticklabels([_radar_tick(top, normalize)],
                           fontsize=_fs(cfg, 3.5))
        ax.grid(True, alpha=cfg.grid_alpha)
        if k < ncols:
            ax.set_title(names[k], fontsize=cfg.base_size, pad=10)
    fig.subplots_adjust(left=left, right=right, top=top_ax,
                        bottom=bottom_ax, hspace=hsp, wspace=wsp)
    for i, cond in enumerate(conds):
        yc = top_ax - (i + 0.5) * (top_ax - bottom_ax) / nrows
        fig.text(0.055, yc, _radar_labels([cond], 11)[0], ha="right", va="center",
                 rotation=90, fontsize=cfg.base_size)
    if dense:
        key = "   ".join("%s=%s" % (c, l) for c, l in zip(tick_labels, labels))
        fig.text(0.5, 0.028, key, ha="center", va="center",
                 fontsize=cfg.caption_size, color="0.25")
    if title:
        fig.suptitle(title, fontsize=cfg.title_size, y=0.99)
    return fig, axes


def radar_matrix(data: Any, category: str, series: str, value: str,
                 cluster: str, normalize: bool = True, max_series: int = 4,
                 max_clusters: int = 4, max_metrics: int = 8,
                 title: Optional[str] = None, fig_kind: str = "full",
                 palette: Optional[List[str]] = None):
    """指标簇雷达矩阵：每个面板只画一个准则簇，面板内叠全部方案。

    当指标超过 10 项时，单幅雷达的多边形会互相缠绕。按 ``cluster``
    拆成 3--5 项一组的小雷达，既保留组内权衡，又避免跨组尺度串扰。
    面板间仍按指标列共用全局标尺。返回 ``(fig, axes)``。
    """
    cfg = style.ensure()
    df = utils.as_long(data, category, value, series, extra=[cluster])
    for c in (category, series, cluster):
        df[c] = df[c].astype(str)
    owner = (df.groupby(category, observed=True)[cluster]
               .agg(lambda s: s.mode().iat[0] if len(s) else s.iat[0]))
    cats = list(dict.fromkeys(df[category]))[:max_clusters * max_metrics]
    names = list(dict.fromkeys(df[series]))[:max_series]
    clusters = list(dict.fromkeys(owner.get(c, "") for c in cats))
    clusters = [c for c in clusters if c][:max_clusters]
    panels = []
    for cl in clusters:
        members = [c for c in cats if owner.get(c) == cl][:max_metrics]
        if len(members) >= 3:
            panels.append((cl, members))
    if not panels or not names:
        raise ValueError("radar_matrix 至少需要 1 个指标簇，且每簇至少 3 个指标")
    pivot = _radar_pivot(df, category, series, value)
    raw = np.full((len(names), len(cats)), np.nan)
    for i, name in enumerate(names):
        if name in pivot.index:
            raw[i] = [pivot.loc[name].get(c, np.nan) for c in cats]
    col_mean = np.nanmean(raw, axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
    raw = np.where(np.isnan(raw), col_mean, raw)
    scaled, top = _radar_global_scale(raw, normalize)
    col_idx = {c: i for i, c in enumerate(cats)}

    ncols = min(2, len(panels))
    nrows = int(np.ceil(len(panels) / ncols))
    w, h = cfg.sizes[fig_kind]
    fig, axes = plt.subplots(nrows, ncols, subplot_kw={"polar": True},
                             figsize=(w * 1.02, max(h, 2.15 * nrows) * 1.02))
    axes_arr = np.asarray(axes, dtype=object).ravel()
    for ax in axes_arr[len(panels):]:
        ax.set_visible(False)
    colors = palette or cfg.palette(len(names))
    handles = []
    for k, (cl, members) in enumerate(panels):
        ax = axes_arr[k]
        idx = [col_idx[c] for c in members]
        angles = _radar_angles(len(members))
        for i, name in enumerate(names):
            y = np.r_[scaled[i, idx], scaled[i, idx[0]]]
            ax.plot(angles, y, color=colors[i], lw=cfg.line_width,
                    label=name, zorder=3)
            ax.fill(angles, y, color=colors[i], alpha=0.06, zorder=2)
            if k == 0:
                handles.append(plt.Line2D([0], [0], color=colors[i],
                                          lw=cfg.line_width, label=name))
        ax.set_xticks(angles[:-1], _radar_labels(members),
                      fontsize=_fs(cfg, 3.0))
        ax.set_ylim(0, top)
        ax.set_yticks([top * 0.5])
        ax.set_yticklabels([_radar_tick(top, normalize)],
                           fontsize=_fs(cfg, 3.5))
        ax.grid(True, alpha=cfg.grid_alpha)
        ax.set_title("(%s) %s" % (chr(ord("a") + k), cl),
                     fontsize=cfg.base_size, pad=10)
    top_ax = 0.83 if title else 0.89
    fig.subplots_adjust(left=0.06, right=0.78 if len(names) > 1 else 0.95,
                        top=top_ax, bottom=0.08, hspace=0.58, wspace=0.42)
    if len(names) > 1:
        fig.legend(handles=handles, labels=names, loc="center right",
                   bbox_to_anchor=(0.98, 0.5), frameon=cfg.legend_frame)
    if title:
        fig.suptitle(title, fontsize=cfg.title_size, y=0.99)
    return fig, axes


def radar_band(data: Any, category: str, series: str, value: str,
               qlo: float = 25, qhi: float = 75, normalize: bool = True,
               max_categories: int = 10, max_series: int = 4,
               title: Optional[str] = None, fig_kind: str = "square",
               palette: Optional[List[str]] = None):
    """分位带雷达：从重复观测直接算中位数与 [qlo, qhi] 带。

    ``radar_compare(ci=...)`` 要用户先给上下界，容易手填假区间；这里
    每个 (方案, 指标) 单元至少有两次观测才会形成带，否则退化为细线。
    归一化时上下界与中位数共用同一套 min/max，带的宽度不会被拉伸。
    """
    if not 0 <= qlo < qhi <= 100:
        raise ValueError("分位参数需在 0 到 100 之间，且 qlo 必须小于 qhi"
                         "（当前 qlo=%s, qhi=%s）" % (qlo, qhi))
    cfg = style.ensure()
    df = utils.as_long(data, category, value, series)
    for c in (category, series):
        df[c] = df[c].astype(str)
    cats = list(dict.fromkeys(df[category]))[:max_categories]
    names = list(dict.fromkeys(df[series]))[:max_series]
    if len(cats) < 3 or not names:
        raise ValueError("radar_band 至少需要 3 个 category 和 1 个 series")
    g = df.groupby([series, category], observed=True)[value]
    stat = g.agg(median="median", lo=lambda s: np.percentile(s, qlo),
                 hi=lambda s: np.percentile(s, qhi), n="size")
    if int(stat["n"].max()) <= 1:
        raise ValueError("radar_band 需要每个 (series, category) 单元至少 2 次重复观测，"
                         "才能算出分位带")
    med = np.full((len(names), len(cats)), np.nan)
    lo = np.full_like(med, np.nan)
    hi = np.full_like(med, np.nan)
    for i, name in enumerate(names):
        for j, c in enumerate(cats):
            try:
                row = stat.loc[(name, c)]
            except KeyError:
                continue
            med[i, j], lo[i, j], hi[i, j] = row["median"], row["lo"], row["hi"]
    fill = np.nanmean(med, axis=0)
    fill = np.where(np.isfinite(fill), fill, 0.0)
    for mat in (med, lo, hi):
        idx = np.where(np.isnan(mat))
        mat[idx] = np.take(fill, idx[1])
    if normalize:
        mn = np.nanmin(lo, axis=0)
        mx = np.nanmax(hi, axis=0)
        flat = np.isclose(mx, mn)
        span = np.where(flat, 1.0, mx - mn)
        scale = lambda a: np.where(flat, 50.0, (a - mn) / span * 100.0)
        lo, med, hi = scale(lo), scale(med), scale(hi)
        top = 112.0
    else:
        top = max(float(np.nanmax(np.abs(hi))), 1.0) * 1.12
    fig = plt.figure(figsize=cfg.sizes[fig_kind])
    ax = fig.add_subplot(111, polar=True)
    colors = palette or cfg.palette(len(names))
    angles = _radar_angles(len(cats))
    for i, name in enumerate(names):
        ax.fill_between(angles, np.r_[lo[i], lo[i, 0]], np.r_[hi[i], hi[i, 0]],
                        color=colors[i], alpha=0.14, zorder=2)
        ax.plot(angles, np.r_[med[i], med[i, 0]], color=colors[i],
                lw=cfg.line_width, label=name, zorder=3)
    if normalize:
        ax.plot(angles, [50] * len(angles), ls="--", lw=0.9,
                color="#777777", label="Mid-scale", zorder=1)
    ax.set_xticks(angles[:-1], _radar_labels(cats), fontsize=_fs(cfg, 1))
    ax.set_ylim(0, top)
    ax.set_yticks([top * 0.5])
    ax.set_yticklabels([_radar_tick(top, normalize)],
                       fontsize=_fs(cfg, 2.5))
    ax.grid(True, alpha=cfg.grid_alpha)
    ax.set_title(title or "Median with %g--%g%% interval" % (qlo, qhi), pad=12)
    ax.legend(loc="center left", bbox_to_anchor=(1.10, 0.5),
              frameon=cfg.legend_frame)
    return fig, ax


# ---------------------------------------------------------------- 箱线图进阶

def _sig_mark(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def box_annotated(data: Any, x: str, y: str, pairs: Optional[Sequence] = None,
                  control: Any = None, correction: str = "bonferroni",
                  showpoints: bool = False, title: Optional[str] = None,
                  xlabel: Optional[str] = None, ylabel: Optional[str] = None,
                  ax=None, fig_kind: str = "full", palette: Optional[List[str]] = None):
    """带统计检验标注的箱线图：组间两两 Mann-Whitney U，默认 Bonferroni 校正。

    ``pairs`` 显式指定要连线的组别；不给时：有 ``control`` 则只连对照组与
    其余组，组数 ≤4 则全两两，否则连首组与其余组。每组样本不足 3 个时
    跳过对应检验。图底注明检验方法与校正倍数，避免把星号当成"显著即真"。
    """
    cfg = style.ensure()
    df = utils.as_long(data, x, y)
    cats = list(df[x].drop_duplicates())
    if len(cats) < 2:
        raise ValueError("box_annotated 至少需要 2 个分组")
    buckets = [utils.to_array(df.loc[df[x] == c, y]) for c in cats]
    usable = [i for i, b in enumerate(buckets) if b.size >= 3]
    fig, ax, _ = resolve_axes(ax, fig_kind)
    colors = palette or cfg.palette(1)
    bp = ax.boxplot([buckets[i] for i in usable],
                    positions=usable, widths=0.55, patch_artist=True,
                    showfliers=False, zorder=3)
    for patch in bp["boxes"]:
        patch.set_facecolor(colors[0])
        patch.set_alpha(0.78)
    for key in ("whiskers", "caps", "medians"):
        for item in bp[key]:
            item.set_color("#222222")
            item.set_linewidth(1.0)
    if showpoints:
        rng = np.random.default_rng(7)
        for i in usable:
            arr = buckets[i]
            jitter = rng.uniform(-0.10, 0.10, arr.size)
            ax.scatter(np.full(arr.size, i) + jitter, arr, s=9,
                       color=colors[0], alpha=0.55, edgecolor="none", zorder=4)
    ax.set_xticks(np.arange(len(cats)), [str(c) for c in cats])

    def locate(c):
        key = c if c in cats else next((v for v in cats if str(v) == str(c)), None)
        return None if key is None else cats.index(key)

    if pairs is None:
        if control is not None:
            ci = locate(control)
            pairs = [(ci, j) for j in usable if j != ci] if ci is not None else []
        elif len(usable) <= 4:
            pairs = [(usable[i], usable[j])
                     for i in range(len(usable)) for j in range(i + 1, len(usable))]
        else:
            pairs = [(usable[0], j) for j in usable[1:]]
    else:
        pairs = [(locate(a), locate(b)) for a, b in pairs]
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None
             and a in usable and b in usable and a != b]
    all_vals = np.concatenate([buckets[i] for i in usable]) if usable else np.array([0.0])
    vmax, vmin = float(all_vals.max()), float(all_vals.min())
    span = (vmax - vmin) or 1.0
    top = vmax
    n_tests = max(len(pairs), 1)
    for k, (a, b) in enumerate(pairs):
        res = stats.mannwhitneyu(buckets[a], buckets[b], alternative="two-sided")
        p = float(res.pvalue)
        if correction == "bonferroni":
            p = min(p * n_tests, 1.0)
        elif correction not in (None, "none"):
            raise ValueError("correction 只能是 'bonferroni' 或 None")
        level = top + span * (0.05 + 0.065 * k)
        xa, xb = min(a, b), max(a, b)
        ax.plot([xa, xa, xb, xb],
                [level - span * 0.018, level, level, level - span * 0.018],
                color="#333333", lw=0.9, zorder=5)
        ax.text((xa + xb) / 2, level + span * 0.006, _sig_mark(p),
                ha="center", va="bottom", fontsize=cfg.base_size - 0.5, zorder=6)
        top = level
    ax.set_ylim(vmin - span * 0.06, top + span * 0.11)
    style.finalize(ax, title=title, xlabel=xlabel or x, ylabel=ylabel or y,
                   legend=False)
    tag = "Mann-Whitney U, two-sided"
    if correction == "bonferroni" and pairs:
        tag += "  |  Bonferroni x%d" % n_tests
    fig.text(0.5, 0.012, tag, ha="center", va="bottom",
             fontsize=cfg.base_size - 2, color="#555555")
    fig.subplots_adjust(bottom=0.16)
    return fig, ax


def raincloud(data: Any, x: str, y: str, hue: Optional[str] = None,
              seed: int = 7, title: Optional[str] = None,
              xlabel: Optional[str] = None, ylabel: Optional[str] = None,
              ax=None, fig_kind: str = "full", palette: Optional[List[str]] = None):
    """雨云图：左半核密度 + 中央箱线 + 右侧抖动点，三者共享同一位置。

    比单纯箱线多给出分布形状，又比小提琴图保留原始样本。``hue`` 存在时
    在同一类别内并排。返回 ``(fig, ax)``。
    """
    cfg = style.ensure()
    df = utils.as_long(data, x, y, hue)
    cats = list(df[x].drop_duplicates())
    names = list(df[hue].drop_duplicates()) if hue else [None]
    colors = palette or cfg.palette(len(names))
    rng = np.random.default_rng(seed)
    fig, ax, _ = resolve_axes(ax, fig_kind)
    slot = 0.80 / max(len(names), 1)
    half = min(slot * 0.42, 0.30)
    handles = []
    for i, c in enumerate(cats):
        for j, s in enumerate(names):
            sub = df[df[x] == c]
            if hue:
                sub = sub[sub[hue] == s]
            arr = utils.to_array(sub[y])
            if arr.size == 0:
                continue
            center = i + (j - (len(names) - 1) / 2) * slot
            if arr.size > 3:
                grid = np.linspace(arr.min(), arr.max(), 160)
                try:
                    from scipy.stats import gaussian_kde
                    dens = gaussian_kde(arr)(grid)
                except (ValueError, np.linalg.LinAlgError):
                    dens = np.zeros_like(grid)
                peak = dens.max() if dens.max() > 0 else 1.0
                ax.fill_betweenx(grid, center - half * dens / peak, center,
                                 color=colors[j], alpha=0.40, lw=0, zorder=2)
            q1, med, q3 = np.percentile(arr, [25, 50, 75])
            iqr = q3 - q1
            whislo = max(float(arr.min()), q1 - 1.5 * iqr)
            whishi = min(float(arr.max()), q3 + 1.5 * iqr)
            bp = ax.bxp([{"label": "_", "whislo": whislo, "q1": q1, "med": med,
                          "q3": q3, "whishi": whishi, "fliers": []}],
                        positions=[center + half * 0.12], widths=slot * 0.13,
                        showfliers=False, patch_artist=True, manage_ticks=False,
                        zorder=4)
            bp["boxes"][0].set_facecolor("white")
            bp["boxes"][0].set_edgecolor("#222222")
            jx = center + rng.uniform(half * 0.55, half * 1.08, arr.size)
            ax.scatter(jx, arr, s=9, color=colors[j], alpha=0.62,
                       edgecolor="none", zorder=5)
            if hue and i == 0:
                handles.append(Patch(facecolor=colors[j], alpha=0.55, label=str(s)))
    ax.set_xticks(np.arange(len(cats)), [str(c) for c in cats])
    style.finalize(ax, title=title, xlabel=xlabel or x, ylabel=ylabel or y,
                   legend=False)
    if handles:
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01),
                  ncol=min(len(handles), 4), frameon=cfg.legend_frame)
        if title:
            ax.set_title(title, pad=34)
    return fig, ax
