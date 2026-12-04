# -*- coding: utf-8 -*-
"""聚类与降维图族：PCA 双标图 / 聚类散点 / k 选择 / 层次聚类树状图。

这四类图在 O 奖论文里高频出现：已提取的 43 条图题中 ``cluster_pca`` 占 4 条，
仅次于 map / line_trend / distribution，而原图库完全没有对应能力。它们回答
三个连续的问题：样本能否自然分组、k 取多少、哪些变量主导了分组。

依赖 scikit-learn（可选依赖）：``pip install mcmplot[ml]``。
树状图只用 SciPy，不需要 scikit-learn。
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .. import style, utils
from ._base import resolve_axes

__all__ = ["pca_biplot", "cluster_scatter", "k_selection", "dendrogram"]


def _require_sklearn():
    """延迟导入：未安装 scikit-learn 时给出可执行的安装提示。"""
    try:
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA
        from sklearn.metrics import silhouette_score
    except ImportError as exc:
        raise ImportError(
            "聚类/PCA 图型需要 scikit-learn，请安装：pip install mcmplot[ml]"
        ) from exc
    return KMeans, PCA, silhouette_score


def _numeric_columns(df: pd.DataFrame, cols: Optional[Sequence[str]]) -> list:
    cols = list(cols) if cols is not None else [
        c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
    ]
    utils.require_columns(df, cols)
    return cols


def _matrix(df: pd.DataFrame, cols: Sequence[str], scale: bool = True) -> np.ndarray:
    """数值矩阵 + 列标准化。缺值按列均值补齐，避免单个 NaN 让整张图崩掉。"""
    x = np.array(df[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(float),
                 dtype=float, copy=True)
    if np.isnan(x).any():
        fill = np.nanmean(x, axis=0)
        fill = np.where(np.isnan(fill), 0.0, fill)
        rows, cols_idx = np.where(np.isnan(x))
        x[rows, cols_idx] = fill[cols_idx]
    if scale:
        sd = x.std(axis=0)
        x = (x - x.mean(axis=0)) / np.where(sd > 1e-12, sd, 1.0)
    return x


def _groups(df: pd.DataFrame, hue: Optional[str]):
    """返回 [(组名, 行位置数组), ...]；无 hue 时视为单组。"""
    if hue and hue in df.columns:
        return list(df.groupby(hue, sort=False, observed=True).indices.items())
    return [(None, np.arange(len(df)))]


def pca_biplot(data: Any, cols: Optional[Sequence[str]] = None,
               hue: Optional[str] = None, scale: bool = True,
               show_loading: bool = True, max_loadings: int = 6,
               title: Optional[str] = None, ax=None, fig_kind: str = "full",
               palette: Optional[Sequence[str]] = None,
               random_state: int = 0):
    """PCA 双标图：样本投影 + 变量载荷箭头 + 方差解释率。

    ``hue`` 给定时按该列着色（不参与 PCA）；否则所有样本同色。
    载荷箭头默认只画前 ``max_loadings`` 个变量——箭头标签属于用户注释，
    数量一多就会互相压字，这是体检反馈反复验证过的约束。

    返回 ``(fig, ax)``，不写盘。
    """
    cfg = style.ensure()
    df = utils.frame(data)
    cols = _numeric_columns(df, cols)
    if len(cols) < 2 or len(df) < 3:
        raise ValueError("pca_biplot 至少需要 2 个数值列和 3 行样本")

    _KMeans, PCA, _sil = _require_sklearn()
    x = _matrix(df, cols, scale)
    model = PCA(n_components=2).fit(x)
    z = model.transform(x)
    # 标准 correlation biplot：样本投影归一到单位圆内，载荷取变量与 PC 的
    # 相关系数（components * sqrt(n-1)）。两者同尺度，箭头与标签才沿圆周
    # 分散；否则低解释率数据下所有箭头都缩在原点，标签必然糊成一团。
    radius = float(np.sqrt((z ** 2).sum(axis=1)).max())
    z_plot = z / radius if radius > 1e-9 else z
    groups = _groups(df, hue)

    fig, ax, _ = resolve_axes(ax, fig_kind)
    colors = palette or cfg.palette(len(groups))
    for i, (name, idx) in enumerate(groups):
        ax.scatter(z_plot[idx, 0], z_plot[idx, 1], s=cfg.base_size ** 1.35,
                   alpha=0.78, color=colors[i % len(colors)], edgecolor="none",
                   label=str(name)[:14] if name is not None else None)

    ratio = model.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({ratio[0]:.1%})")
    ax.set_ylabel(f"PC2 ({ratio[1]:.1%})")

    if show_loading:
        # 载荷缩放到与散点云同量级，箭头长度才有解释意义。
        # 变量名是用户注释：高度相关的变量（如 TMAX/TMIN）载荷方向几乎重合，
        # 全画会让标签压字 90%。这里贪心选取角度和距离都分离的载荷——
        # 共线变量只留一个，本身就是正确的统计信号，而非靠缩小字号掩盖。
        # 标准化数据下 corr(x_i, PC_j) = loading_{ij} * sqrt(var_j)，
        # 取值天然落在 [-1,1]，与单位圆内的样本投影同尺度。
        load = model.components_[:2].T * np.sqrt(model.explained_variance_[:2])
        factor = 0.85
        angle_gap = np.deg2rad(32)
        min_dist = 0.35
        selected: list = []
        for j in np.argsort(-np.abs(load).sum(axis=1)):
            ex, ey = float(load[j, 0] * factor), float(load[j, 1] * factor)
            ang = np.arctan2(ey, ex)
            if all(
                abs(np.arctan2(np.sin(ang - np.arctan2(
                    load[k, 1] * factor, load[k, 0] * factor)),
                    np.cos(ang - np.arctan2(
                        load[k, 1] * factor, load[k, 0] * factor)))) >= angle_gap
                and np.hypot(ex - load[k, 0] * factor,
                             ey - load[k, 1] * factor) >= min_dist
                for k in selected
            ):
                selected.append(j)
            if len(selected) >= max_loadings:
                break
        labels = []
        for j in selected:
            ex, ey = float(load[j, 0] * factor), float(load[j, 1] * factor)
            ax.annotate("", xy=(ex, ey), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="->", lw=1.0,
                                        color="#C0504D"))
            t = ax.text(ex * 1.05, ey * 1.05, str(cols[j])[:8],
                        fontsize=cfg.base_size - 2, ha="left", va="center")
            labels.append([t, ex, ey])

        # 角度筛选无法顾及文本宽度（AWND/PRCP 都是 4 字符仍会压字）。
        # 用真实渲染包围盒做几轮径向避让，把冲突标签沿箭头方向推开。
        for _ in range(5):
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            boxes = [item[0].get_window_extent(renderer=renderer) for item in labels]
            moved = False
            for i in range(len(boxes)):
                for k in range(i + 1, len(boxes)):
                    a, b = boxes[i], boxes[k]
                    ix = min(a.x1, b.x1) - max(a.x0, b.x0)
                    iy = min(a.y1, b.y1) - max(a.y0, b.y0)
                    if ix <= 0 or iy <= 0:
                        continue
                    ov = ix * iy / min(a.width * a.height, b.width * b.height)
                    if ov <= 0.10:
                        continue
                    item = labels[k]
                    item[1] *= 1.10
                    item[2] *= 1.10
                    item[0].set_position((item[1] * 1.05, item[2] * 1.05))
                    moved = True
            if not moved:
                break

        # ax.text 不参与 autoscale：标签推到单位圆外后必须显式扩轴，
        # 否则会被判为「注释出界」（实测 100% 超出画布）。
        xs = np.concatenate([z_plot[:, 0], [it[1] * 1.05 for it in labels]])
        ys = np.concatenate([z_plot[:, 1], [it[2] * 1.05 for it in labels]])
        span = max(float(np.abs(xs).max()), float(np.abs(ys).max()), 1e-6)
        ax.set_xlim(-span * 1.18, span * 1.18)
        ax.set_ylim(-span * 1.18, span * 1.18)
    style.finalize(ax, title=title)
    return fig, ax


def cluster_scatter(data: Any, cols: Optional[Sequence[str]] = None,
                    hue: Optional[str] = None, k: int = 3,
                    show_centroid: bool = True, scale: bool = True,
                    title: Optional[str] = None, ax=None, fig_kind: str = "full",
                    palette: Optional[Sequence[str]] = None,
                    random_state: int = 0):
    """聚类散点图：KMeans 分组（或按现成 ``hue`` 分组）+ 质心。

    ``cols`` 超过 2 列时先做 PCA 降到二维，因此任意维度的数据都能出图。
    给定 ``hue`` 时不再重新聚类，质心取各组均值——适用于已有分组标签的数据。
    """
    cfg = style.ensure()
    df = utils.frame(data)
    cols = _numeric_columns(df, cols)
    if len(cols) < 2 or len(df) < 3:
        raise ValueError("cluster_scatter 至少需要 2 个数值列和 3 行样本")

    KMeans, PCA, _sil = _require_sklearn()
    x = _matrix(df, cols, scale)
    high_dim = x.shape[1] > 2
    projector = PCA(n_components=2).fit(x) if high_dim else None
    z = projector.transform(x) if high_dim else x

    fig, ax, _ = resolve_axes(ax, fig_kind)
    colors = palette or cfg.palette(10)

    if hue and hue in df.columns:
        groups = _groups(df, hue)[:8]   # 图例超过 8 项必然拥挤，截断为 8
        for i, (name, idx) in enumerate(groups):
            ax.scatter(z[idx, 0], z[idx, 1], s=cfg.base_size ** 1.3, alpha=0.72,
                       color=colors[i % len(colors)], edgecolor="none",
                       label=str(name)[:12])
            if show_centroid:
                c = z[idx].mean(axis=0)
                ax.scatter(*c, marker="D", s=cfg.base_size ** 1.9,
                           color=colors[i % len(colors)], edgecolor="#1A1A1A", lw=0.7, zorder=5)
        legend = True
    else:
        k = int(np.clip(k, 2, max(2, min(8, len(df) - 1))))
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(x)
        for i in range(k):
            idx = np.where(km.labels_ == i)[0]
            ax.scatter(z[idx, 0], z[idx, 1], s=cfg.base_size ** 1.3, alpha=0.72,
                       color=colors[i % len(colors)], edgecolor="none",
                       label=f"Cluster {i + 1}")
        if show_centroid:
            centers = (projector.transform(km.cluster_centers_)
                       if high_dim else km.cluster_centers_)
            ax.scatter(centers[:, 0], centers[:, 1], marker="D",
                       s=cfg.base_size ** 1.9, color="#1A1A1A", zorder=5,
                       label="Centroid")
        legend = True

    ax.set_xlabel("PC1" if high_dim else cols[0])
    ax.set_ylabel("PC2" if high_dim else cols[1])
    style.finalize(ax, title=title, legend=legend)
    return fig, ax


def k_selection(data: Any, cols: Optional[Sequence[str]] = None,
                k_max: int = 8, scale: bool = True, random_state: int = 0,
                title: Optional[str] = None, fig_kind: str = "full"):
    """k 选择双面板：左为 inertia 肘部曲线，右为轮廓系数，自动标出最优 k。

    轮廓系数同时兼顾簇内紧密度与簇间分离度，比只看肘部更稳健；两图并列
    便于互相印证。返回 ``(fig, axes)``，不写盘。
    """
    cfg = style.ensure()
    df = utils.frame(data)
    cols = _numeric_columns(df, cols)
    if len(cols) < 2 or len(df) < 5:
        raise ValueError("k_selection 至少需要 2 个数值列和 5 行样本")

    KMeans, _PCA, silhouette_score = _require_sklearn()
    x = _matrix(df, cols, scale)
    if np.unique(x, axis=0).shape[0] < 3:
        raise ValueError("k_selection 需要至少 3 个不同样本；当前数据在标准化后只有 %d 个"
                         % np.unique(x, axis=0).shape[0])
    upper = int(min(k_max, len(df) - 1))
    ks = list(range(2, upper + 1))
    inertia, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(x)
        inertia.append(float(km.inertia_))
        sil.append(float(silhouette_score(x, km.labels_)))

    fig, axes = style.figure(kind=fig_kind, nrows=1, ncols=2)
    w, h = fig.get_size_inches()
    fig.set_size_inches(w * 1.65, h)
    ax1, ax2 = np.asarray(axes).ravel()

    ax1.plot(ks, inertia, marker="o", lw=cfg.line_width, color=cfg.palette(1)[0])
    ax1.set_xlabel("Number of clusters k")
    ax1.set_ylabel("Within-cluster sum of squares")
    ax1.set_xticks(ks)

    ax2.plot(ks, sil, marker="s", lw=cfg.line_width, color=cfg.palette(2)[1])
    best = ks[int(np.argmax(sil))]
    sil_lo, sil_hi = float(min(sil)), float(max(sil))
    pad = max((sil_hi - sil_lo) * 0.30, 0.02)
    ax2.set_ylim(sil_lo - pad * 0.4, sil_hi + pad)
    # 参考竖线只画到曲线为止：axvline 贯穿整个面板，必然穿过标在峰顶的文字
    ax2.plot([best, best], [sil_lo - pad * 0.4, sil_hi], ls="--", lw=0.9,
             color="#C0504D", zorder=2)
    ax2.set_xlabel("Number of clusters k")
    ax2.set_ylabel("Silhouette score")
    ax2.set_xticks(ks)
    ann = ax2.text(best, sil_hi, f"best k={best}", fontsize=cfg.base_size - 2,
                   ha="center", va="bottom", zorder=5)
    ax2._mcm_lift_anns = [ann]
    style.lift_annotation_above_data(fig, ax2, ann)

    for ax in (ax1, ax2):
        style.finalize(ax, legend=False)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig, axes


def dendrogram(data: Any, cols: Optional[Sequence[str]] = None,
               method: str = "ward", max_leaf: int = 12,
               labels: Optional[Sequence[str]] = None,
               title: Optional[str] = None, ax=None, fig_kind: str = "full"):
    """层次聚类树状图：展示样本的嵌套分组结构。

    样本超过 ``max_leaf`` 时用 ``truncate_mode='lastp'`` 合并尾部叶子，
    避免几十个旋转标签把横轴撑爆。只依赖 SciPy，不需要 scikit-learn。
    """
    from scipy.cluster.hierarchy import dendrogram as _dendro, linkage

    cfg = style.ensure()
    df = utils.frame(data)
    cols = _numeric_columns(df, cols)
    if len(cols) < 2 or len(df) < 3:
        raise ValueError("dendrogram 至少需要 2 个数值列和 3 行样本")

    x = _matrix(df, cols, scale=True)
    z = linkage(x, method=method)
    fig, ax, _ = resolve_axes(ax, fig_kind)

    if len(df) > max_leaf:
        _dendro(z, ax=ax, truncate_mode="lastp", p=max_leaf,
                leaf_rotation=90, leaf_font_size=cfg.base_size - 2,
                show_contracted=True)
    else:
        leaf_labels = (list(labels) if labels is not None
                       else [str(s)[:8] for s in df.index])
        _dendro(z, ax=ax, labels=leaf_labels, leaf_rotation=90,
                leaf_font_size=cfg.base_size - 2)
    ax.set_xlabel("Sample" if len(df) <= max_leaf else "Cluster size")
    ax.set_ylabel("Distance")
    style.finalize(ax, title=title, legend=False)
    return fig, ax
