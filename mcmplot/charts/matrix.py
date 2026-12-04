# -*- coding: utf-8 -*-
"""matrix.py —— 热力矩阵类图型（参数扫描热力图、相关系数、混淆矩阵）。

默认带色条 + 数值标注；标注精度由配置 ``heatmap_fmt`` 控制（默认 2 位，
避免 O 奖论文里出现的 6 位小数噪声）；坐标长标签自动旋转。
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from .. import style, utils
from ._base import resolve_axes

__all__ = ["heatmap_matrix", "corr_heatmap", "confusion_matrix"]


def heatmap_matrix(data: Any = None, x: Optional[str] = None, y: Optional[str] = None,
                   value: Optional[str] = None, matrix: Any = None,
                   annotate: bool = True, fmt: Optional[str] = None,
                   cmap: Optional[str] = None, colorbar: bool = True,
                   colorbar_label: Optional[str] = None, title: Optional[str] = None,
                   xlabel: Optional[str] = None, ylabel: Optional[str] = None,
                   vmin: Optional[float] = None, vmax: Optional[float] = None,
                   mask: Optional[np.ndarray] = None, xrot: float = 45,
                   ax=None, fig_kind: str = "full", **kwargs):
    """通用热力矩阵。

    输入二选一：
      * 长表 ``data`` + ``x``/``y``/``value``（自动透视，缺项记 NaN）；
      * ``matrix`` 二维数组（可带 ``xticklabels`` / ``yticklabels`` 关键字）。
    """
    cfg = style.ensure()
    xt = kwargs.pop("xticklabels", None)
    yt = kwargs.pop("yticklabels", None)
    if matrix is None:
        if data is None or not all([x, y, value]):
            raise ValueError("请二选一：传 matrix=，或传 data= 并同时给 x/y/value")
        df = utils.frame(data)
        utils.require_columns(df, [x, y, value])
        df = df.groupby([y, x], observed=True, as_index=False)[value].mean()
        mat = df.pivot(index=y, columns=x, values=value)
        matrix = mat.to_numpy(float)
        xt, yt = list(mat.columns), list(mat.index)
    else:
        # DataFrame 直接当矩阵时，行/列标签就是它的 index/columns；
        # 旧版只 np.asarray 丢掉标签，热力图会变成没有国名/项目名的色块。
        if hasattr(matrix, "columns") and hasattr(matrix, "index"):
            xt, yt = list(matrix.columns), list(matrix.index)
        matrix = np.asarray(matrix, dtype=float)
    fig, ax, created = resolve_axes(ax, fig_kind)
    cmap = cmap or cfg.sequential
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation="nearest", **kwargs)
    ax.set_xticks(np.arange(matrix.shape[1]), xt if xt is not None else [])
    ax.set_yticks(np.arange(matrix.shape[0]), yt if yt is not None else [])
    if xrot:
        for t in ax.get_xticklabels():
            t.set_rotation(xrot)
            t.set_horizontalalignment("right")
    if annotate:
        f = fmt or cfg.heatmap_fmt
        thresh = (np.nanmax(matrix) + np.nanmin(matrix)) / 2 if np.isfinite(matrix).any() else 0
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                v = matrix[i, j]
                if (mask is not None and mask[i, j]) or not np.isfinite(v):
                    continue
                ax.text(j, i, format(v, f), ha="center", va="center",
                        color="white" if v > thresh else "#1A1A1A",
                        fontsize=cfg.base_size - 1.0)
    if colorbar:
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        if colorbar_label:
            cb.set_label(colorbar_label, fontsize=cfg.base_size)
        cb.ax.tick_params(labelsize=cfg.base_size - 1)
    ax.set_title(title) if title else None
    ax.set_xlabel(xlabel) if xlabel else None
    ax.set_ylabel(ylabel) if ylabel else None
    ax.grid(False)
    return fig, ax


def corr_heatmap(data: Any, cols: Optional[Sequence[str]] = None,
                 method: str = "pearson", annotate: bool = True,
                 cmap: Optional[str] = None, mask_upper: bool = False,
                 title: Optional[str] = None, ax=None, fig_kind: str = "square",
                 fmt: Optional[str] = None, **kwargs):
    """相关系数矩阵。默认色盲安全的 RdBu_r，右三角可隐藏。"""
    cfg = style.ensure()
    df = utils.frame(data)
    if cols:
        utils.require_columns(df, cols)
        df = df.loc[:, cols]
    num = df.select_dtypes(include=[np.number])
    corr = num.corr(method=method)
    mat = corr.to_numpy(float)
    labels = list(corr.columns)
    mask = None
    if mask_upper:
        mask = np.triu(np.ones_like(mat, dtype=bool), k=1)
        shown = np.where(mask, np.nan, mat)
    else:
        shown = mat
    fig, ax, created = resolve_axes(ax, fig_kind)
    im = ax.imshow(shown, aspect="auto", cmap=cmap or cfg.diverging, vmin=-1, vmax=1,
                   **kwargs)
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_yticks(np.arange(len(labels)), labels)
    for t in ax.get_xticklabels():
        t.set_rotation(45)
        t.set_horizontalalignment("right")
    # 反馈闭环（2026-12-01）抓到 40 条注释压字：26 列相关矩阵逐格标数值时
    # 相邻数字重叠 60% 以上。经验阈值：矩阵边长 > 10 时逐格标注不可读，
    # 交给颜色与色标即可；用户显式 annotate=False 也能关掉。
    if annotate and mat.shape[0] <= 10 and mat.shape[1] <= 10:
        f = fmt or cfg.heatmap_fmt
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if mask is not None and mask[i, j]:
                    continue
                v = mat[i, j]
                ax.text(j, i, format(v, f), ha="center", va="center",
                        color="white" if abs(v) > 0.75 else "#1A1A1A",
                        fontsize=cfg.base_size - 1.2)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=cfg.base_size - 1)
    ax.set_title(title) if title else None
    ax.grid(False)
    return fig, ax


def confusion_matrix(y_true: Any, y_pred: Any, labels: Optional[Sequence[Any]] = None,
                     normalize: bool = False, annotate: bool = True,
                     cmap: str = "Blues", title: Optional[str] = None,
                     xlabel: Optional[str] = "Predicted", ylabel: Optional[str] = "Actual",
                     ax=None, fig_kind: str = "square", **kwargs):
    """分类混淆矩阵；normalize=True 时按真值行归一化为占比。"""
    cfg = style.ensure()
    yt, yp = utils.to_array(y_true), utils.to_array(y_pred)
    labs = list(labels) if labels is not None else sorted(set(yt) | set(yp))
    index = {v: i for i, v in enumerate(labs)}
    mat = np.zeros((len(labs), len(labs)), dtype=float)
    for a, b in zip(yt, yp):
        mat[index[a], index[b]] += 1
    if normalize:
        row = mat.sum(axis=1, keepdims=True)
        mat = np.divide(mat, row, out=np.zeros_like(mat), where=row != 0)
    fig, ax, created = resolve_axes(ax, fig_kind)
    im = ax.imshow(mat, cmap=cmap, aspect="auto", **kwargs)
    ax.set_xticks(range(len(labs)), [str(v) for v in labs])
    ax.set_yticks(range(len(labs)), [str(v) for v in labs])
    fmt = ".2f" if normalize else ".0f"
    if annotate:
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                ax.text(j, i, format(v, fmt), ha="center", va="center",
                        color="white" if v > mat.max() * 0.6 else "#1A1A1A",
                        fontsize=cfg.base_size - 1)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=cfg.base_size - 1)
    style.finalize(ax, title=title, xlabel=xlabel, ylabel=ylabel, legend=False)
    ax.grid(False)
    return fig, ax
