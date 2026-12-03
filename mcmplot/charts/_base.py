# -*- coding: utf-8 -*-
"""图型函数内部共用的轴解析工具（不属于对外 API）。"""
from __future__ import annotations

import numpy as np

from .. import style


def resolve_axes(ax=None, fig_kind: str = "full", nrows: int = 1, ncols: int = 1, **kwargs):
    """若未传入 ax 则按配置建图；返回 (fig, ax_or_axes, created)。

    ``kwargs`` 原样传给 ``plt.subplots``（sharex/sharey/squeeze/subplot_kw 等）。
    """
    style.ensure()
    if ax is not None:
        return ax.figure, ax, False
    fig, axes = style.figure(kind=fig_kind, nrows=nrows, ncols=ncols, **kwargs)
    return fig, axes, True


def flatten(axes) -> list:
    return list(np.asarray(axes, dtype=object).flat) if np.ndim(axes) else [axes]
