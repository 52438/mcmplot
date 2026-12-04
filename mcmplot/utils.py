# -*- coding: utf-8 -*-
"""utils.py —— 输入归一化与通用绘制小工具（图型函数共用）。

输入约定
--------
1. 所有图型接受 ``pandas.DataFrame``（长表优先）、``dict[str, array]`` 或二维数组。
2. ``x``/``y``/``hue`` 传列名；宽表用 ``wide_to_long()`` 先转长表。
3. 函数不修改传入数据（只读副本），不写文件。
"""
from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import style

__all__ = [
    "frame", "require_columns", "as_long", "wide_to_long", "normalize_minmax",
    "annotate_values", "order_by", "auto_palette", "to_array",
]


def frame(data: Any) -> pd.DataFrame:
    """DataFrame / dict / ndarray → DataFrame（不修改原对象）。

    统一脏数据口径：空表直接拒绝（画不出任何东西，静默返回空图更糟）；
    数值列里的 ±inf 一律当缺失（NaN），交给各图型的 dropna 处理。
    """
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    elif isinstance(data, dict):
        df = pd.DataFrame(data)
    else:
        arr = np.asarray(data)
        if arr.ndim == 1:
            df = pd.DataFrame({"value": arr})
        else:
            df = pd.DataFrame(arr, columns=["c%d" % i for i in range(arr.shape[1])])
    if df.empty:
        raise ValueError("输入数据为空：至少需要一行有效记录")
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].replace([np.inf, -np.inf], np.nan)
    return df


def require_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError("缺少列：%s；可用列为：%s"
                         % ("、".join(str(m) for m in missing),
                            "、".join(str(c) for c in df.columns)))


def as_long(data: Any, x: str, y: str, hue: Optional[str] = None,
            extra: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """按指定列名返回干净长表：去掉缺项、数值列强制 numeric。

    ``extra``：额外保留的列（如误差棒列 ``sd``）。此前这些列会被
    静默丢弃，导致 ``error="SD"`` 这类用法拿不到误差棒。
    """
    df = frame(data)
    cols = [x, y] + ([hue] if hue else []) + list(extra or [])
    require_columns(df, cols)
    out = df.loc[:, cols].dropna(subset=[x, y]).copy()
    out[y] = pd.to_numeric(out[y], errors="coerce")
    out = out.dropna(subset=[y]).reset_index(drop=True)
    return out


def wide_to_long(data: Any, index: str, value_name: str = "value",
                 var_name: str = "series") -> pd.DataFrame:
    """宽表（一列索引 + 多列系列）→ 长表。"""
    df = frame(data)
    require_columns(df, [index])
    return df.melt(id_vars=index, var_name=var_name, value_name=value_name).dropna()

def to_array(values: Any) -> np.ndarray:
    if isinstance(values, pd.Series):
        values = values.to_numpy()
    a = np.asarray(values, dtype=float).ravel()
    return a[np.isfinite(a)]


def normalize_minmax(values: Any, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    a = np.asarray(values, dtype=float)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        return a
    mn, mx = finite.min(), finite.max()
    if np.isclose(mx, mn):
        return np.full_like(a, (lo + hi) / 2.0, dtype=float)
    return lo + (a - mn) / (mx - mn) * (hi - lo)


def order_by(df: pd.DataFrame, column: str, ascending: bool = False,
             limit: Optional[int] = None) -> pd.DataFrame:
    out = df.sort_values(column, ascending=ascending)
    return out.head(limit) if limit else out


def auto_palette(n: int) -> List[str]:
    return style.current().palette(n)


def _auto_fmt(values) -> str:
    """整数量不写小数位：奖牌数 139 不该印成 139.00。"""
    a = np.asarray(values, dtype=float).ravel()
    a = a[np.isfinite(a)]
    if a.size and np.allclose(a, np.round(a)):
        return ".0f"
    return ".2f"


def annotate_values(ax, bars, fmt: str = ".2f", offset: float = 0.0,
                    fontsize: Optional[float] = None, color: str = "#222222",
                    rotation: float = 0, errors=None,
                    horizontal: Optional[bool] = None):
    """在柱顶/柱侧标注数值；水平柱自动识别。

    ``horizontal``：显式声明条方向。条形图的"厚度"默认是 0.8，
    当概率/百分比数值小于 0.8 时，靠 ``width >= height`` 猜方向会把
    水平条误判成竖直条（实测排名图把 44% 全标成 80%）。调用方知道
    方向时必须显式传入。

    ``errors``：与 ``bars`` 同序的误差幅度。**给了误差棒就必须传**，
    否则标注落在柱端而误差棒继续外伸，端帽横线会从数字中间穿过
    （2026-12-02 实测：排名图 8 条里 6 条被穿）。

    ``fmt="auto"``：全为整数时用 ``.0f``，否则 ``.2f``。
    """
    cfg = style.current()
    fs = fontsize or cfg.base_size - 0.5
    if fmt == "auto":
        def _val(b):
            if horizontal is True:
                return b.get_width()
            if horizontal is False:
                return b.get_height()
            return b.get_width() if abs(b.get_width()) >= abs(b.get_height()) else b.get_height()
        fmt = _auto_fmt([_val(b) for b in bars])
    err = None
    if errors is not None:
        err = np.asarray(errors, dtype=float).ravel()
        if err.size != len(list(bars)):
            err = None
    for i, b in enumerate(bars):
        h = b.get_height()
        w = b.get_width()
        e = float(err[i]) if err is not None and np.isfinite(err[i]) else 0.0
        if horizontal is True:
            is_h = True
        elif horizontal is False:
            is_h = False
        else:
            is_h = abs(w) >= abs(h) and abs(w) > 0
        if is_h:
            x, y = (w + e + offset if w >= 0 else w - e - offset), b.get_y() + b.get_height() / 2
            ha = "left" if w >= 0 else "right"
            ax.annotate(format(w, fmt), (x, y), xytext=(3 if w >= 0 else -3, 0),
                        textcoords="offset points", ha=ha, va="center",
                        fontsize=fs, color=color, rotation=rotation)
        else:
            x, y = b.get_x() + b.get_width() / 2, (h + e + offset if h >= 0 else h - e - offset)
            va = "bottom" if h >= 0 else "top"
            ax.annotate(format(h, fmt), (x, y), xytext=(0, 3 if h >= 0 else -3),
                        textcoords="offset points", ha="center", va=va,
                        fontsize=fs, color=color, rotation=rotation)
    return ax
