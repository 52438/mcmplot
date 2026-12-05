# -*- coding: utf-8 -*-
"""列角色修正：补上推荐器对"年份/月份"这类列的识别盲区。

背景
----
库里的 ``profile_frame`` 只把**紧凑日期格式**（如 20200101）与真正的
datetime 列认作时间轴；``year=2020`` 这种**年份整数**会被当成普通数值列，
于是推荐器把 ``year`` 选成了 y 轴指标（画出一根"年销量"的柱子），
而不是时间轴。这不是 Web 层引入的问题，而是库层面的既有盲区。

为什么在 Web 层补
----------------
``profile_frame`` 是全库共用的画像函数，直接改它会影响既有推荐结果与
数十条契约测试。本模块提供**显式、可撤销**的修正层：
用户在前端声明"year 是时间轴"，服务端据此重算画像再推荐。
不改库默认行为，但把选择权交回用户。

支持的修正
----------
* ``datetime``：把整数年/月份列转成 datetime 后重算画像
* ``numeric``：把被误判为类别的列强制当数值
* ``categorical``：把被误判为数值的列强制当类别
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["RoleOverride", "detect_ordinal_time", "apply_overrides"]

# 列名里出现这些词，多半是时间轴（年份/月份/季度/周次）
_TIME_NAME_RE = re.compile(
    r"(^|_)(year|yr|年份|年度|month|mon|月份|月度|quarter|qtr|季度|"
    r"week|wk|周次|date|day|日|时间|time)(_|$)", re.IGNORECASE)

# 常见的"年份 + 连续"列组合
_YEAR_COLS = ("year", "yr", "年份", "年度")
_MONTH_COLS = ("month", "mon", "月份", "月")


class RoleOverride:
    """一次列角色修正。"""

    def __init__(self, column: str, role: str):
        self.column = column
        self.role = role

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return "RoleOverride(%r, %r)" % (self.column, self.role)


def _norm(name: str) -> str:
    return str(name).strip().lower()


def detect_ordinal_time(columns: List[str], frame: Any) -> List[Dict[str, Any]]:
    """找出可能是时间轴、但被当成数值列的列。

    只在"列名像时间 + 取值是连续整数"时才提示，避免把"销售额 2020"
    这种真数值误判成时间。
    """
    import pandas as pd

    out: List[Dict[str, Any]] = []
    for col in columns:
        key = _norm(col)
        if not _TIME_NAME_RE.search(key):
            continue
        series = frame[col]
        if not pd.api.types.is_numeric_dtype(series):
            continue
        vals = pd.to_numeric(series, errors="coerce").dropna()
        if vals.empty:
            continue
        uniq = sorted(vals.unique())
        # 年份：取值像 1990..2100 的整数，且是整数
        if any(k in key for k in _YEAR_COLS):
            if all(float(v).is_integer() for v in uniq) and \
                    1900 <= min(uniq) <= 2100 and max(uniq) <= 2100:
                out.append({"column": col, "suggested_role": "datetime",
                            "kind": "year",
                            "values": [int(v) for v in uniq[:6]]})
            continue
        if any(k in key for k in _MONTH_COLS):
            if all(float(v).is_integer() for v in uniq) and \
                    1 <= min(uniq) <= 12 and max(uniq) <= 12:
                out.append({"column": col, "suggested_role": "datetime",
                            "kind": "month",
                            "values": [int(v) for v in uniq[:6]]})
            continue
    return out


def _to_datetime(series: Any, kind: str) -> Any:
    """把年份/月份整数列转成 datetime 序列。"""
    import pandas as pd

    if kind == "year":
        return pd.to_datetime(series.astype(int).astype(str), format="%Y")
    if kind == "month":
        # 只有月份没有年份时，用 2000 年 1 月作为基准
        return pd.to_datetime({"year": 2000, "month": series.astype(int),
                               "day": 1})
    return series


def apply_overrides(frame: Any,
                    overrides: Optional[Dict[str, str]]) -> Tuple[Any, Dict[str, Any]]:
    """按用户声明修正列角色，返回 (新表, 修正说明)。

    ``overrides`` 形如 ``{"year": "datetime", "region": "categorical"}``。
    只接受三类角色；列名必须真实存在。
    """
    import pandas as pd

    notes: Dict[str, Any] = {}
    if not overrides:
        return frame, notes

    df = frame.copy()
    valid = set(df.columns)
    for col, role in overrides.items():
        if col not in valid:
            raise ValueError("列 %r 不在数据表中；现有列：%s"
                             % (col, "、".join(sorted(valid))))
        role = str(role).strip().lower()
        if role not in ("datetime", "numeric", "categorical"):
            raise ValueError(
                "列角色只能是 datetime / numeric / categorical，当前为 %r" % role)
        series = df[col]
        if role == "datetime":
            key = _norm(col)
            kind = "year" if any(k in key for k in _YEAR_COLS) else \
                ("month" if any(k in key for k in _MONTH_COLS) else None)
            if kind is None:
                # 不是年份/月份列：尝试按 datetime 解析，失败则明确报错
                try:
                    converted = pd.to_datetime(series, errors="raise")
                except Exception:
                    raise ValueError(
                        "列 %r 无法解析为时间；请确认取值是否为日期格式" % col)
            else:
                converted = _to_datetime(series, kind)
            df[col] = converted
            notes[col] = "已按 %s 解析为时间轴" % kind
        elif role == "numeric":
            converted = pd.to_numeric(series, errors="coerce")
            if converted.notna().sum() == 0:
                raise ValueError("列 %r 无法转成数值（全部无法解析）" % col)
            df[col] = converted
            notes[col] = "已按数值处理"
        else:  # categorical
            df[col] = series.astype(str)
            notes[col] = "已按类别处理"
    return df, notes
