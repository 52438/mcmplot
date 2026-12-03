# -*- coding: utf-8 -*-
"""io.py —— 通用数据入口（从 plot_bank/data.py 泛化而来）。

核心原则（沿用 plot_bank 的红线）
----------------------------------
* **数值只读不改**：本模块只负责把数据读成 DataFrame/ndarray，
  不清洗、不筛选、不「美化」；图上画的必须与表格里算的同一份。
* **路径可覆盖**：数据目录由环境变量 ``MCM_DATA_DIR`` 指定，
  默认取当前工作目录下的 ``data/``；不硬编码任何绝对路径。
* **编码统一**：CSV 一律 ``utf-8-sig``，自动处理 BOM 与中文列名。

美赛场景中的典型用法
--------------------
    from mcmplot import io
    df = io.csv("medals_2028.csv")                    # 读 data/ 下的产物
    figs = io.bundle("out/sensitivity_*.csv")         # 批量读成 {stem: DataFrame}
    io.list_inputs()                                  # 列出可用数据文件

与 plot_bank 的分工：本模块**不绑定任何研究线**（不读 RUSLE 主链 .mat、
不依赖 AI方法接入）；需要那类专用取数时仍用 plotlib.data。
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

__all__ = ["DATA_DIR", "csv", "read_any", "list_inputs", "bundle", "require_columns"]

ENV_VAR = "MCM_DATA_DIR"
DATA_DIR = os.environ.get(ENV_VAR, os.path.join(os.getcwd(), "data"))


def _resolve(name: str, root: Optional[str] = None) -> str:
    if os.path.isabs(name):
        return name
    return os.path.join(root or DATA_DIR, name)


def csv(name: str, root: Optional[str] = None) -> pd.DataFrame:
    """读 CSV（utf-8-sig 兼容 BOM 与中文列名）；找不到时给出可操作的报错。"""
    path = _resolve(name, root)
    if not os.path.exists(path):
        raise FileNotFoundError(
            "找不到数据文件：%s\n  数据目录：%s\n  可用环境变量 %s 覆盖"
            % (path, root or DATA_DIR, ENV_VAR))
    return pd.read_csv(path, encoding="utf-8-sig")


def read_any(path: str) -> Any:
    """按扩展名分派读取：csv / json / npy / npz / xlsx / txt。"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")
    if ext == ".json":
        with open(path, "r", encoding="utf-8-sig") as fh:
            return json.load(fh)
    if ext == ".npy":
        return np.load(path, allow_pickle=False)
    if ext == ".npz":
        return dict(np.load(path, allow_pickle=False))
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if ext in (".txt", ".tsv"):
        return pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    raise ValueError("不支持的扩展名 %r：%s" % (ext, path))


def list_inputs(root: Optional[str] = None,
                exts: tuple = (".csv", ".json", ".npy", ".npz", ".xlsx", ".txt")) -> List[str]:
    """列出数据目录下可用文件（相对路径，已排序）。目录不存在时返回空列表。"""
    base = root or DATA_DIR
    if not os.path.isdir(base):
        return []
    out = []
    for dirpath, _, files in os.walk(base):
        for f in files:
            if f.lower().endswith(exts):
                out.append(os.path.relpath(os.path.join(dirpath, f), base).replace("\\", "/"))
    return sorted(out)


def bundle(pattern: str, root: Optional[str] = None) -> Dict[str, Any]:
    """按 glob 批量读取，返回 ``{文件名(无扩展): 数据}``。

    pattern 可含通配符，如 ``out/sensitivity_*.csv``。
    """
    base = root or DATA_DIR
    paths = sorted(__import__("glob").glob(os.path.join(base, pattern)))
    if not paths:
        raise FileNotFoundError("模式 %r 在 %s 下没有匹配文件" % (pattern, base))
    return {os.path.splitext(os.path.basename(p))[0]: read_any(p) for p in paths}


def require_columns(df: pd.DataFrame, columns: List[str]) -> None:
    """校验必需列；缺列时列出可用列，便于快速定位表头不一致。"""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError("数据缺少列 %s；当前列：%s" % (missing, list(df.columns)))
