# -*- coding: utf-8 -*-
"""resources.py —— 随包分发的模板与模型资源定位。

背景
----
样式 JSON 与蒸馏模型放在 ``templates/``。源码运行时它在项目根，
pip 安装后它作为包数据位于 ``mcmplot/templates/``。本模块统一两种情形，
调用方只给文件名，不必关心安装方式。

查找顺序：包内 templates/ → 项目根 templates/ → 调用方给的原始路径。
找不到返回 None，由调用方决定是报错还是回退，不做静默猜值。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

__all__ = ["resource_path", "resource_names"]


def resource_path(name: str) -> Optional[str]:
    """把资源名（可带目录）解析成绝对路径；找不到返回 None。"""
    if not name:
        return None
    base = os.path.basename(str(name))
    here = Path(__file__).resolve().parent
    for candidate in (here / "templates" / base,
                      here.parent / "templates" / base,
                      here / "templates" / "geo" / base,
                      here.parent / "templates" / "geo" / base):
        if candidate.exists():
            return str(candidate)
    if os.path.exists(name):
        return os.path.abspath(name)
    return None


def resource_names() -> list:
    """列出当前可解析的所有资源文件名。"""
    found: set = set()
    here = Path(__file__).resolve().parent
    for d in (here / "templates", here.parent / "templates",
              here / "templates" / "geo", here.parent / "templates" / "geo"):
        if d.is_dir():
            found.update(p.name for p in d.iterdir() if p.is_file())
    return sorted(found)
