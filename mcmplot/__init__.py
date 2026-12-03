# -*- coding: utf-8 -*-
"""mcmplot —— 面向美赛编程手的通用论文级绘图库。

快速开始
--------
    from mcmplot import style, charts, workflows
    style.use("mcm")                       # 一次设定，全篇统一
    fig, ax = charts.ranking_bar(df, "Country", "Medals")
    style.add_caption(fig, "Top-10 countries by predicted medals", 1)
    style.save(fig, "fig01_ranking", outdir="output")

约定
----
* 所有图型函数输入 DataFrame（长表优先），输出 ``(fig, ax)``，不写文件。
* 只有 ``style.save()`` 落盘：PDF + 600 dpi PNG，返回路径列表。
"""
from . import charts, config, io, style, utils, workflows
from .config import StyleConfig, available_presets, from_name, load
from .workflows import mindmap, workflow_diagram

__version__ = "0.1.0"

__all__ = [
    "style", "config", "utils", "io", "charts", "workflows",
    "StyleConfig", "from_name", "load", "available_presets",
    "workflow_diagram", "mindmap",
]
