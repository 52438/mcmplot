# -*- coding: utf-8 -*-
"""config.py —— 样式配置的单一事实源（可序列化、可复用）。

设计约定
--------
* 所有样式参数集中在一个 ``StyleConfig`` 数据类中；改配置不改图型代码。
* 配置可 ``to_dict()/save()`` 成 JSON，队友之间直接传模板即可统一全篇图风。
* ``from_name()`` 提供 4 套预设：mcm（默认）/ gray / warm / presentation。

依据（2024–2025 O 奖论文实测 + 公开评委经验）
----------------------------------------------
* 刻度/正文 10 pt Times New Roman；坐标轴线宽 1.2 pt；图例无边框、置右上。
* 分类色要求相邻色差明显、禁用红绿直接对比；热力图用单色渐变 + 色条 + 数值标注。
* 输出矢量 PDF + 600 dpi PNG；文件名英文。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

__all__ = ["StyleConfig", "from_name", "load", "available_presets"]

# ---------------------------------------------------------------- 色板
# 分类色：深蓝起手（O 奖排序柱最常用），相邻色相/明度差足够大，避开红绿对撞
MCM_CATEGORICAL: List[str] = [
    "#2B5C8A",  # deep blue
    "#E08A3C",  # amber
    "#3F9A8B",  # teal
    "#8C6BB1",  # purple
    "#D4B23C",  # gold
    "#6E7B8B",  # slate
    "#B56576",  # rose
    "#7A9E5F",  # olive
]
# 色盲安全（Okabe-Ito），需要打印/投影时优先
OKABE: List[str] = [
    "#E69F00", "#56B4E9", "#009E73", "#F0E442",
    "#0072B2", "#D55E00", "#CC79A7", "#666666",
]
# 灰度安全
GRAY: List[str] = ["#1A1A1A", "#5B5B5B", "#8E8E8E", "#BDBDBD", "#E3E3E3", "#FFFFFF"]
# 流程图便签色（2025 C 题 O 奖 Figure 1 实测：薄荷绿 / 蜜桃橙 / 天蓝 / 粉）
PASTEL: List[str] = ["#CFF0E9", "#FEEBD0", "#DCEBFA", "#FADCE5", "#EDE4F7", "#E8F2D8"]

# 语义色：正负/优劣不使用红绿，统一用蓝 vs 橙
SEMANTIC: Dict[str, str] = {
    "positive": "#2B5C8A",
    "negative": "#E08A3C",
    "baseline": "#6E7B8B",
    "highlight": "#C0504D",
}


@dataclass
class StyleConfig:
    """一篇论文/一套图的完整样式配置。"""

    name: str = "mcm"
    # 字体与字号
    font: str = "Times New Roman"
    cn_font: Optional[str] = "SimSun"
    base_size: float = 10.0          # 刻度标签
    label_size: float = 10.5         # 坐标轴标题
    title_size: float = 11.0         # 子图标题
    legend_size: float = 9.0
    caption_size: float = 9.0
    # 线框与网格
    axes_linewidth: float = 1.2
    line_width: float = 1.6
    marker_size: float = 4.0
    grid: bool = True
    grid_axis: str = "y"             # x | y | both | none
    grid_alpha: float = 0.25
    spines_top: bool = False
    spines_right: bool = False
    legend_frame: bool = False
    legend_loc: str = "best"
    # 图幅（英寸），MCM LaTeX 正文宽约 6.5 in = 16.5 cm
    sizes: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "column": (3.15, 2.55),      # 半栏 8.0 × 6.5 cm
        "full": (6.50, 3.55),        # 通栏 16.5 × 9.0 cm
        "square": (3.55, 3.55),
        "tall": (6.50, 5.50),
    })
    # 配色
    categorical: List[str] = field(default_factory=lambda: list(MCM_CATEGORICAL))
    semantic: Dict[str, str] = field(default_factory=lambda: dict(SEMANTIC))
    pastel: List[str] = field(default_factory=lambda: list(PASTEL))
    sequential: str = "YlOrRd"       # 单色渐变：AIC / 参数扫描热力图
    diverging: str = "RdBu_r"        # 相关矩阵：色盲安全；论文风格可用 RdYlGn
    heatmap_fmt: str = ".2f"         # 热力图标注精度（O 奖论文常见 6 位小数，本库收敛到 2 位）
    # 输出
    dpi: int = 600
    pdf_fonttype: int = 42           # TrueType 嵌入，避免 Type3 发虚
    formats: Tuple[str, ...] = ("pdf", "png")
    close_on_save: bool = True
    # 图注
    caption_prefix: str = "Figure"
    panel_labels: bool = True

    def palette(self, n: Optional[int] = None) -> List[str]:
        """取分类色；n 大于内置色数时循环复用。"""
        p = list(self.categorical)
        if n is None:
            return p
        if not p:
            return ["#000000"] * n
        return [p[i % len(p)] for i in range(n)]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["sizes"] = {k: list(v) for k, v in self.sizes.items()}
        d["formats"] = list(self.formats)
        return d

    def save(self, path: str) -> str:
        path = os.path.abspath(path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)
        return path


def _coerce(d: dict) -> StyleConfig:
    d = dict(d)
    d["sizes"] = {k: tuple(v) for k, v in d.get("sizes", {}).items()} or StyleConfig().sizes
    if "formats" in d:
        d["formats"] = tuple(d["formats"])
    known = set(StyleConfig().__dataclass_fields__)
    return StyleConfig(**{k: v for k, v in d.items() if k in known})


def load(path: str) -> StyleConfig:
    """从 JSON 模板读取配置。"""
    with open(path, "r", encoding="utf-8") as fh:
        return _coerce(json.load(fh))


def from_name(name: str = "mcm") -> StyleConfig:
    """mcm | gray | warm | presentation | okabe"""
    cfg = StyleConfig(name=name)
    if name in ("gray", "grayscale"):
        cfg.categorical = list(GRAY[:5])
        cfg.sequential = "Greys"
        cfg.diverging = "Greys_r"
        cfg.name = "gray"
    elif name == "warm":
        cfg.categorical = ["#8C3B2E", "#D98E32", "#E6C35B", "#7A6F5C", "#4F6D7A"]
        cfg.sequential = "YlOrRd"
        cfg.diverging = "RdYlGn"
        cfg.name = "warm"
    elif name == "presentation":
        cfg.base_size, cfg.label_size, cfg.title_size = 13.0, 14.0, 15.0
        cfg.legend_size, cfg.caption_size = 12.0, 11.0
        cfg.line_width = 2.2
        cfg.sizes = {
            "column": (5.0, 3.8), "full": (11.0, 6.2),
            "square": (5.5, 5.5), "tall": (9.0, 7.0),
        }
        cfg.name = "presentation"
    elif name == "okabe":
        cfg.categorical = list(OKABE)
        cfg.name = "okabe"
    return cfg


def available_presets() -> List[str]:
    return ["mcm", "gray", "warm", "presentation", "okabe"]
