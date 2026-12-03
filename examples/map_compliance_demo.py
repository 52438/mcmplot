# -*- coding: utf-8 -*-
"""P5 演示：中国地图合规注记、底图风险提示与审查抓手。

产出（output/compliance/，不计入十二组示例 PNG 口径）：
    01_china_draft.png/pdf  带 TEST 审图号的草稿图，**不可用于发表**
    02_world_note.png/pdf   世界地图上的注记渲染（通用场景）

运行： python examples/map_compliance_demo.py

合规边界：随包 Natural Earth 边界只用于草稿；正式用图须从自然资源部
标准地图服务 http://bzdt.ch.mnr.gov.cn 下载标准底图并标注真实审图号。
本例的 GS(TEST)0001号 是测试占位，**不是**有效审图号。
"""
from __future__ import annotations

import os
import sys
import warnings

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from mcmplot import charts, style  # noqa: E402
from mcmplot.map_compliance import (MapCompliance, check_approval_no,  # noqa: E402
                                    warn_natural_earth_china)

OUT = os.path.join(ROOT, "output", "compliance")
DRAFT_NOTE = "草稿演示，非正式用图"


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    style.use("mcm")

    # 1. 中国：注记渲染 + 明确标注草稿。真实发表请换标准底图和真实审图号。
    cities = pd.DataFrame({
        "city": ["Beijing", "Shanghai", "Guangzhou", "Chengdu", "Wuhan",
                 "Nanjing", "Harbin", "Urumqi"],
        "lon": [116.407, 121.474, 113.264, 104.066, 114.305,
                118.797, 126.535, 87.617],
        "lat": [39.904, 31.230, 23.129, 30.573, 30.593,
                32.061, 45.803, 43.825],
        "index": [72, 85, 68, 63, 70, 79, 58, 52],
    })
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig, ax = charts.scatter_map(
            cities, "lon", "lat", value="index", colorbar=True,
            colorbar_label="Demonstration index", basemap_kind="provinces",
            country="China", title="China map with compliance note (DRAFT)",
            compliance=MapCompliance("GS(TEST)0001号", note=DRAFT_NOTE))
    print("底图风险提示 ->", caught[0].message if caught else "未触发")
    style.add_caption(fig, "DRAFT only — TEST approval number, not for publication.")
    paths = style.save(fig, "01_china_draft", outdir=OUT)
    print("  ->", ", ".join(os.path.basename(p) for p in paths))

    # 2. 世界：注记机制与区域无关，同样可挂
    world = pd.DataFrame({
        "country": ["United States of America", "China", "Brazil",
                    "Australia", "India", "Japan"],
        "score": [81, 76, 68, 79, 63, 75],
    })
    fig, ax = charts.choropleth_map(
        world, "country", "score", level="countries", focus=False,
        compliance=MapCompliance("GS(TEST)0002号", note=DRAFT_NOTE),
        title="World map with compliance note (DRAFT)")
    for spine in ax.spines.values():
        spine.set_visible(False)
    style.add_caption(fig, "DRAFT only — TEST approval number, not for publication.")
    paths = style.save(fig, "02_world_note", outdir=OUT)
    print("  ->", ", ".join(os.path.basename(p) for p in paths))

    # 3. 纯函数演示：不生成图，避免给整库图层级审查添无注记的假阳性
    try:
        check_approval_no("待填")
    except ValueError as exc:
        print("占位审图号被拒 ->", str(exc)[:72], "…")
    try:
        warn_natural_earth_china("China", strict=True)
    except RuntimeError as exc:
        print("strict 模式拦截 ->", str(exc)[:72], "…")
    print("figures ->", OUT)


if __name__ == "__main__":
    main()
