# -*- coding: utf-8 -*-
"""离线底图 / CRS 投影 / choropleth 三图示例。

数值均为固定写死的演示值，不代表真实监测或统计结果；城市坐标仅作定位。
输出：output/spatial/01_china_scatter.png、02_us_choropleth.png、
03_world_robinson.png 及同名 PDF。运行时不下载任何数据。
"""
from __future__ import annotations

import glob
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from mcmplot import charts, style            # noqa: E402
from mcmplot.map_compliance import MapCompliance  # noqa: E402

OUT = os.path.join(ROOT, "output", "spatial")
CAPTION = "Synthetic demonstration values; Natural Earth 50m boundaries (public domain)."


def china_scatter() -> None:
    cities = [
        ("Beijing", 116.407, 39.904), ("Shanghai", 121.474, 31.230),
        ("Guangzhou", 113.264, 23.129), ("Shenzhen", 114.058, 22.543),
        ("Chengdu", 104.066, 30.573), ("Chongqing", 106.551, 29.563),
        ("Xi'an", 108.940, 34.341), ("Wuhan", 114.305, 30.593),
        ("Nanjing", 118.797, 32.061), ("Hangzhou", 120.155, 30.274),
        ("Harbin", 126.535, 45.803), ("Urumqi", 87.617, 43.825),
    ]
    df = pd.DataFrame(cities, columns=["city", "lon", "lat"])
    df["index"] = [72, 85, 68, 77, 63, 61, 66, 70, 79, 81, 58, 52]
    fig, ax = charts.scatter_map(
        df, "lon", "lat", value="index", colorbar=True,
        colorbar_label="Demonstration index", basemap_kind="provinces",
        country="China", title="City-level monitoring stations (synthetic)",
        compliance=MapCompliance("GS(TEST)0001号", note="草稿演示，非正式用图"))
    style.add_caption(
        fig, CAPTION + " China panel: DRAFT with a TEST approval number; not for publication.")
    style.save(fig, "01_china_scatter", outdir=OUT)


def us_choropleth() -> None:
    df = pd.DataFrame({
        "state": ["California", "Texas", "Florida", "New York", "Washington",
                  "Colorado", "Illinois", "Georgia", "Arizona", "Minnesota"],
        "score": [82, 74, 69, 78, 86, 73, 71, 67, 65, 80],
    })
    fig, ax = charts.choropleth_map(
        df, "state", "score", level="provinces", country="USA",
        crs="ESRI:102003", cmap="YlGnBu", colorbar_label="Scenario score",
        title="State scenario scores (synthetic; Albers equal-area)")
    style.add_caption(fig, CAPTION + " Projection: ESRI:102003.")
    style.save(fig, "02_us_choropleth", outdir=OUT)


def world_robinson() -> None:
    df = pd.DataFrame({
        "country": ["United States of America", "China", "Brazil", "Australia",
                    "Canada", "India", "Russia", "Germany", "France",
                    "United Kingdom", "Japan", "South Africa", "Egypt",
                    "Argentina", "Indonesia"],
        "score": [81, 76, 68, 79, 84, 63, 58, 82, 77, 80, 75, 61, 57, 66, 64],
    })
    fig, ax = charts.choropleth_map(
        df, "country", "score", level="countries", crs="ESRI:54030",
        cmap="YlOrRd", focus=False, colorbar_label="Scenario score",
        title="Global scenario scores (synthetic; Robinson projection)")
    # 世界地图不需要巨大的投影坐标刻度；投影本身由 CRS 保证，不靠手工压坐标。
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for spine in ax.spines.values():
        spine.set_visible(False)
    style.add_caption(fig, CAPTION + " Projection: ESRI:54030 (Robinson).")
    style.save(fig, "03_world_robinson", outdir=OUT)


def main() -> None:
    style.use("mcm")
    os.makedirs(OUT, exist_ok=True)
    for pat in ("*.png", "*.pdf"):
        for path in glob.glob(os.path.join(OUT, pat)):
            try:
                os.remove(path)
            except OSError:
                pass
    china_scatter()
    us_choropleth()
    world_robinson()
    print("figures ->", OUT)


if __name__ == "__main__":
    main()
