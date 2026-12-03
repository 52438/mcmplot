# -*- coding: utf-8 -*-
"""地理后端契约测试。可直接 python tests/test_spatial_geo.py，也可被 pytest 收集。"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mcmplot import charts, style                 # noqa: E402
from mcmplot.charts import _geo                    # noqa: E402
from mcmplot.resources import resource_path        # noqa: E402


def test_offline_geo_resources():
    package_geo = Path(_geo.__file__).resolve().parents[1] / "templates" / "geo"
    for filename in _geo.GEO_FILES.values():
        path = resource_path(filename)
        assert path and os.path.exists(path), filename
        # 不能只靠项目根 templates/ 兜底，否则源码测试全绿、wheel 却漏资源。
        assert (package_geo / os.path.basename(filename)).is_file(), filename
    countries = _geo.load_boundaries("countries")
    assert len(countries) > 200
    assert countries.crs.to_epsg() == 4326
    china = _geo.load_boundaries("provinces", country="China")
    assert len(china) >= 31


def test_scatter_projection_and_basemap():
    style.use("mcm")
    df = pd.DataFrame({"lon": [0.0, 1.0], "lat": [0.0, 0.0], "v": [1.0, 2.0]})
    fig, ax = charts.scatter_map(df, "lon", "lat", value="v", crs="EPSG:3857")
    offsets = np.asarray(ax.collections[-1].get_offsets(), dtype=float)
    assert abs(offsets[0, 0]) < 1e-6 and abs(offsets[0, 1]) < 1e-6
    # Web Mercator 的 1° 经度应为 111319.49 m；能抓住经纬度顺序传反。
    assert abs(offsets[1, 0] - 111319.49079327357) < 0.01
    assert abs(offsets[1, 1]) < 0.01
    assert len(ax.collections) >= 2  # 底图 + 散点
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_choropleth_matching_and_unmatched_warning():
    style.use("mcm")
    df = pd.DataFrame({"state": ["California", "Texas", "NotAProvince"],
                       "score": [1.0, 2.0, 3.0]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig, ax = charts.choropleth_map(df, "state", "score",
                                       level="provinces", country="USA")
    assert any("NotAProvince" in str(w.message) for w in caught)
    # 第一层是美国州界，第二层只含 California/Texas 两个匹配区域。
    assert len(ax.collections[1].get_facecolors()) == 2
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_choropleth_rejects_total_mismatch():
    style.use("mcm")
    df = pd.DataFrame({"state": ["NotAProvince"], "score": [1.0]})
    try:
        charts.choropleth_map(df, "state", "score",
                             level="provinces", country="USA")
    except ValueError as exc:
        assert "没有任何区域名匹配" in str(exc)
    else:
        raise AssertionError("全部区域名失配时必须报错，不能画出假装成功的图")


def test_choropleth_recommendation_is_semantic():
    style.use("mcm")
    df = pd.DataFrame({"state": ["California", "Texas", "New York"],
                       "score": [1.25, 2.5, 4.75]})
    recs = charts.recommend(df, intent="geography", top=5)
    hit = next(r for r in recs if r.name == "choropleth_map")
    fig, ax = hit.call()
    assert len(ax.collections) >= 2
    import matplotlib.pyplot as plt
    plt.close(fig)
    plain = pd.DataFrame({"method": ["A", "B"], "score": [1.0, 2.0]})
    assert all(r.name != "choropleth_map"
               for r in charts.recommend(plain, intent="geography", top=5))


def main() -> None:
    tests = [test_offline_geo_resources, test_scatter_projection_and_basemap,
             test_choropleth_matching_and_unmatched_warning,
             test_choropleth_rejects_total_mismatch,
             test_choropleth_recommendation_is_semantic]
    for fn in tests:
        fn()
        print(fn.__name__, "OK")
    print("spatial geo tests passed")


if __name__ == "__main__":
    main()
