# -*- coding: utf-8 -*-
"""P5 中国地图合规契约测试。

关注三件事：
1. **不编造审图号**——占位符一律拒绝，且不校验未核实的格式；
2. **注记真的落盘**——登记进 tight bbox，字号不低于审查阈值；
3. **审查器抓得住**——中国地图无注记报 warn，有注记归零。
"""
from __future__ import annotations

import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mcmplot import charts, style
from mcmplot.map_compliance import (MapCompliance, add_map_compliance, check_approval_no,
                                    current, is_china, set_default,
                                    warn_natural_earth_china)
from mcmplot.tools.figure_audit import audit_figure

style.use("mcm")
APPROVAL = "GS(TEST)0001号"   # 测试专用，不是真实审图号


def test_placeholder_approval_numbers_rejected():
    for bad in (None, "", "待填", "todo", "xxx", "  "):
        try:
            check_approval_no(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"占位符 {bad!r} 必须被拒绝")
    assert check_approval_no(APPROVAL) == APPROVAL
    try:
        MapCompliance("待确认")
    except ValueError:
        pass
    else:
        raise AssertionError("MapCompliance 构造时必须拒绝占位审图号")


def test_compliance_text_and_edited_flag():
    comp = MapCompliance(APPROVAL, note="草稿演示，非正式用图")
    assert "审图号：" + APPROVAL in comp.text
    assert "自然资源部标准地图服务" in comp.text
    assert "草稿演示" in comp.text
    assert "重新送审" not in comp.text
    assert "重新送审" in MapCompliance(APPROVAL, edited=True).text


def test_note_registered_for_tight_bbox_and_font_floor():
    fig, ax = plt.subplots()
    add_map_compliance(ax, APPROVAL)
    note = ax._mcm_compliance_note
    assert note in fig._mcm_extra
    assert note.get_fontsize() >= 8.0
    assert APPROVAL in note.get_text()
    assert getattr(note, "_mcm_label_on_data", False)
    plt.close(fig)


def test_global_default_and_true_shortcut():
    set_default(MapCompliance(APPROVAL))
    assert current() is not None
    fig, ax = plt.subplots()
    add_map_compliance(ax, True)
    assert APPROVAL in ax._mcm_compliance_note.get_text()
    plt.close(fig)
    set_default(None)
    fig, ax = plt.subplots()
    try:
        add_map_compliance(ax, True)
    except ValueError:
        pass
    else:
        raise AssertionError("无全局默认时 True 必须报错")
    plt.close(fig)


def test_china_recognition_and_custom_basemap_skips_warning():
    assert is_china("China") and is_china("中国") and is_china("CHN")
    assert not is_china("USA") and not is_china("")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert warn_natural_earth_china("China", None)
    assert caught and "标准地图服务" in str(caught[0].message)
    assert not warn_natural_earth_china("中国", "/tmp/custom-china.geojson")
    assert not warn_natural_earth_china("USA")
    try:
        warn_natural_earth_china("China", None, strict=True)
    except RuntimeError as exc:
        assert "bzdt.ch.mnr.gov.cn" in str(exc)
    else:
        raise AssertionError("strict 模式必须抛错")


def test_scatter_map_warns_for_bundled_china_boundaries():
    df = pd.DataFrame({"lon": [116.4, 121.5], "lat": [39.9, 31.2], "v": [1, 2]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig, ax = charts.scatter_map(df, "lon", "lat", value="v",
                                     country="China", basemap_kind="provinces")
    assert any("标准地图服务" in str(w.message) for w in caught)
    assert getattr(ax, "_mcm_is_china_map", False)
    plt.close(fig)


def test_audit_catches_china_map_without_note():
    df = pd.DataFrame({"lon": [116.4, 121.5], "lat": [39.9, 31.2], "v": [1, 2]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bare, ax_bare = charts.scatter_map(df, "lon", "lat", value="v",
                                           country="China",
                                           basemap_kind="provinces")
    rep = audit_figure(bare, "china-bare")
    assert any(f.level == "warn" and f.check == "compliance"
               for f in rep.findings), rep.findings
    plt.close(bare)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        noted, ax_noted = charts.scatter_map(
            df, "lon", "lat", value="v", country="China",
            basemap_kind="provinces",
            compliance=MapCompliance(APPROVAL, note="草稿演示，非正式用图"))
    rep2 = audit_figure(noted, "china-noted")
    assert all(f.level not in ("error", "warn") for f in rep2.findings), rep2.findings
    plt.close(noted)


def test_non_china_map_also_accepts_note():
    df = pd.DataFrame({"state": ["California", "Texas"], "score": [1.0, 2.0]})
    fig, ax = charts.choropleth_map(df, "state", "score", level="provinces",
                                    country="USA", compliance=APPROVAL)
    assert APPROVAL in ax._mcm_compliance_note.get_text()
    assert not getattr(ax, "_mcm_is_china_map", False)
    rep = audit_figure(fig, "usa-noted")
    assert all(f.level not in ("error", "warn") for f in rep.findings), rep.findings
    plt.close(fig)


def test_grid_field_accepts_note():
    import numpy as np
    lon = np.arange(110, 116, 1.0)
    lat = np.arange(30, 36, 1.0)
    val = np.arange(30.0, 36.0)[:, None] + np.arange(6.0)[None, :]
    fig, ax = charts.grid_field(lon, lat, val, compliance=APPROVAL)
    assert APPROVAL in ax._mcm_compliance_note.get_text()
    plt.close(fig)
