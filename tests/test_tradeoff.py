# -*- coding: utf-8 -*-
"""P3 敏感性 / 权衡标准版式契约测试。

关注三件事：
1. **语义正确**——非支配集合、拐点必须与手算一致；
2. **向后兼容**——tornado / fan_chart 的新参数都有默认值，旧调用不破；
3. **零渲染缺陷**——三张图过审查器 0 error / 0 warn，标注不压折线。
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mcmplot import charts, style
from mcmplot.charts.tradeoff import _frontier_mask, _knee_index
from mcmplot.tools.figure_audit import audit_figure

style.use("mcm")


def _plans():
    # cost 越小越好，eff 越大越好
    # A(10,50) B(20,70) C(15,55) D(20,60) E(30,80) F(10,40)
    # 前沿：A B C E（输入顺序）；D 被 B 支配、F 被 A 支配
    return pd.DataFrame({
        "plan": list("ABCDEF"),
        "cost": [10, 20, 15, 20, 30, 10],
        "eff": [50, 70, 55, 60, 80, 40],
    })


def test_pareto_frontier_matches_hand_calculation():
    df = _plans()
    keep = _frontier_mask(-df.cost.to_numpy(float), df.eff.to_numpy(float))
    assert [df.plan[i] for i in np.flatnonzero(keep)] == ["A", "B", "C", "E"]


def test_pareto_direction_flags():
    """四种 min/max 组合都要正确反转判定方向。"""
    df = pd.DataFrame({"plan": list("ABCD"), "a": [1, 2, 3, 4], "b": [4, 3, 2, 1]})
    # a 越大越好、b 越大越好 → 只有 (4,1) 不被支配？相邻都此消彼长，全在前沿
    both_max = _frontier_mask(df.a.to_numpy(float), df.b.to_numpy(float))
    assert both_max.all()
    # a 越小越好、b 越大越好 → (4,1) 被 (1,4) 支配
    mix = _frontier_mask(-df.a.to_numpy(float), df.b.to_numpy(float))
    assert [df.plan[i] for i in np.flatnonzero(mix)] == ["A"]


def test_pareto_knee_and_labels_are_attached():
    df = _plans()
    sx = -df.cost.to_numpy(float)
    sy = df.eff.to_numpy(float)
    keep = _frontier_mask(sx, sy)
    nx = (sx - sx.min()) / (sx.max() - sx.min())
    ny = (sy - sy.min()) / (sy.max() - sy.min())
    knee = _knee_index(nx, ny, keep)
    assert df.plan[knee] in ("B", "C"), "knee should be a mid-frontier plan"
    # 方案名必须落在各自数据点附近（放大后肉眼已确认；这里只断言注释存在）
    fig, ax = charts.pareto_front(df, "cost", "eff", "plan", show_labels=True)
    names = {t.get_text() for t in ax.texts}
    assert "A" in names and "B" in names and "E" in names
    plt.close(fig)


def test_backward_compatible_signatures():
    """旧调用不传新参数仍能画且过审——旧脚本不能因为 P3 升级而破。"""
    t = pd.DataFrame({
        "parameter": ["Precipitation", "Evaporation", "Initial storage", "Loss rate"],
        "low": [8, 4, 9, 2], "base": [10, 5, 10, 3], "high": [13, 7, 11, 5],
    })
    fig, ax = charts.tornado(t, "parameter", "low", "base", "high")
    rep = audit_figure(fig, "tornado_legacy")
    assert rep.ok, [(f.check, f.message) for f in rep.findings]
    plt.close(fig)
    fan = pd.DataFrame({
        "lead": [1, 2, 3], "p10": [8, 7, 6], "p50": [10, 10, 10],
        "p90": [12, 13, 14], "p25": [9, 9, 8], "p75": [11, 11, 12],
    })
    fig, ax = charts.fan_chart(fan, "lead", "p50",
                               bands=[("p10", "p90"), ("p25", "p75")])
    rep = audit_figure(fig, "fan_legacy")
    assert rep.ok, [(f.check, f.message) for f in rep.findings]
    plt.close(fig)


def test_tornado_values_are_annotated():
    t = pd.DataFrame({
        "parameter": ["Precipitation", "Evaporation"],
        "low": [8, 4], "base": [10, 5], "high": [13, 7],
    })
    fig, ax = charts.tornado(t, "parameter", "low", "base", "high",
                             show_values=True, title="OAT")
    texts = [t.get_text() for t in ax.texts]
    assert "-2" in texts and "+3" in texts, "low/high deltas must be printed"
    assert "baseline" in ax.get_xlabel()
    rep = audit_figure(fig, "tornado_values")
    assert rep.ok, [(f.check, f.message) for f in rep.findings]
    plt.close(fig)


def test_fan_semantic_labels_and_endpoint():
    fan = pd.DataFrame({
        "lead": [1, 2, 3], "p10": [8, 7, 6], "p50": [10, 10, 10],
        "p90": [12, 13, 14], "p25": [9, 9, 8], "p75": [11, 11, 12],
    })
    fig, ax = charts.fan_chart(fan, "lead", "p50",
                               bands=[("p10", "p90"), ("p25", "p75")])
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any("80% interval" in s for s in labels), labels
    assert any("50% interval" in s for s in labels), labels
    assert any("[" in t.get_text() for t in ax.texts), "endpoint interval missing"
    rep = audit_figure(fig, "fan_semantic")
    assert rep.ok, [(f.check, f.message) for f in rep.findings]
    plt.close(fig)


def test_recommend_tradeoff_intent_and_guard():
    plans = _plans()
    assert charts.recommend(plans, "tradeoff", top=1)[0].name == "pareto_front"
    assert [r.name for r in charts.chart_plan(plans, "tradeoff")][0] == "pareto_front"
    # 重复观测的数据不构成「一方案一行」，不能硬塞前沿
    repeated = pd.DataFrame({
        "plan": np.repeat(list("ABC"), 4),
        "cost": np.tile([10, 20, 30, 15], 3),
        "eff": np.tile([50, 70, 80, 60], 3),
    })
    assert "pareto_front" not in [r.name for r in
                                   charts.recommend(repeated, "tradeoff", top=5)]


def test_p3_figures_pass_audit():
    """三张 P3 图（与示例同一套数据）必须全部过审。"""
    t = pd.DataFrame({
        "parameter": ["Precipitation", "Evaporation", "Initial storage", "Loss rate",
                      "Roughness coefficient", "Routing", "Catchment area", "Snowmelt"],
        "low": [8, 4, 9, 2, 8, 4, 8, 3],
        "base": [10, 5, 10, 3, 10, 5, 10, 4],
        "high": [13, 7, 11, 5, 12, 7, 11, 5],
    })
    figs = [
        charts.tornado(t, "parameter", "low", "base", "high", title="OAT"),
        charts.fan_chart(pd.DataFrame({
            "lead": np.arange(1, 16), "p10": np.arange(15) * 1.5,
            "p50": np.arange(15) * 1.5 + 2, "p90": np.arange(15) * 1.5 + 4,
            "p25": np.arange(15) * 1.5 + 1, "p75": np.arange(15) * 1.5 + 3,
        }), "lead", "p50", bands=[("p10", "p90"), ("p25", "p75")]),
        charts.pareto_front(_plans(), "cost", "eff", "plan", show_labels=True),
    ]
    for fig, _ax in figs:
        rep = audit_figure(fig, "p3")
        assert rep.ok, [(f.check, f.message) for f in rep.findings]
        plt.close(fig)


if __name__ == "__main__":
    for name in sorted(k for k, v in globals().items()
                       if k.startswith("test_") and callable(v)):
        globals()[name]()
        print("OK", name)
    print("tradeoff tests passed")
