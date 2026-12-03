# -*- coding: utf-8 -*-
"""分层框架图（Figure 1）的契约测试。

守的是 P1 的三项要求：模块编号、分层、反馈回路；
外加"文字必须落在模块框内"——旧版 workflow_diagram 把 ARIMA+RF
顶出白框，就是因为框宽按字符数估而非实测。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text

from mcmplot import style, workflows
from mcmplot.tools.figure_audit import audit_figure

LAYERS = [
    {"name": "Data", "items": ["Collect", "Clean", "EDA"]},
    {"name": "Model", "items": ["Clustering", "ARIMA+RF", "Monte Carlo"]},
    {"name": "Solve", "items": ["Scenario", "Optimise"]},
    {"name": "Validate", "items": ["Backtest", "Sensitivity"]},
    {"name": "Report", "items": ["Policy", "Memo"]},
]


def _build(feedback=None):
    style.use("mcm")
    return workflows.framework(LAYERS, feedback=feedback)


def test_modules_are_numbered_sequentially():
    """模块编号必须 M1..Mn 连续，缺号说明遍历逻辑坏了。"""
    fig, ax = _build()
    badges = [t.get_text() for t in ax.texts
              if t.get_text().startswith("M") and t.get_text()[1:].isdigit()]
    expect = ["M%d" % i for i in range(1, 13)]
    assert badges == expect, badges
    plt.close(fig)


def test_layer_tags_and_band_count():
    """每层一条色带 + 一个左栏层标，层标带 L1..Ln 前缀。"""
    fig, ax = _build()
    bands = [p for p in ax.patches if type(p).__name__ == "FancyBboxPatch"
             and p.get_width() > 0.5]
    assert len(bands) == len(LAYERS), len(bands)
    labels = [t.get_text() for t in ax.texts if "·" in t.get_text()]
    assert len(labels) == len(LAYERS), labels
    assert labels[0].startswith("L1") and labels[-1].startswith("L5"), labels
    # 所有色带同一左右边界，不能参差
    xs = {(round(p.get_x(), 4), round(p.get_width(), 4)) for p in bands}
    assert len(xs) == 1, xs
    plt.close(fig)


def test_module_text_fits_inside_its_chip():
    """模块文字（含编号）必须落在自身白框内，不容许溢出。"""
    fig, ax = _build()
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    chips = [p for p in ax.patches if type(p).__name__ == "FancyBboxPatch"
             and p.get_width() < 0.5]
    assert len(chips) == 12, len(chips)
    worst = 0.0
    for t in ax.texts:
        txt = t.get_text()
        if txt.startswith("L") and "·" in txt:
            continue
        tb = Text.get_window_extent(t, r)
        best = 0.0
        for p in chips:
            pb = p.get_window_extent(r)
            ix = max(0.0, min(tb.x1, pb.x1) - max(tb.x0, pb.x0))
            iy = max(0.0, min(tb.y1, pb.y1) - max(tb.y0, pb.y0))
            area = max((tb.x1 - tb.x0) * (tb.y1 - tb.y0), 1e-9)
            best = max(best, ix * iy / area)
        worst = min(worst, best) if worst else best
        assert best > 0.95, (txt, round(best, 3))
    assert worst > 0.95, worst
    plt.close(fig)


def test_feedback_loop_is_drawn():
    """反馈回路必须是虚线折线（≥4 个顶点）+ 末端箭头。"""
    fig, ax = _build(feedback={"from": 3, "to": 1, "label": "Re-calibration"})
    dashed = [ln for ln in ax.lines
              if str(ln.get_linestyle()).startswith(("--", "dashed", "(0"))
              or ln.get_linestyle() == (0, (3.2, 2.4))]
    assert dashed, [ln.get_linestyle() for ln in ax.lines]
    assert len(dashed[0].get_xydata()) >= 4, dashed[0].get_xydata()
    heads = [p for p in ax.patches if type(p).__name__ == "FancyArrowPatch"]
    assert len(heads) >= len(LAYERS) - 1, len(heads)   # 层间箭头 + 至少一个回路箭头
    plt.close(fig)


def test_feedback_is_optional_and_validated():
    """不给 feedback 就不画回路；索引越界要静默跳过而不是画错。"""
    fig, ax = _build()
    dashed = [ln for ln in ax.lines if "0" in str(ln.get_linestyle())]
    assert not dashed, dashed
    plt.close(fig)

    fig2, ax2 = workflows.framework(LAYERS, feedback={"from": 1, "to": 3})
    assert not [ln for ln in ax2.lines if "0" in str(ln.get_linestyle())]
    plt.close(fig2)


def test_framework_passes_audit():
    """整图必须过审查器：0 error / 0 warn，且不因 axis off 报缺轴标签。"""
    fig, ax = _build(feedback={"from": 3, "to": 1, "label": "Re-calibration"})
    style.add_caption(fig, "demo", 1)
    rep = audit_figure(fig, min_font=8.0)
    issues = [(f.level, f.check, f.message) for f in rep.findings
              if f.level in ("error", "warn")]
    assert not issues, issues
    plt.close(fig)


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            fn()
            print("[OK]", name)
    print("framework tests passed")
