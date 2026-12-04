# -*- coding: utf-8 -*-
"""P0 审查器硬检查的契约测试。

守的是 2026-12-02 复核实测出的三类漏报：
A1 数值标签被误差棒端帽穿过；A2 面板标签被 tight bbox 裁掉；
A3 坐标轴缺量纲。外加四条防误报守卫——审查器宁可漏报也不能乱报，
否则会被当成噪声关掉。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mcmplot import style, charts, workflows
from mcmplot.tools.figure_audit import audit_figure, audit_png


def _checks(fig):
    return {f.check for f in audit_figure(fig, min_font=8.0).findings}


def test_text_over_errorbar_is_detected():
    """A1：文字压在误差棒上必须报，且不能被 linestyle=None 的占位线误报。"""
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.barh([0], [100.0], xerr=[20.0], capsize=4)
    ax.set_xlabel("Value")
    ax.text(108, 0, "100", va="center")      # 落在误差棒 80~120 区间内
    assert "text_over_line" in _checks(fig)
    plt.close(fig)


def test_invisible_placeholder_line_does_not_trigger():
    """barh(xerr=) 留下的不可见 Line2D 顶点跨行相连，不得凭空判压字。"""
    df = pd.DataFrame({"c": ["A", "B", "C"], "v": [139., 91., 67.],
                       "e": [9., 7., 5.]})
    fig, ax = charts.ranking_bar(df, "c", "v", error="e")
    assert "text_over_line" not in _checks(fig)
    plt.close(fig)


def test_ranking_labels_clear_errorbars_and_use_integers():
    """修好的排名图：标注在误差棒之外，整数量不写 .00。"""
    df = pd.DataFrame({"c": ["A", "B"], "v": [139., 91.], "e": [9., 7.]})
    fig, ax = charts.ranking_bar(df, "c", "v", error="e")
    texts = [t.get_text() for t in ax.texts]
    assert "139" in texts and "91" in texts, texts
    assert not any(t.endswith(".00") for t in texts), texts
    fig.canvas.draw()
    for t in ax.texts:
        x_left = t.get_window_extent(fig.canvas.get_renderer()).x0
        x_data = ax.transData.inverted().transform((x_left, 0))[0]
        val = float(t.get_text())
        assert x_data >= val, (t.get_text(), x_data, val)
    plt.close(fig)


def test_panel_labels_survive_tight_bbox(tmpdir=None):
    """A2：面板标签必须登记进 bbox_extra_artists，落盘后不被裁。"""
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.6))
    for ax in axes:
        ax.plot([0, 1], [0, 1])
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    style.panel_labels(axes)
    labels = [t for ax in fig.get_axes() for t in ax.texts]
    assert len(labels) == 3
    extras = getattr(fig, "_mcm_extra", [])
    assert all(any(t is e for e in extras) for t in labels)
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer(), bbox_extra_artists=extras)
    for t in labels:
        bb = t.get_window_extent(fig.canvas.get_renderer())
        assert bb.y1 <= tb.y1 * fig.dpi + 1e-6
    plt.close(fig)


def test_png_edge_ink_detects_clipping(tmp_path=None):
    """A2 的落盘侧证据：墨迹贴边即判裁切。"""
    import tempfile
    from PIL import Image
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1], [0, 1])
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    d = tempfile.mkdtemp()
    clean = os.path.join(d, "clean.png")
    fig.savefig(clean, dpi=120, bbox_inches="tight", pad_inches=0.05)
    assert "edge_ink" not in {f.check for f in audit_png(clean).findings}
    # 人为把内容顶到边界：裁掉四周留白
    im = Image.open(clean).convert("L")
    a = np.asarray(im)
    ys, xs = np.where(a < 245)
    cropped = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    tight = os.path.join(d, "tight.png")
    cropped.save(tight)
    assert "edge_ink" in {f.check for f in audit_png(tight).findings}
    plt.close(fig)


def test_missing_axis_label_and_categorical_exemption():
    """A3：数值轴缺标题要报；类别轴（国家名）不报。"""
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [1, 4, 9])
    assert "missing_axis_label" in _checks(fig)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Distance (m)")
    assert "missing_axis_label" not in _checks(fig)
    plt.close(fig)

    df = pd.DataFrame({"c": ["USA", "CHN"], "v": [3., 5.]})
    fig2, ax2 = charts.ranking_bar(df, "c", "v")
    assert "missing_axis_label" not in _checks(fig2)
    plt.close(fig2)


def test_colorbar_and_axis_off_are_exempt():
    """色条轴与 axis('off') 的图不得被要求 x/y 标题。"""
    fig, ax = plt.subplots()
    im = ax.imshow(np.arange(16).reshape(4, 4))
    fig.colorbar(im)
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    assert "missing_axis_label" not in _checks(fig)
    plt.close(fig)

    fig2, ax2 = workflows.mindmap("Problem", {"Data": ["Sources", "Cleaning"]})
    assert "missing_axis_label" not in _checks(fig2)
    plt.close(fig2)


def test_heatmap_and_contour_labels_are_intentional():
    """热力图单元格数值、等值线 inline 标注压图元是设计意图，不报。"""
    fig, ax = plt.subplots()
    m = np.arange(9).reshape(3, 3).astype(float)
    im = ax.imshow(m)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center")
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    ch = _checks(fig)
    assert "text_over_data" not in ch and "text_over_line" not in ch
    plt.close(fig)


def test_mindmap_nodes_fit_their_text():
    """思维导图节点按实测文字定框，长词不再被切、不再溢出。"""
    fig, ax = workflows.mindmap("Problem",
                                {"Validation": ["Robustness", "Sensitivity"]})
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    from matplotlib.text import Text
    patches = [p for p in ax.patches if type(p).__name__ in
               ("Ellipse", "Circle", "FancyBboxPatch")]
    for t in ax.texts:
        tb = Text.get_window_extent(t, r)
        best = 0.0
        for p in patches:
            pb = p.get_window_extent(r)
            ix = max(0.0, min(tb.x1, pb.x1) - max(tb.x0, pb.x0))
            iy = max(0.0, min(tb.y1, pb.y1) - max(tb.y0, pb.y0))
            area = max((tb.x1 - tb.x0) * (tb.y1 - tb.y0), 1e-9)
            best = max(best, ix * iy / area)
        assert best > 0.90, (t.get_text(), best)
    plt.close(fig)


def test_line_band_mark_avoids_the_series():
    """锚点标注按实测宽度抬升，上升趋势的折线不再穿字。"""
    t = np.arange(2010, 2026)
    df = pd.DataFrame({"Year": np.tile(t, 2),
                       "Series": ["Obs"] * 16 + ["Fit"] * 16})
    df["Value"] = np.concatenate([80 + 1.6 * (t - 2010), 82 + 1.5 * (t - 2010)])
    df["Lo"] = df["Value"] - 4
    df["Hi"] = df["Value"] + 4
    fig, ax = charts.line_band(df, "Year", "Value", ylo="Lo", yhi="Hi",
                               hue="Series", xlabel="Year", ylabel="Index",
                               marks=[{"x": 2019, "y": 96,
                                       "text": "Structural break: 2019"}])
    style.add_caption(fig, "demo", 1)
    for a in fig.get_axes():
        for ann in getattr(a, "_mcm_lift_anns", []):
            style.lift_annotation_above_data(fig, a, ann)
    assert "text_over_line" not in _checks(fig)
    plt.close(fig)


def test_steep_segment_without_vertex_still_lifts():
    """陡坡线段从文字窄窗口中间穿过、窗口内一个顶点都没有时，仍须抬升。

    只采样顶点的旧实现在这里必漏：2000→2015 的上升段跨越文字，
    但两端顶点都落在文字 x 窗口之外。
    """
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.plot([0, 10], [0, 100], lw=2)
    ax.set_xlim(-1, 11)
    ax.set_ylim(-10, 140)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ann = ax.text(5.0, 50.0, "label", ha="center", va="bottom")
    style.lift_annotation_above_data(fig, ax, ann)
    fig.canvas.draw()
    from matplotlib.text import Text
    bb = Text.get_window_extent(ann, fig.canvas.get_renderer())
    y_line = ax.transData.transform((5.0, 50.0))[1]
    assert bb.y0 > y_line, (bb.y0, y_line)
    plt.close(fig)


def test_lift_considers_twinned_sibling_axis():
    """双轴图：压住左轴文字的是右轴折线，抬升必须把兄弟轴算进来。"""
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.bar([0, 1, 2], [10, 20, 30])
    ax.set_xlabel("cat")
    ax.set_ylabel("left")
    ax2 = ax.twinx()
    ax2.plot([0, 1, 2], [5, 25, 15], "o-")
    ax2.set_ylabel("right")
    t = ax.text(1, 20, "20", ha="center", va="bottom")
    style.lift_annotation_above_data(fig, ax, t)
    fig.canvas.draw()
    from matplotlib.text import Text
    bb = Text.get_window_extent(t, fig.canvas.get_renderer())
    y_line = ax2.transData.transform((1, 25))[1]
    assert bb.y0 > y_line, (bb.y0, y_line)
    plt.close(fig)


def test_dual_metric_labels_do_not_collide():
    """双指标图：柱值进柱内、折线值带白底板，两套数字不再互压。"""
    df = pd.DataFrame({"c": ["a", "b", "c", "d"],
                       "r": [0.94, 0.89, 0.91, 0.86],
                       "m": [46.2, 51.8, 43.5, 58.1]})
    fig, ax = charts.dual_metric_bars(df, "c", "r", "m")
    ch = _checks(fig)
    assert "overlap" not in ch and "text_over_line" not in ch, ch
    plt.close(fig)


def test_per_axis_skip_and_pre_save_hook():
    """分面/矩阵按轴逐条豁免；落盘前回调必须被 style.save 执行。"""
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.6))
    for k, ax in enumerate(axes):
        ax.plot([0, 1], [0, 1])
        ax.set_xlabel("x")
        if k == 0:
            ax.set_ylabel("y")
        else:
            ax._mcm_skip_axis_labels = {"ylabel"}
    assert "missing_axis_label" not in _checks(fig)

    called = []
    fig._mcm_pre_save = [lambda f: called.append(1)]
    import tempfile
    style.save(fig, os.path.join(tempfile.mkdtemp(), "hook"), formats=["png"])
    assert called == [1]


def test_rank_disagreement_labels_are_not_clipped():
    """四面板窄图里，条形右端的数值标签按实测字宽留白，不被裁。"""
    df = pd.DataFrame({
        "m": np.repeat(["M1", "M2", "M3", "M4"], 4),
        "c": list("ABCD") * 4,
        "v": [11.8, 9.2, 6.4, 3.1, 10.5, 8.8, 5.2, 2.4,
              11.1, 7.7, 4.4, 1.9, 9.9, 6.6, 3.3, 1.2]})
    fig, axes = charts.rank_disagreement(df, "m", "c", "v")
    style.add_caption(fig, "demo", 2)
    for hook in getattr(fig, "_mcm_pre_save", []):
        hook(fig)
    assert "clipped" not in _checks(fig)
    plt.close(fig)


def test_rank_disagreement_labels_survive_font_fallback():
    """字体回退后标签仍不被裁——CI(Ubuntu) 上 Times New Roman 缺失。

    留白必须按精确解算：加宽 xlim 会同时缩小刻度比例，按旧比例折算的
    留白不够，字体一变宽（Linux 的 DejaVu Serif）标签就出界 13%。
    这里摘掉 Times New Roman/SimSun 模拟 Linux，断言不留裁切。
    """
    real_fonts = style.available_fonts
    style.available_fonts = lambda: {
        f for f in real_fonts()
        if f not in ("Times New Roman", "SimSun", "Microsoft YaHei")}
    try:
        style.use("mcm")
        df = pd.DataFrame({
            "m": np.repeat(["M1", "M2", "M3", "M4"], 4),
            "c": list("ABCD") * 4,
            "v": [11.8, 9.2, 6.4, 3.1, 10.5, 8.8, 5.2, 2.4,
                  11.1, 7.7, 4.4, 1.9, 9.9, 6.6, 3.3, 1.2]})
        fig, axes = charts.rank_disagreement(df, "m", "c", "v")
        style.add_caption(fig, "demo", 2)
        for hook in getattr(fig, "_mcm_pre_save", []):
            hook(fig)
        assert "clipped" not in _checks(fig), _checks(fig)
        plt.close(fig)
    finally:
        style.available_fonts = real_fonts
        style.use("mcm")


def test_resolved_fonts_returns_available_family():
    """resolved_fonts 必须给出**本机真的有**的字体名。

    工作流框宽按字宽算，若直接用预设里的 "Times New Roman"，
    Linux 上会退化成默认字体，字宽随之变化（CI 曾刷屏 findfont 警告）。
    """
    import matplotlib.font_manager as fm
    avail = {f.name for f in fm.fontManager.ttflist}
    en, cn = style.resolved_fonts()
    assert en in avail, en
    assert cn is None or cn in avail, cn
    assert style.resolved_fonts()[0] == en


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            fn()
            print("[OK]", name)
    print("audit p0 tests passed")