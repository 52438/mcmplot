# -*- coding: utf-8 -*-
"""词云契约测试。可直接 python tests/test_wordcloud.py，也可被 pytest 收集。

守四条硬约定：不重叠、字号不低于 8pt、确定性可复现、放不下要告警而非压字。
另守审查器一侧：词云不算空白图，但真正的空坐标轴仍必须报 blank。
"""
from __future__ import annotations

import os
import sys
import warnings

import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mcmplot import charts, style                    # noqa: E402
from mcmplot.tools.figure_audit import audit_figure  # noqa: E402

WORDS = {"policy": 42, "security": 35, "network": 30, "risk": 26, "model": 24,
         "data": 22, "system": 20, "attack": 18, "defense": 16, "traffic": 15,
         "protocol": 14, "encryption": 12, "access": 11, "audit": 10,
         "threat": 9, "privacy": 8, "resilience": 7, "monitor": 6,
         "response": 5, "recovery": 4}


def _boxes(fig, ax):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    out = []
    for t in ax.texts:
        if not t.get_text().strip():
            continue
        bb = t.get_window_extent(renderer=renderer)
        out.append((t.get_text(), bb.x0, bb.y0, bb.x1, bb.y1))
    return out


def test_no_overlap_and_font_floor():
    style.use("mcm")
    fig, ax = charts.wordcloud(WORDS)
    boxes = _boxes(fig, ax)
    assert len(boxes) == len(WORDS), "演示词表应全部放下"
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            _, ax0, ay0, ax1, ay1 = boxes[i]
            _, bx0, by0, bx1, by1 = boxes[j]
            overlap = (ax0 < bx1 and ax1 > bx0 and ay0 < by1 and ay1 > by0)
            assert not overlap, "词与词重叠：%s / %s" % (boxes[i][0], boxes[j][0])
    assert min(t.get_fontsize() for t in ax.texts) >= 8.0
    plt.close(fig)


def test_deterministic_layout():
    style.use("mcm")
    fig1, ax1 = charts.wordcloud(WORDS)
    fig2, ax2 = charts.wordcloud(WORDS)
    a = [(t.get_text(), round(t.get_position()[0], 9), round(t.get_position()[1], 9))
         for t in ax1.texts]
    b = [(t.get_text(), round(t.get_position()[0], 9), round(t.get_position()[1], 9))
         for t in ax2.texts]
    assert a == b, "同一份数据两次布局必须完全一致"
    plt.close(fig1)
    plt.close(fig2)


def test_weight_column_and_aggregation():
    style.use("mcm")
    df = pd.DataFrame({"term": ["a", "a", "b"], "freq": [2, 3, 4]})
    fig, ax = charts.wordcloud(df, "term", "freq")
    sizes = {t.get_text(): t.get_fontsize() for t in ax.texts}
    # sum 聚合后 a=5 > b=4，字号必须体现这个顺序
    assert sizes["a"] > sizes["b"]
    plt.close(fig)
    fig, ax = charts.wordcloud(df, "term", "freq", agg="mean")
    sizes = {t.get_text(): t.get_fontsize() for t in ax.texts}
    assert sizes["b"] > sizes["a"]   # mean 后 a=2.5 < b=4
    plt.close(fig)


def test_overflow_warns_instead_of_overlapping():
    style.use("mcm")
    many = {"term%02d" % i: 100 - i for i in range(80)}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig, ax = charts.wordcloud(many, max_words=80, max_size=30.0)
    assert ax._mcm_wordcloud_skipped, "80 词挤在小画幅里应触发跳过"
    assert any("放不下" in str(w.message) for w in caught)
    boxes = _boxes(fig, ax)
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            _, ax0, ay0, ax1, ay1 = boxes[i]
            _, bx0, by0, bx1, by1 = boxes[j]
            assert not (ax0 < bx1 and ax1 > bx0 and ay0 < by1 and ay1 > by0)
    plt.close(fig)


def test_audit_wordcloud_not_blank_but_empty_axes_still_blank():
    style.use("mcm")
    fig, ax = charts.wordcloud(WORDS)
    rep = audit_figure(fig, "wordcloud")
    assert not [f for f in rep.findings if f.level in ("error", "warn")], \
        [(f.level, f.check, f.message) for f in rep.findings]
    plt.close(fig)
    # 反向守卫：不能为了让词云过审就把空白判定整体放宽
    fig2, ax2 = style.figure("full")
    rep2 = audit_figure(fig2, "empty")
    assert any(f.check == "blank" for f in rep2.findings), "空坐标轴仍必须报 blank"
    plt.close(fig2)


def test_recommender_only_for_term_like_columns():
    style.use("mcm")
    df = pd.DataFrame({"keyword": ["a", "b", "c"], "freq": [9.0, 5.0, 2.0]})
    recs = charts.recommend(df, intent="composition", top=8)
    assert any(r.name == "wordcloud" for r in recs)
    plain = pd.DataFrame({"city": ["a", "b", "c"], "pop": [9.0, 5.0, 2.0]})
    assert all(r.name != "wordcloud"
               for r in charts.recommend(plain, intent="composition", top=8))


def main() -> None:
    tests = [test_no_overlap_and_font_floor, test_deterministic_layout,
             test_weight_column_and_aggregation,
             test_overflow_warns_instead_of_overlapping,
             test_audit_wordcloud_not_blank_but_empty_axes_still_blank,
             test_recommender_only_for_term_like_columns]
    for fn in tests:
        fn()
        print(fn.__name__, "OK")
    print("wordcloud tests passed")


if __name__ == "__main__":
    main()