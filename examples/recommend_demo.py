# -*- coding: utf-8 -*-
"""推荐 + 审查端到端演示（路径 A + B 集成验证）。

流程
----
1. 构造四种典型数据结构（分组比较 / 时序 / 空间 / 组成）；
2. 用 ``charts.profile_frame`` 看画像；
3. 用 ``charts.recommend`` 按意图取推荐；
4. 用 ``charts.chart_plan`` 组「主图 + 辅助图」互补方案；
5. **实际调用推荐出的图型并渲染**，用 ``tools/figure_audit.py`` 自动体检，
   把缺陷记录下来（不隐藏问题）。

输出：output/recommend/ 下每种意图一组 PDF+PNG，外加 audit_report.json。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from mcmplot import charts, style            # noqa: E402
from figure_audit import audit_figure         # noqa: E402

OUT = os.path.join(ROOT, "output", "recommend")


def _clean_out() -> None:
    """清掉上一轮的图：推荐器规则一变，plan 里的图型名就会变，
    旧命名的 PNG/PDF 会残留成孤儿产物，让"张数"口径永远对不上。
    """
    import glob
    for pat in ("*.png", "*.pdf"):
        for path in glob.glob(os.path.join(OUT, pat)):
            try:
                os.remove(path)
            except OSError:
                pass


def _save(fig, name: str) -> None:
    # close=False：审查器需要在 figure 存活时读取 artist 位置
    style.save(fig, name, outdir=OUT, formats=["pdf", "png"], dpi=600, close=False)


def demo_compare() -> None:
    """分组比较：类别 × 数值 + 第二指标。"""
    rng = np.random.default_rng(11)
    df = pd.DataFrame({
        "region": np.repeat(["North", "South", "East", "West", "Central"], 40),
        "yield_t": np.concatenate([
            rng.normal(120, 18, 40), rng.normal(96, 22, 40),
            rng.normal(141, 15, 40), rng.normal(88, 25, 40),
            rng.normal(112, 19, 40)]),
        "area_kha": np.concatenate([
            rng.uniform(40, 90, 40), rng.uniform(60, 140, 40),
            rng.uniform(30, 70, 40), rng.uniform(80, 160, 40),
            rng.uniform(50, 110, 40)]),
        "scenario": np.tile(["base", "drought"], 100),
    })

    prof = charts.profile_frame(df)
    print("\n=== profile: compare ===")
    print("rows/cols      :", prof.n_rows, prof.n_cols)
    print("numeric        :", prof.numeric)
    print("categorical    :", prof.categorical)
    print("cardinality    :", prof.cardinality)

    plan = charts.chart_plan(df, intent="compare", max_charts=3)
    print("\n--- plan (intent=compare) ---")
    for r in plan:
        print(f"  {r.name:18s} {r.score:5.2f}  {r.reason[:52]}")

    for r in plan:
        try:
            fig, _ = r.call()
            _save(fig, f"compare_{r.name}")
            rep = audit_figure(fig, r.name)
            print(f"  [audit] {r.name:18s} ok={rep.ok} "
                  f"error={len(rep.errors)} warn={len(rep.warnings)}")
            for f in rep.findings:
                print("        -", f.level, f.check, f.message[:70])
        except Exception as e:
            print(f"  [FAIL] {r.name}: {type(e).__name__}: {str(e)[:90]}")


def demo_trend() -> None:
    """时序：日期 + 指标 + 分组。"""
    rng = np.random.default_rng(5)
    dates = pd.date_range("2020-01-01", periods=48, freq="MS")
    df = pd.DataFrame({
        "date": list(dates) * 2,
        "level": np.concatenate([np.linspace(20, 45, 48) + rng.normal(0, 2, 48),
                                 np.linspace(15, 38, 48) + rng.normal(0, 2, 48)]),
        "scenario": ["A"] * 48 + ["B"] * 48,
    })
    plan = charts.chart_plan(df, intent="trend", max_charts=3)
    print("\n--- plan (intent=trend) ---")
    for r in plan:
        print(f"  {r.name:18s} {r.score:5.2f}  {r.reason[:52]}")
    for r in plan:
        try:
            fig, _ = r.call()
            _save(fig, f"trend_{r.name}")
            rep = audit_figure(fig, r.name)
            print(f"  [audit] {r.name:18s} ok={rep.ok} "
                  f"error={len(rep.errors)} warn={len(rep.warnings)}")
            for f in rep.findings:
                print("        -", f.level, f.check, f.message[:70])
        except Exception as e:
            print(f"  [FAIL] {r.name}: {type(e).__name__}: {str(e)[:90]}")


def demo_geography() -> None:
    """空间：经纬度 + 数值。"""
    rng = np.random.default_rng(3)
    n = 60
    df = pd.DataFrame({
        "longitude": np.random.uniform(95, 125, n),
        "latitude": np.random.uniform(28, 42, n),
        "intensity": rng.gamma(2.0, 12.0, n),
        "station": [f"S{i:03d}" for i in range(n)],
    })
    plan = charts.chart_plan(df, intent="geography", max_charts=2)
    print("\n--- plan (intent=geography) ---")
    for r in plan:
        print(f"  {r.name:18s} {r.score:5.2f}  {r.reason[:52]}")
    for r in plan:
        try:
            fig, _ = r.call()
            _save(fig, f"geo_{r.name}")
            rep = audit_figure(fig, r.name)
            print(f"  [audit] {r.name:18s} ok={rep.ok} "
                  f"error={len(rep.errors)} warn={len(rep.warnings)}")
            for f in rep.findings:
                print("        -", f.level, f.check, f.message[:70])
        except Exception as e:
            print(f"  [FAIL] {r.name}: {type(e).__name__}: {str(e)[:90]}")


def demo_relationship() -> None:
    """关系：多指标相关性。"""
    rng = np.random.default_rng(21)
    x = rng.normal(size=120)
    df = pd.DataFrame({
        "input": x,
        "output": 2.4 * x + rng.normal(0, 1.1, 120),
        "residual": rng.normal(0, 1.0, 120),
        "coef": rng.uniform(-1, 1, 120),
    })
    plan = charts.chart_plan(df, intent="relationship", max_charts=3)
    print("\n--- plan (intent=relationship) ---")
    for r in plan:
        print(f"  {r.name:18s} {r.score:5.2f}  {r.reason[:52]}")
    for r in plan:
        try:
            fig, _ = r.call()
            _save(fig, f"rel_{r.name}")
            rep = audit_figure(fig, r.name)
            print(f"  [audit] {r.name:18s} ok={rep.ok} "
                  f"error={len(rep.errors)} warn={len(rep.warnings)}")
            for f in rep.findings:
                print("        -", f.level, f.check, f.message[:70])
        except Exception as e:
            print(f"  [FAIL] {r.name}: {type(e).__name__}: {str(e)[:90]}")


def main() -> None:
    style.use("mcm")
    os.makedirs(OUT, exist_ok=True)
    _clean_out()
    demo_compare()
    demo_trend()
    demo_geography()
    demo_relationship()
    print("\nfigures ->", OUT)


if __name__ == "__main__":
    main()
