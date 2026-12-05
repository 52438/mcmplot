# -*- coding: utf-8 -*-
"""冒烟测试：无需 pytest 也可直接 `python tests/test_smoke.py` 运行。"""
from __future__ import annotations

import os
import sys
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mcmplot import charts, config, io, style, workflows

rng = np.random.default_rng(42)


def test_config_roundtrip():
    for name in config.available_presets():
        cfg = config.from_name(name)
        assert cfg.name == name or name in ("gray", "grayscale", "okabe")
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "style.json")
            cfg.save(p)
            back = config.load(p)
            assert back.base_size == cfg.base_size
            assert list(back.categorical) == list(cfg.categorical)


def test_all_charts_return_axes():
    style.use("mcm")
    df = pd.DataFrame({
        "cat": ["A", "B", "C"] * 4,
        "ser": ["s1", "s2"] * 6,
        "val": rng.normal(size=12),
        "lo": rng.normal(size=12) - 1,
        "hi": rng.normal(size=12) + 1,
        "x": np.tile([1, 2, 3, 4], 3),
    })
    cases = [
        lambda: charts.pair_matrix(pd.DataFrame({"a": [1, 2, 3], "b": [3, 2, 1]})),
        lambda: charts.grouped_bar(df, "cat", "val", hue="ser"),
        lambda: charts.ranking_bar(df, "cat", "val"),
        lambda: charts.box_compare(df, "cat", "val", hue="ser"),
        lambda: charts.radar_compare(df, "cat", "ser", "val"),
        lambda: charts.waterfall(["a", "b"], [1, -2]),
        lambda: charts.pareto(["a", "b"], [3, 1]),
        lambda: charts.line_band(df, "x", "val", ylo="lo", yhi="hi", hue="ser"),
        lambda: charts.sensitivity_sweep(df, "x", "val", by="cat"),
        lambda: charts.acf_pacf(rng.normal(size=80)),
        lambda: charts.heatmap_matrix(df, "cat", "ser", "val"),
        lambda: charts.corr_heatmap(pd.DataFrame(rng.normal(size=(40, 3)), columns=list("abc"))),
        lambda: charts.confusion_matrix([0, 1, 1, 0], [0, 1, 0, 0]),
        lambda: charts.grid_field([0, 1, 2], [0, 1], rng.normal(size=(2, 3))),
        lambda: charts.scatter_map(pd.DataFrame({"lon": [1, 2], "lat": [3, 4], "v": [5, 6]}),
                                   "lon", "lat", value="v"),
        lambda: charts.scatter_fit(pd.DataFrame({"x": [1, 2, 3], "y": [2, 4, 5]}), "x", "y"),
        lambda: charts.hist_kde(rng.normal(size=60)),
        lambda: charts.qq_plot(rng.normal(size=60)),
        lambda: charts.network_graph(pd.DataFrame({"id": ["a", "b", "c"]}),
                                     pd.DataFrame({"source": ["a", "b"], "target": ["b", "c"]})),
        lambda: charts.flow_diagram(pd.DataFrame({"source": ["a", "a", "b"],
                                                  "target": ["x", "y", "y"], "value": [1, 2, 3]})),
        lambda: workflows.workflow_diagram([{"name": "S1", "items": ["a", "b"]}]),
        lambda: workflows.mindmap("M", {"B1": ["x"], "B2": ["y"]}),
        lambda: charts.stacked_bar(df, "cat", ["lo", "hi"]),
        lambda: charts.stacked_bar(df, "cat", ["lo", "hi"], normalize=True),
        lambda: charts.stacked_area(df, "x", ["lo", "hi"]),
        lambda: charts.signed_bars(["a", "b"], [1, -1]),
        lambda: charts.violin_compare(df, "cat", "val"),
        lambda: charts.swarm(df, "cat", "val"),
        lambda: charts.ridge(df, "val", hue="cat"),
        lambda: charts.parallel_coords(df, ["val", "x"], hue="cat"),
        lambda: charts.treemap(["a", "b"], [2, 1]),
        lambda: charts.funnel(["a", "b"], [10, 5]),
        lambda: charts.sunburst(["T", "a", "b"], [None, "T", "T"], [10, 6, 4]),
        lambda: charts.surface_3d([0, 1], [0, 1], [[0, 1], [1, 0]]),
        lambda: charts.kde_dist(df, "val", hue="cat"),
        lambda: charts.joint_scatter(df, "val", "x"),
        lambda: charts.facet_panel(df, "cat", "val", col="ser", kind="bar"),
        lambda: charts.method_consistency_panel(
            pd.DataFrame({"Method": ["A", "A", "B", "B"], "Cat": ["x", "y", "x", "y"],
                          "Value": [1, 2, 2, 1], "Kind": ["D", "D", "A", "A"]}),
            "Method", "Cat", "Value", kind="Kind"),
        lambda: charts.dual_metric_bars(
            pd.DataFrame({"Unit": ["a", "b"], "R": [0.9, 0.8], "Err": [10, 20]}),
            "Unit", "R", "Err"),
        lambda: charts.rank_disagreement(
            pd.DataFrame({"Method": ["A", "A", "B", "B"], "Cat": ["x", "y", "x", "y"],
                          "Value": [1, 2, 2, 1]}), "Method", "Cat", "Value"),
        lambda: charts.pca_biplot(pd.DataFrame({
            "a": rng.normal(size=20), "b": rng.normal(size=20),
            "c": rng.normal(size=20)})),
        lambda: charts.cluster_scatter(pd.DataFrame({
            "a": rng.normal(size=20), "b": rng.normal(size=20)})),
        lambda: charts.k_selection(pd.DataFrame({
            "a": rng.normal(size=20), "b": rng.normal(size=20)})),
        lambda: charts.dendrogram(pd.DataFrame({
            "a": rng.normal(size=20), "b": rng.normal(size=20)})),
        lambda: charts.seasonal_decomposition(
            pd.DataFrame({"date": pd.date_range("2020-01-01", periods=36, freq="MS"),
                          "value": 10 + np.arange(36) * 0.1 + rng.normal(0, 0.5, 36)}),
            "date", "value"),
        lambda: charts.changepoint_line(pd.DataFrame({
            "x": np.arange(30), "y": np.r_[np.zeros(15), np.ones(15)] + rng.normal(0, 0.2, 30)}),
            "x", "y"),
        lambda: charts.stage_heatmap(pd.DataFrame({
            "x": np.tile(np.arange(12), 3), "g": np.repeat(["A", "B", "C"], 12),
            "v": rng.normal(size=36)}), "x", "g", "v"),
        lambda: charts.evolution_snapshots(pd.DataFrame({
            "g": np.repeat(["A", "B", "C"], 12), "unit": np.tile(["u1", "u2", "u3", "u4"], 9),
            "v": rng.normal(size=36)}), "g", "unit", "v"),
        lambda: charts.fan_chart(pd.DataFrame({
            "t": np.arange(30), "p50": np.arange(30),
            "p10": np.arange(30) - 2, "p90": np.arange(30) + 2}),
            "t", "p50", bands=[("p10", "p90")]),
        lambda: charts.ensemble_spread(pd.DataFrame({
            "t": np.repeat(np.arange(12), 3), "m": np.tile(["a", "b", "c"], 12),
            "v": rng.normal(size=36)}), "t", "v", member="m"),
        lambda: charts.forest_ci(pd.DataFrame({
            "g": np.repeat(["A", "B", "C"], 8), "v": rng.normal(size=24)}), "g", "v"),
        lambda: charts.tornado(pd.DataFrame({
            "parameter": ["a", "b", "c"], "low": [1, 2, 3],
            "base": [2, 3, 4], "high": [4, 5, 6]})),
        lambda: charts.exceedance_curve(rng.normal(size=40), thresholds=[0.5, 1.5]),
        lambda: charts.radar_facets(df, "cat", "ser", "val"),
        lambda: charts.radar_delta(df, "cat", "ser", "val", baseline="s1"),
        lambda: charts.radar_array(pd.DataFrame({
            "cat": np.tile(["a", "b", "c"], 12),
            "ser": np.tile(["s1", "s2"], 18),
            "cond": np.repeat(["c1", "c2"], 18), "val": rng.normal(size=36)}),
            "cat", "ser", "val", "cond"),
        lambda: charts.radar_matrix(pd.DataFrame({
            "cat": np.tile([f"m{i}" for i in range(6)], 2),
            "ser": np.repeat(["s1", "s2"], 6),
            "cl": np.tile(["A"] * 3 + ["B"] * 3, 2),
            "val": rng.normal(size=12)}), "cat", "ser", "val", "cl"),
        lambda: charts.radar_band(pd.DataFrame({
            "cat": np.repeat(["a", "b", "c"], 8), "ser": np.repeat("s1", 24),
            "val": rng.normal(size=24)}), "cat", "ser", "val"),
        lambda: charts.box_annotated(df, "cat", "val"),
        lambda: charts.raincloud(df, "cat", "val", hue="ser"),
    ]
    for draw in cases:
        result = draw()
        fig = result[0]
        assert fig is not None and result[1] is not None
        plt.close(fig)


def test_io_contract():
    """数据入口只读、BOM 兼容、批量读取。"""
    with tempfile.TemporaryDirectory() as d:
        pd.DataFrame({"名字": ["甲", "乙"], "值": [1, 2]}).to_csv(
            os.path.join(d, "a.csv"), index=False, encoding="utf-8-sig")
        got = io.csv("a.csv", root=d)
        assert list(got.columns) == ["名字", "值"]
        assert len(got) == 2
        assert "a.csv" in io.list_inputs(root=d)
        assert list(io.bundle("*.csv", root=d).keys()) == ["a"]
        try:
            io.csv("missing.csv", root=d)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("io.csv should raise on missing file")


def test_save_contract():
    style.use("mcm")
    fig, ax = charts.ranking_bar(pd.DataFrame({"c": ["a", "b"], "v": [1, 2]}), "c", "v")
    with tempfile.TemporaryDirectory() as d:
        paths = style.save(fig, "demo", outdir=d)
        assert len(paths) == 2
        assert all(os.path.exists(p) for p in paths)
        assert [os.path.splitext(p)[1] for p in paths] == [".pdf", ".png"]


def test_recommend_contract():
    """推荐器：画像识别、意图过滤、建议可直接调用。"""
    style.use("mcm")
    df = pd.DataFrame({
        "region": np.repeat(["North", "South", "East"], 20),
        "yield_t": rng.normal(100, 15, 60),
        "area_kha": rng.uniform(40, 140, 60),
        "date": pd.date_range("2020-01-01", periods=60, freq="MS"),
    })
    prof = charts.profile_frame(df)
    assert prof.n_rows == 60
    assert "yield_t" in prof.numeric
    assert "region" in prof.categorical
    assert "date" in prof.datetime

    recs = charts.recommend(df, intent="compare", top=5)
    assert recs, "recommend returned nothing"
    names = [r.name for r in recs]
    assert "grouped_bar" in names
    assert all(r.reason for r in recs), "every recommendation needs a reason"

    # 未知意图必须报错，不能静默返回
    try:
        charts.recommend(df, intent="nonexistent")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown intent should raise ValueError")

    # 建议应当能直接调用出图
    for r in recs[:3]:
        fig, ax = r.call()
        assert fig is not None and ax is not None
        plt.close(fig)

    # 一个类别多行时，排名类建议必须给聚合后的数据
    plan = charts.chart_plan(df, intent="compare", max_charts=3)
    assert len(plan) >= 2
    rb = next((r for r in plan if r.name == "ranking_bar"), None)
    if rb is not None:
        assert len(rb.args["data"]) <= df["region"].nunique()


def test_figure_audit_contract():
    """审查器：空白图报错、正常图通过。"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "tools"))
    from figure_audit import audit_figure

    style.use("mcm")
    fig, ax = charts.grouped_bar(
        pd.DataFrame({"c": ["a", "b", "c"], "v": [1, 2, 3]}), "c", "v")
    rep = audit_figure(fig, "ok")
    assert rep.ok, [f.message for f in rep.errors]
    plt.close(fig)

    # 人为造一张空白图：只加文字，不加数据
    import matplotlib.pyplot as plt2
    fig2, ax2 = plt2.subplots()
    ax2.text(0.5, 0.5, "no data here")
    rep2 = audit_figure(fig2, "blank")
    assert not rep2.ok
    assert any(f.check == "blank" for f in rep2.findings)
    plt2.close(fig2)


def test_suptitle_survives_caption_crop():
    """带图注时总标题不能被 tight bbox 裁掉（P2 实测回归）。

    根因：savefig 传 bbox_extra_artists 后，matplotlib 只按名单裁剪
    figure 级文字，suptitle 不在名单里就整行消失。这里直接量几何。
    """
    style.use("mcm")
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 3.2))
    for ax in axes:
        ax.plot([0, 1], [0, 1])
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.suptitle("Residual diagnostics | R2 = 0.938")
    style.add_caption(fig, "caption", 1)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    sup_top = fig._suptitle.get_window_extent(renderer=r).y1 / fig.dpi
    # save() 会把 caption 与 suptitle 一起登记；按同一份名单复算 tight bbox
    style.save(fig, "suptitle_probe", outdir=tempfile.mkdtemp())
    extra = fig._mcm_extra
    box = fig.get_tightbbox(r, bbox_extra_artists=extra)
    assert box.y1 >= sup_top - 1e-3, (box.y1, sup_top)
    plt.close(fig)


def test_errorbar_contract():
    """误差棒不能被静默丢弃（as_long 曾丢弃 error 列）。"""
    style.use("mcm")
    df = pd.DataFrame({
        "cat": np.repeat(["A", "B"], 3),
        "v": [1, 2, 3, 4, 5, 6],
        "sdcol": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    })
    for kw in ({"error": "sd"}, {"error": "sd", "agg": None},
               {"error": "sdcol"}, {"error": "sdcol", "agg": None}):
        fig, ax = charts.ranking_bar(df, "cat", "v", **kw)
        n = sum(len(c.get_segments()) for c in ax.collections)
        assert n > 0, f"error bars missing for {kw}"
        plt.close(fig)

    # 不给 error 时不应凭空出现误差棒
    fig, ax = charts.ranking_bar(df, "cat", "v", error=None)
    n = sum(len(c.get_segments()) for c in ax.collections)
    assert n == 0
    plt.close(fig)


def test_dense_ranking_is_readable():
    """条目很多时排名图必须可读：截断 + 不逐条标注 + 画幅自适应增高。"""
    style.use("mcm")
    df = pd.DataFrame({"cat": [f"S{i:03d}" for i in range(60)],
                       "v": np.linspace(130, 90, 60)})
    fig, ax = charts.ranking_bar(df, "cat", "v")
    assert len(ax.get_yticks()) <= 30, "dense ranking should be truncated"
    texts = [t for t in ax.texts if t.get_text().strip()]
    assert len(texts) == 0, "dense ranking should not annotate every bar"
    assert fig.get_size_inches()[1] > 3.5, "dense ranking should grow taller"
    plt.close(fig)


def test_profile_edge_cases():
    """真实数据暴露的画像缺陷：行索引、坐标误判。"""
    # ① 读取 CSV 带来的 Unnamed: 0 不是分析变量
    df_idx = pd.DataFrame({
        "Unnamed: 0": range(30),
        "city": [f"c{i}" for i in range(30)],
        "latd": np.random.uniform(30, 42, 30),
        "longd": np.random.uniform(-124, -114, 30),
        "pop": np.random.randint(1000, 90000, 30),
    })
    p = charts.profile_frame(df_idx)
    assert "Unnamed: 0" in p.index_like
    assert "Unnamed: 0" not in p.numeric
    assert (p.lon, p.lat) == ("longd", "latd")
    geo = charts.recommend(df_idx, "geography", top=1)[0]
    assert geo.name == "scatter_map"
    assert geo.args["value"] == "pop", geo.args["value"]
    assert "Unnamed: 0" not in geo.reason

    # ② year / cyl 不能被单字母候选 y 误判为纬度
    df_year = pd.DataFrame({
        "manufacturer": np.repeat(["a", "b", "c"], 4),
        "year": np.tile([1999, 2000, 2001, 2002], 3),
        "cyl": np.tile([4, 6, 8, 4], 3),
        "hwy": rng.normal(25, 4, 12),
    })
    p2 = charts.profile_frame(df_year)
    assert p2.lon is None and p2.lat is None, (p2.lon, p2.lat)
    assert "year" in p2.numeric and "cyl" in p2.numeric


def test_audit_feedback_fixes():
    """路径 2 反馈闭环修掉的缺陷：整数日期、混淆矩阵、格网、流程意图。"""
    # ① YYYYMMDD 整数日期列必须识别为时间，trend 不能再落到 scatter_fit
    dates = pd.date_range("2014-01-01", periods=40, freq="D").strftime("%Y%m%d").astype(int)
    df_date = pd.DataFrame({"DATE": dates, "PRCP": np.random.rand(40) * 10})
    p = charts.profile_frame(df_date)
    assert "DATE" in p.datetime and "DATE" not in p.numeric
    assert p.monotonic_time
    top = charts.recommend(df_date, "trend", top=1)[0]
    assert top.name == "line_band", top.name
    assert pd.api.types.is_datetime64_any_dtype(top.args["data"]["DATE"])

    # ② 基数=1 的字符串元数据列不能触发 confusion_matrix（原会崩溃）
    df_meta = pd.DataFrame({
        "STATION": ["GHCND:X"] * 20,
        "STATION_NAME": ["SEATTLE"] * 20,
        "PRCP": np.random.rand(20) * 5,
        "TMAX": np.random.rand(20) * 30,
    })
    names = [r.name for r in charts.recommend(df_meta, "prediction", top=10)]
    assert "confusion_matrix" not in names, names

    # ③ 散点经纬度不能推荐 grid_field（pcolormesh 需要 2D 网格）
    df_scatter = pd.DataFrame({
        "lon": np.random.uniform(-125, -65, 30),
        "lat": np.random.uniform(25, 50, 30),
        "pop": np.random.randint(100, 9999, 30),
    })
    names = [r.name for r in charts.recommend(df_scatter, "grid", top=15)]
    assert "grid_field" not in names, names

    # ④ 显式 flow / hierarchy 意图必须让非数据图型成为 Top1，且可出图无压字
    from mcmplot.tools.figure_audit import audit_figure
    df_flow = pd.DataFrame({
        "manufacturer": np.repeat(["aa", "bb", "cc"], 4),
        "hwy": rng.normal(25, 4, 12),
    })
    for intent, expected in (("flow", "workflow_diagram"),
                             ("hierarchy", "mindmap")):
        rec = charts.recommend(df_flow, intent, top=1)[0]
        assert rec.name == expected, (intent, rec.name)
        fig, _ax = rec.call()
        rep = audit_figure(fig, intent)
        assert not rep.errors, [f.message for f in rep.errors]
        plt.close(fig)


def test_realdata_recommendation_fixes():
    """真实数据集跑推荐器暴露的问题不能回归。"""
    style.use("mcm")
    df = pd.DataFrame({
        "city": [f"c{i}" for i in range(15)],
        "latd": rng.uniform(32, 42, 15),
        "longd": rng.uniform(-124, -114, 15),
        "elev": rng.uniform(0, 2200, 15),
    })
    geo = charts.recommend(df, "geography", top=1)[0]
    assert geo.name == "scatter_map"
    assert geo.args.get("colorbar") is True, "数值着色缺色标无法解读"

    # 多列数据请求分布意图时，候选不能为空或落到排名图
    df2 = pd.DataFrame({"g": np.repeat(["a", "b"], 20),
                        "x": rng.normal(size=40), "y": rng.normal(size=40)})
    names = [r.name for r in charts.recommend(df2, "distribution", top=3)]
    assert "hist_kde" in names and "kde_dist" in names, names

    # 类别多时双轴图不能逐点标注 + X 轴标签必须旋转
    df3 = pd.DataFrame({"cat": [f"manufacturer_{i}" for i in range(15)],
                        "a": rng.uniform(1, 6, 15), "b": rng.uniform(2000, 2006, 15)})
    fig, ax = charts.dual_metric_bars(df3, "cat", "a", "b")
    texts = [t for t in ax.texts if t.get_text().strip()]
    assert len(texts) == 0, "dense dual_metric_bars should not annotate every point"
    assert any(t.get_rotation() > 0 for t in ax.get_xticklabels())
    assert fig.get_size_inches()[1] > 4.0
    plt.close(fig)


def test_clustering_family_contract():
    """聚类/PCA 图族：适用性判据 + 零渲染缺陷不能回归。"""
    from mcmplot.charts.recommend import _pca_applicable
    from mcmplot.tools.figure_audit import audit_figure

    style.use("mcm")
    base = rng.normal(size=40)
    structured = pd.DataFrame({
        "a": base + rng.normal(0, 0.1, 40),
        "b": base + rng.normal(0, 0.1, 40),
        "c": base + rng.normal(0, 0.1, 40),
    })
    noisy = pd.DataFrame({f"x{i}": rng.normal(size=40) for i in range(5)})

    # 无低维结构的数据不能被硬推 PCA 双标图（实测气象数据 mean|r|≈0.11）
    assert _pca_applicable(structured, ["a", "b", "c"])
    assert not _pca_applicable(noisy, list(noisy.columns))
    assert charts.recommend(structured, "clustering", top=1)[0].name == "pca_biplot"
    assert charts.recommend(noisy, "clustering", top=1)[0].name == "k_selection"

    for fig, _ax in [
        charts.pca_biplot(structured),
        charts.cluster_scatter(structured, k=2),
        charts.k_selection(structured),
        charts.dendrogram(structured),
    ]:
        rep = audit_figure(fig, "clustering")
        assert rep.ok, [(f.check, f.message) for f in rep.errors + rep.warnings]
        plt.close(fig)


def test_dynamic_uncertainty_contract():
    """动态时序 / 不确定性图族：适用性、推荐语义与零渲染缺陷不能回归。"""
    from mcmplot.charts.recommend import _fan_columns
    from mcmplot.tools.figure_audit import audit_figure

    style.use("mcm")
    dates = pd.date_range("2020-01-01", periods=48, freq="MS")
    ts = pd.DataFrame({"date": dates,
                       "flow": 10 + np.arange(48) * 0.08 + rng.normal(0, 0.4, 48)})
    assert charts.recommend(ts, "dynamic", top=1)[0].name == "seasonal_decomposition"
    assert charts.recommend(ts, "trend", top=1)[0].name == "line_band", \
        "新增动态图不能抢走 trend 意图的首位"

    # p10/q25 在短序列上取值恰好等于行号，不能被误判为索引列而丢掉
    qdf = pd.DataFrame({"t": np.arange(40),
                        "p10": np.arange(40) - 3, "p50": np.arange(40),
                        "p90": np.arange(40) + 3, "p25": np.arange(40) - 1,
                        "p75": np.arange(40) + 1})
    prof = charts.profile_frame(qdf)
    assert all(c in prof.numeric for c in ("p10", "p25", "p50", "p75", "p90"))
    mid, bands = _fan_columns(qdf, prof.numeric)
    assert mid == "p50" and bands[0] == ("p10", "p90")
    assert charts.recommend(qdf, "uncertainty", top=1)[0].name == "fan_chart"

    # 无低基数类别列时，动态意图也不能退回非意图图型
    numeric = pd.DataFrame({"x": np.linspace(0, 10, 50),
                            "y": np.sin(np.linspace(0, 10, 50))})
    names = [r.name for r in charts.recommend(numeric, "dynamic", top=2)]
    assert all(n in charts.INTENTS["dynamic"] for n in names), names

    grouped = pd.DataFrame({"region": np.repeat(["A", "B", "C"], 10),
                            "yield": rng.normal(100, 15, 30)})
    assert charts.recommend(grouped, "uncertainty", top=1)[0].name == "forest_ci"

    figs = [
        charts.seasonal_decomposition(ts, "date", "flow"),
        charts.changepoint_line(ts, "date", "flow"),
        charts.stage_heatmap(ts.assign(region=np.tile(["A", "B"], 24)),
                             "date", "region", "flow"),
        charts.evolution_snapshots(ts.assign(region=np.tile(["A", "B"], 24)),
                                   "region", "date", "flow"),
        charts.fan_chart(qdf, "t", "p50", bands=bands),
        charts.ensemble_spread(pd.DataFrame({
            "t": np.repeat(np.arange(12), 3), "m": np.tile(["a", "b", "c"], 12),
            "v": rng.normal(size=36)}), "t", "v", member="m"),
        charts.forest_ci(grouped, "region", "yield"),
        charts.tornado(pd.DataFrame({"parameter": ["a", "b", "c"],
                                     "low": [1, 2, 3], "base": [2, 3, 4],
                                     "high": [4, 5, 6]})),
        charts.exceedance_curve(grouped["yield"], thresholds=[95], log=True),
    ]
    for fig, _ax in figs:
        rep = audit_figure(fig, "dynamic_uncertainty")
        assert rep.ok, [(f.check, f.message) for f in rep.errors + rep.warnings]
        plt.close(fig)

    # 目视复核抓到、自动审查漏报的两处：datetime→int 单位错(全显示 1970)，
    # 以及龙卷风图例压标题。这里把两条几何/文本约束固化。
    fig, ax = charts.stage_heatmap(
        ts.assign(region=np.tile(["A", "B"], 24)), "date", "region", "flow")
    labels = [t.get_text() for t in ax.get_xticklabels() if t.get_text().strip()]
    assert labels and any(x.startswith("2020") for x in labels), labels
    assert not any(x.startswith("1970") for x in labels), labels
    plt.close(fig)

    fig, ax = charts.tornado(pd.DataFrame({
        "parameter": ["a", "b"], "low": [1, 2], "base": [2, 3], "high": [4, 5]}),
        title="Sensitivity")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    title_box = ax.title.get_window_extent(renderer=renderer)
    legend_box = ax.get_legend().get_window_extent(renderer=renderer)
    assert (min(title_box.x1, legend_box.x1) - max(title_box.x0, legend_box.x0) <= 0
            or min(title_box.y1, legend_box.y1) - max(title_box.y0, legend_box.y0) <= 0)
    plt.close(fig)


def test_radar_box_contract():
    """雷达/箱线进阶图族：意图语义、统计标注与目视修复的几何约束。"""
    from mcmplot.charts.recommend import _radar_columns
    from mcmplot.tools.figure_audit import audit_figure

    style.use("mcm")
    metrics = ["Cost", "Robustness", "Coverage", "Response", "Equity", "Scalability"]
    plans = ["Baseline", "Plan A", "Plan B", "Plan C"]
    profile = np.array([
        [55, 50, 60, 45, 58, 52], [42, 72, 68, 66, 61, 58],
        [70, 45, 52, 58, 48, 76], [50, 66, 80, 60, 72, 50],
    ], dtype=float)
    rad = pd.DataFrame(
        [(p, m, float(v)) for p, row in zip(plans, profile) for m, v in zip(metrics, row)],
        columns=["plan", "metric", "score"])
    assert _radar_columns(rad, charts.profile_frame(rad)) == ("metric", "plan")
    rec = charts.recommend(rad, "multicriteria", top=1)[0]
    assert rec.name == "radar_facets"
    assert rec.args["category"] == "metric" and rec.args["series"] == "plan"
    fig_r, axes_r = rec.call()
    visible = sum(1 for ax in np.asarray(axes_r, dtype=object).flat if ax.get_visible())
    assert visible == len(plans), "one visible panel per plan"
    plt.close(fig_r)
    assert charts.recommend(rad, "compare", top=1)[0].name != "radar_facets"

    # 无方案×指标结构时，多准则意图由平行坐标兜底，不能落到时序图
    numeric = pd.DataFrame({f"x{i}": rng.normal(size=30) for i in range(4)})
    assert charts.recommend(numeric, "multicriteria", top=1)[0].name == "parallel_coords"

    figs = [
        charts.radar_facets(rad, "metric", "plan", "score", title="Multi"),
        charts.radar_delta(rad, "metric", "plan", "score", baseline="Baseline",
                           title="Deviation"),
        charts.box_annotated(pd.DataFrame({
            "g": np.repeat(["A", "B", "C"], 35),
            "v": np.r_[rng.normal(10, 1, 35), rng.normal(12, 1, 35),
                       rng.normal(14, 1, 35)]}), "g", "v", control="A"),
        charts.raincloud(pd.DataFrame({
            "g": np.repeat(["A", "B"], 60), "m": np.tile(["m1", "m2"], 60),
            "v": rng.normal(size=120)}), "g", "v", hue="m"),
    ]
    for fig, _ax in figs:
        rep = audit_figure(fig, "radar_box")
        assert rep.ok, [(f.check, f.message) for f in rep.errors + rep.warnings]
    # 标题/图例包围盒不得相交（目视复核抓到、自动审查漏报的两处）
    fig_facets, axes = figs[0]
    fig_facets.canvas.draw()
    renderer = fig_facets.canvas.get_renderer()
    sup_box = fig_facets._suptitle.get_window_extent(renderer=renderer)
    for ax in np.asarray(axes, dtype=object).flat:
        if not ax.get_visible():
            continue
        box = ax.title.get_window_extent(renderer=renderer)
        overlap_x = min(sup_box.x1, box.x1) - max(sup_box.x0, box.x0)
        overlap_y = min(sup_box.y1, box.y1) - max(sup_box.y0, box.y0)
        assert overlap_x <= 0 or overlap_y <= 0, "panel title hits suptitle"
    # 指标名必须整体落在圆环外：0°/180° 的 Cost / Response 原来半个词压在
    # 辐条上（白底衬又会擦掉外圈黑线），现由 style.finalize 统一外推 12pt。
    # 用"标签中心到圆心距离 ≥ 半径 + 8px"锁住这条几何契约。
    for ax in np.asarray(axes, dtype=object).flat:
        if not ax.get_visible() or ax.name != "polar":
            continue
        ab = ax.get_window_extent(renderer)
        center = ((ab.x0 + ab.x1) / 2.0, (ab.y0 + ab.y1) / 2.0)
        radius = min(ab.width, ab.height) / 2.0
        for t in ax.get_xticklabels():
            if not t.get_text().strip():
                continue
            tb = t.get_window_extent(renderer)
            tc = ((tb.x0 + tb.x1) / 2.0, (tb.y0 + tb.y1) / 2.0)
            dist = ((tc[0] - center[0]) ** 2 + (tc[1] - center[1]) ** 2) ** 0.5
            assert dist >= radius + 8, (t.get_text(), dist, radius)

    fig_delta, ax_delta = figs[1]
    fig_delta.canvas.draw()
    renderer = fig_delta.canvas.get_renderer()
    title_box = ax_delta.title.get_window_extent(renderer=renderer)
    legend_box = ax_delta.get_legend().get_window_extent(renderer=renderer)
    overlap_x = min(title_box.x1, legend_box.x1) - max(title_box.x0, legend_box.x0)
    overlap_y = min(title_box.y1, legend_box.y1) - max(title_box.y0, legend_box.y0)
    assert overlap_x <= 0 or overlap_y <= 0, "legend hits radar title"
    for fig, _ax in figs:
        plt.close(fig)

    # 显著性标注必须区分真差异与随机波动
    local = np.random.default_rng(9)
    strong = pd.DataFrame({"g": np.repeat(["A", "B"], 40),
                           "v": np.r_[local.normal(10, 1, 40), local.normal(14, 1, 40)]})
    fig, ax = charts.box_annotated(strong, "g", "v")
    assert any("*" in t.get_text() for t in ax.texts), [t.get_text() for t in ax.texts]
    plt.close(fig)
    weak = pd.DataFrame({"g": np.repeat(["A", "B"], 40),
                         "v": local.normal(10, 1, 80)})
    fig, ax = charts.box_annotated(weak, "g", "v")
    assert any(t.get_text() == "ns" for t in ax.texts), [t.get_text() for t in ax.texts]
    plt.close(fig)


def test_radar_variants_contract():
    """雷达阵列/矩阵/分位带：方向语义、面板数、分位带口径与零缺陷。"""
    from mcmplot.charts.recommend import _radar_columns, _radar_group_column
    from mcmplot.tools.figure_audit import audit_figure

    style.use("mcm")
    local = np.random.default_rng(23)
    plans = ["Baseline", "Plan A", "Plan B", "Plan C"]
    metrics = ["Cost", "Robustness", "Coverage", "Response", "Equity", "Scalability",
               "Risk", "Reliability", "Flexibility", "Energy", "Water", "Land"]
    cl_of = {m: ("Economic" if m in ("Cost", "Risk") else
                 "Technical" if m in ("Robustness", "Coverage", "Response",
                                      "Flexibility", "Energy", "Reliability") else "Social")
             for m in metrics}
    arr = pd.DataFrame([(sc, p, m, float(local.uniform(20, 90)))
                        for sc in ("Dry", "Normal", "Wet")
                        for p in plans for m in metrics[:6]],
                       columns=["scenario", "plan", "metric", "score"])
    mat = pd.DataFrame([(p, m, cl_of[m], float(local.uniform(20, 90)))
                        for p in plans for m in metrics],
                       columns=["plan", "metric", "cluster", "score"])
    band = pd.DataFrame([(p, m, float(local.normal(50 + i * 4 + j * 2, 5)))
                         for i, p in enumerate(plans)
                         for j, m in enumerate(metrics[:6]) for _ in range(8)],
                        columns=["plan", "metric", "score"])

    # 三列并存时按列名语义定方向，不能把场景/指标簇误当方案
    for df in (arr, mat, band):
        assert _radar_columns(df, charts.profile_frame(df)) == ("metric", "plan")
    assert _radar_group_column(arr, charts.profile_frame(arr), "metric", "plan") == ("scenario", "condition")
    assert _radar_group_column(mat, charts.profile_frame(mat), "metric", "plan") == ("cluster", "cluster")

    recs = {r.name: r for r in charts.recommend(arr, "multicriteria", top=8)}
    assert "radar_array" in recs and recs["radar_array"].args["condition"] == "scenario"
    assert "radar_band" not in recs, "different scenarios are not repeated observations"
    recs = {r.name: r for r in charts.recommend(mat, "multicriteria", top=8)}
    assert "radar_matrix" in recs and recs["radar_matrix"].args["cluster"] == "cluster"
    recs = {r.name: r for r in charts.recommend(band, "multicriteria", top=8)}
    assert "radar_band" in recs

    figs = [
        charts.radar_array(arr, "metric", "plan", "score", "scenario",
                           max_series=len(plans), title="Scenario array"),
        charts.radar_matrix(mat, "metric", "plan", "score", "cluster",
                            title="Criterion clusters"),
        charts.radar_band(band, "metric", "plan", "score", title="IQR band"),
    ]
    assert np.asarray(figs[0][1], dtype=object).size == 3 * len(plans)
    visible = sum(1 for ax in np.asarray(figs[1][1], dtype=object).flat if ax.get_visible())
    usable = sum(1 for cl in set(cl_of.values())
                 if sum(v == cl for v in cl_of.values()) >= 3)
    assert visible == usable == 2, "clusters with <3 metrics are skipped, not drawn empty"
    for (fig, _ax), axes in zip(figs, (figs[0][1], figs[1][1], None)):
        rep = audit_figure(fig, "radar_variants")
        assert rep.ok, [(f.check, f.message) for f in rep.errors + rep.warnings]
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        sup = getattr(fig, "_suptitle", None)
        if sup is not None and axes is not None:
            box = sup.get_window_extent(renderer=renderer)
            for ax in np.asarray(axes, dtype=object).flat:
                if not ax.get_visible() or not ax.title.get_text():
                    continue
                other = ax.title.get_window_extent(renderer=renderer)
                dx = min(box.x1, other.x1) - max(box.x0, other.x0)
                dy = min(box.y1, other.y1) - max(box.y0, other.y0)
                assert dx <= 0 or dy <= 0, "panel title hits suptitle"
        plt.close(fig)

    single = pd.DataFrame([(p, m, 1.0) for p in plans for m in metrics[:6]],
                          columns=["plan", "metric", "score"])
    try:
        charts.radar_band(single, "metric", "plan", "score")
    except ValueError:
        pass
    else:
        raise AssertionError("radar_band must reject data without repeated observations")


def test_ml_backend_contract():
    """ML 后端是规则蒸馏：可加载、可解释、缺模型时不能静默回退。"""
    model = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "templates", "recommender_model.joblib")
    if not os.path.exists(model):
        return  # 未训练过就跳过，不阻塞规则版
    df = pd.DataFrame({
        "city": [f"c{i}" for i in range(20)],
        "latd": rng.uniform(32, 42, 20),
        "longd": rng.uniform(-124, -114, 20),
        "elev": rng.uniform(0, 2000, 20),
    })
    recs = charts.recommend(df, "geography", top=2, backend="ml",
                            model_path=model)
    assert recs and all(r.reason for r in recs)
    assert recs[0].name in {"scatter_map", "ranking_bar", "grid_field"}
    feats = charts.frame_features(df, "geography")
    assert len(feats) >= 25 and feats["has_lonlat"] == 1.0
    assert "n_cat_highcard" in feats and feats["cat_card_ratio"] > 0  # 新基数分档特征

    try:
        charts.recommend(df, "geography", backend="ml",
                         model_path="__no_such_model__.joblib")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("missing ML model must not silently fall back")


def test_dense_axis_contract():
    """密集时间轴与帕累托图不能把标签挤成黑条。"""
    style.use("mcm")
    df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=144, freq="MS"),
                       "value": np.arange(144)})
    fig, ax = charts.line_band(df, "date", "value")
    assert len([t for t in ax.get_xticklabels() if t.get_text().strip()]) <= 10
    plt.close(fig)

    many = pd.DataFrame({"cat": [f"city_{i}" for i in range(80)],
                         "v": np.linspace(100, 1, 80)})
    rec = charts.recommend(many, "ranking", top=8)
    pareto = next((r for r in rec if r.name == "pareto"), None)
    if pareto is not None:
        assert pareto.args.get("top", 99) <= 12


def test_packaged_resources():
    """样式模板与蒸馏模型必须能从包内解析，否则 pip 安装后会失效。"""
    from mcmplot import resources
    names = resources.resource_names()
    assert "mcm.json" in names and "recommender_model.joblib" in names
    cfg_path = resources.resource_path("templates/mcm.json")
    assert cfg_path and os.path.exists(cfg_path)
    model = resources.resource_path("recommender_model.joblib")
    assert model and os.path.exists(model)
    # 不传 model_path 也应能找到包内模型
    style.use("templates/mcm.json")
    assert style.current().name == "mcm"


def test_cli_contract():
    """统一 CLI 入口必须能分发到包内工具，且旧命令仍可用。"""
    from mcmplot import cli
    assert set(cli._COMMANDS) == {"audit", "contact", "extract",
                                  "frequency", "train", "tune", "feedback",
                                  "docs", "latex", "figures", "web"}
    for cmd, (mod_path, _desc) in cli._COMMANDS.items():
        import importlib
        mod = importlib.import_module(mod_path)
        assert callable(getattr(mod, "main")), cmd
    # 旧路径 tools/figure_audit.py 仍可导入审查函数
    tools_dir = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "tools")
    if tools_dir in sys.path:
        sys.path.remove(tools_dir)
    sys.path.insert(0, tools_dir)
    from figure_audit import audit_figure  # noqa: F401
    sys.path.remove(tools_dir)


def test_latex_bridge_contract():
    """LaTeX 桥接：片段生成、转义、编译产物校验（不强依赖 LaTeX 引擎）。"""
    from mcmplot import latex
    spec = latex.FigureSpec(pdf="dummy.pdf", caption="图题", label="my-fig-1")
    block = latex.figure_block(spec)
    assert "\\begin{figure}" in block and "\\label{fig:my-fig-1}" in block

    tbl = latex.TableSpec("表题", "res", ["Name", "Value"],
                          [["a_b", "50%"], ["c", "2&3"]])
    tx = latex.table_block(tbl)
    assert r"a\_b" in tx and r"50\%" in tx and r"2\&3" in tx
    assert "\\toprule" in tx and "\\bottomrule" in tx

    # 下划线特殊字符不再破坏 label
    assert latex._safe_label("mpg_ggplot2") == "mpg-ggplot2"

    # 中英文骨架都能生成
    cn = latex.build_paper("标题", "作者", "摘要", language="cn")
    en = latex.build_paper("Title", "Author", "Abstract", language="en")
    assert "ctexart" in cn and "\\documentclass[11pt]{article}" in en
    assert "\\end{document}" in cn and "\\end{document}" in en

    try:
        latex.build_paper("t", "a", "b", language="fr")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown language must raise")

    # 真实编译产物校验（流水线已产出）
    pdf = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "output", "latex_pipeline", "paper.pdf")
    if os.path.exists(pdf):
        rep = latex.check_pdf(pdf)
        assert rep["ok"] and rep["pages"] >= 1, rep


if __name__ == "__main__":
    test_config_roundtrip()
    test_profile_edge_cases()
    test_audit_feedback_fixes()
    test_realdata_recommendation_fixes()
    test_clustering_family_contract()
    test_dynamic_uncertainty_contract()
    test_radar_box_contract()
    test_radar_variants_contract()
    test_ml_backend_contract()
    test_dense_axis_contract()
    test_packaged_resources()
    test_cli_contract()
    test_latex_bridge_contract()
    test_all_charts_return_axes()
    test_io_contract()
    test_save_contract()
    test_suptitle_survives_caption_crop()
    test_recommend_contract()
    test_figure_audit_contract()
    test_errorbar_contract()
    test_dense_ranking_is_readable()
    print("smoke tests passed")


def test_root_tools_are_forwarders():
    """根目录 tools/*.py 必须是薄转发，不能再长出第二份实现。

    本轮实测踩到：tools/check_docs.py 曾是独立副本，硬编码 59 图型 / 83 PNG，
    README 教用户跑的正是它，于是"单一事实源"校验器自己成了第二个事实源。
    """
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    offenders = []
    for p in sorted((root / "tools").glob("*.py")):
        text = p.read_text(encoding="utf-8")
        if "from mcmplot.tools import" not in text:
            offenders.append(f"{p.name} 未转发到 mcmplot.tools")
        if len(text.splitlines()) > 40:
            offenders.append(f"{p.name} 行数 {len(text.splitlines())}，疑似复制了实现")
    assert not offenders, offenders
