# -*- coding: utf-8 -*-
"""quickstart.py —— 一次跑通全部图型（合成数据，覆盖美赛五类常见场景）。

运行： python examples/quickstart.py
产物： output/quickstart/*.pdf + *.png
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

from mcmplot import style, charts, workflows

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "output", "quickstart")
os.makedirs(OUT, exist_ok=True)
style.use("mcm")
rng = np.random.default_rng(2026)


def emit(fig, name, caption=None, number=None, extra=None):
    if caption:
        style.add_caption(fig, caption, number)
    paths = style.save(fig, name, outdir=OUT)
    print("%-22s -> %s" % (name, ", ".join(os.path.basename(p) for p in paths)))
    if extra:
        return paths + extra
    return paths


# 1. 分层框架图（论文 Figure 1；简易版仍可用 workflows.workflow_diagram）
fig, ax = workflows.framework([
    {"name": "Data", "items": ["Collect", "Clean", "EDA"]},
    {"name": "Model", "items": ["Clustering", "ARIMA+RF", "Monte Carlo"]},
    {"name": "Solve", "items": ["Scenario", "Optimise"]},
    {"name": "Validate", "items": ["Backtest", "Sensitivity"]},
    {"name": "Report", "items": ["Policy", "Memo"]},
], feedback={"from": 3, "to": 1, "label": "Re-calibration"},
    title="Our Work")
emit(fig, "01_workflow", "Integrated modelling framework", 1)

# 2. 排名条形图（带误差棒）
rank = pd.DataFrame({
    "Country": ["USA", "China", "GBR", "FRA", "AUS", "JPN", "GER", "IND"],
    "Medals": [139, 91, 67, 64, 61, 58, 52, 47],
    "SD": [8.2, 7.1, 6.0, 5.5, 5.2, 4.9, 4.6, 4.1],
})
fig, ax = charts.ranking_bar(rank, "Country", "Medals", error="SD", top=8,
                             highlight=1, title="Predicted medal counts (2028)")
emit(fig, "02_ranking", "Top-8 countries by predicted total medals", 2)

# 3. 分组柱状图（对比三种模型）
base = pd.DataFrame({
    "Region": ["North", "North", "North", "South", "South", "South",
               "East", "East", "East", "West", "West", "West"],
    "Model": ["ARIMA", "RF", "Hybrid"] * 4,
})
base["NRMSE"] = rng.uniform(0.05, 0.22, len(base))
fig, ax = charts.grouped_bar(base, "Region", "NRMSE", hue="Model", error="sd",
                             title="Model comparison by region", ylabel="NRMSE")
emit(fig, "03_grouped_bar", "NRMSE of three models across four regions", 3)

# 4. 折线 + 置信带 + 拐点标注
t = np.arange(2010, 2026)
ts = pd.DataFrame({
    "Year": np.tile(t, 2),
    "Series": ["Observed"] * len(t) + ["Predicted"] * len(t),
})
ts["Value"] = np.concatenate([80 + 1.6 * (t - 2010) + rng.normal(0, 2.2, len(t)),
                              82 + 1.5 * (t - 2010)])
ts["Lo"] = ts["Value"] - 4.0
ts["Hi"] = ts["Value"] + 4.0
fig, ax = charts.line_band(ts, "Year", "Value", ylo="Lo", yhi="Hi", hue="Series",
                           marks=[{"x": 2019, "y": 96, "text": "Structural break: 2019"}],
                           title="Trend with 95% interval",
                           xlabel="Year", ylabel="Medal index")
ax.set_xticks(np.arange(2010, 2026, 3))   # 年份不写 2010.0
emit(fig, "04_line_band", "Observed and predicted series with uncertainty band", 4)

# 5. 灵敏度扫描（±10% / ±20%）多面板
p = np.linspace(-0.2, 0.2, 9)
sens = pd.DataFrame({
    "Perturbation": np.tile(p, 3),
    "Metric": np.repeat(["Total medals", "Gold medals", "First-time nations"], len(p)),
})
sens["Output"] = np.concatenate([
    100 * (1 + sens.loc[sens.Metric == m, "Perturbation"].to_numpy() * k)
    for m, k in [("Total medals", 0.7), ("Gold medals", 1.1), ("First-time nations", 1.8)]
])
fig, axes = charts.sensitivity_sweep(sens, "Perturbation", "Output", by="Metric",
                                     title="Parameter sweep (±10%, ±20%)",
                                     xlabel="Perturbation",
                                     ylabel="Output level")
emit(fig, "05_sensitivity", "Sensitivity of outputs to parameter perturbation (fraction of baseline)", 5)

# 6. ACF/PACF 残差诊断
resid = rng.normal(0, 1, 200)
fig, axes = charts.acf_pacf(resid, lags=20, title="Residual diagnostics")
emit(fig, "06_acf_pacf", "ACF and PACF of model residuals", 6)

# 7. AIC 热力图（单色渐变 + 色条 + 标注）
pgrid, qgrid = np.meshgrid(np.arange(3), np.arange(3))
aic = 420 + 18 * pgrid + 11 * qgrid - 5 * pgrid * qgrid + rng.normal(0, 1.5, (3, 3))
fig, ax = charts.heatmap_matrix(matrix=aic, xticklabels=["p=0", "p=1", "p=2"],
                                yticklabels=["q=0", "q=1", "q=2"],
                                colorbar_label="AIC", title="ARIMA parameter selection",
                                fmt=".1f", fig_kind="column")
emit(fig, "07_aic_heatmap", "AIC surface for ARIMA(p,q) selection", 7)

# 8. 相关系数矩阵（色盲安全发散色）
corr_df = pd.DataFrame(rng.normal(size=(200, 5)),
                       columns=["GDP", "Coaching", "Events", "Host", "Medals"])
corr_df["Medals"] += 0.8 * corr_df["GDP"] + 0.4 * corr_df["Coaching"]
fig, ax = charts.corr_heatmap(corr_df, title="Pearson correlation", fig_kind="square")
emit(fig, "08_corr", "Correlation matrix of candidate predictors", 8)

# 9. 空间栅格场
lon = np.linspace(70, 140, 70)
lat = np.linspace(15, 55, 50)
LON, LAT = np.meshgrid(lon, lat)
field = np.sin(LON / 18) * np.cos(LAT / 12) + 0.3 * rng.normal(size=LON.shape)
coast = np.array([[100, 20], [105, 25], [110, 30], [120, 33], [122, 40], [130, 43]])
fig, ax = charts.grid_field(lon, lat, field, coast=coast, cmap="YlGnBu",
                            colorbar_label="Index", title="Spatial distribution")
emit(fig, "09_grid_field", "Spatial pattern of the composite index", 9)

# 10. 站点散点地图
sites = pd.DataFrame({"lon": rng.uniform(75, 135, 60), "lat": rng.uniform(20, 52, 60)})
sites["Score"] = rng.uniform(0, 100, 60)
sites["Size"] = rng.uniform(10, 90, 60)
fig, ax = charts.scatter_map(sites, "lon", "lat", value="Score", size="Size",
                             colorbar=True, coast=coast, title="Station distribution")
emit(fig, "10_scatter_map", "Spatial distribution of sampled stations", 10)

# 11. 关系网络
nodes = pd.DataFrame({"id": list("ABCDEFGH"),
                      "group": ["Core", "Core", "Core", "Link", "Link", "Outer", "Outer", "Outer"]})
edges = pd.DataFrame({"source": ["A", "A", "B", "B", "C", "D", "E", "F"],
                      "target": ["B", "C", "D", "E", "F", "G", "H", "H"],
                      "weight": [5, 3, 4, 2, 6, 3, 2, 5]})
fig, ax = charts.network_graph(nodes, edges, group="group", weight="weight",
                               title="Factor interaction network")
emit(fig, "11_network", "Interaction network among key factors", 11)

# 12. 轻量桑基流向图
flows = pd.DataFrame({"source": ["GDP", "Coaching", "Events", "GDP", "Coaching", "Events"],
                      "target": ["Gold", "Gold", "Gold", "Total", "Total", "Total"],
                      "value": [42, 18, 12, 55, 26, 30]})
fig, ax = charts.flow_diagram(flows, title="Pathways to medal outcomes")
emit(fig, "12_flow", "Contribution pathways from drivers to outcomes", 12)

# 13. 雷达图（归一化 + 基准圈）
radar = pd.DataFrame({
    "Metric": ["Accuracy", "Robustness", "Speed", "Interpretability", "Transfer"] * 3,
    "Model": ["ARIMA"] * 5 + ["RF"] * 5 + ["Hybrid"] * 5,
    "Score": [72, 61, 88, 55, 60, 80, 75, 70, 52, 78, 91, 86, 74, 70, 85],
})
fig, ax = charts.radar_compare(radar, "Metric", "Model", "Score",
                               title="Multi-criteria comparison")
emit(fig, "13_radar", "Radar comparison of candidate models", 13)

# 14. 瀑布图（贡献分解）
fig, ax = charts.waterfall(["GDP", "Coaching", "Host", "Events"],
                           [12.4, -6.8, 3.2, -1.1], start=82.0,
                           title="Decomposition of medal change", ylabel="Medals")
emit(fig, "14_waterfall", "Additive decomposition of the predicted change", 14)

# 15. 帕累托图
fig, ax = charts.pareto(["GDP", "Coaching", "Host", "Events", "Climate"],
                        [42, 26, 15, 10, 4], title="Pareto of driving factors")
emit(fig, "15_pareto", "Pareto analysis of driving factors", 15)

# 16. 散点回归 + 置信带
sc = pd.DataFrame({"GDP": rng.normal(0, 1, 80),
                   "Medals": rng.normal(0, 1, 80)})
sc["Medals"] = 1.2 * sc["GDP"] + rng.normal(0, 0.5, 80)
fig, ax = charts.scatter_fit(sc, "GDP", "Medals", title="GDP vs medal share",
                             xlabel="GDP per capita (k USD)", ylabel="Medals")
emit(fig, "16_scatter_fit", "Relationship between GDP and medal share", 16)

# 17. 直方图 + KDE
fig, ax = charts.hist_kde(rng.normal(0, 1, 500), title="Distribution of residuals")
emit(fig, "17_hist_kde", "Empirical distribution of standardised residuals", 17)

# 18. 思维导图
fig, ax = workflows.mindmap("Problem", {
    "Data": ["Sources", "Cleaning"],
    "Models": ["Forecast", "Mechanism"],
    "Validation": ["Sensitivity", "Robustness"],
}, title="Logic map")
emit(fig, "18_mindmap", "Hierarchy of the modelling logic", 18)

print("\nAll 18 figures written to", OUT)
