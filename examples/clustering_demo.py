# -*- coding: utf-8 -*-
"""clustering_demo.py —— 聚类/PCA 图族端到端演示。

四个图按实际分析顺序排列：
1. k_selection   先用肘部 + 轮廓系数定 k
2. cluster_scatter  按 k 分组看样本与质心
3. pca_biplot    解释"哪些变量造成了分组"
4. dendrogram    交叉验证层次结构

运行： python examples/clustering_demo.py
产物： output/clustering_demo/*.pdf + *.png（矢量 PDF 可直接 LaTeX 嵌入）

说明：图题统一交给 LaTeX 管理，本脚本不调用 style.add_caption，
否则会出现图内嵌 "Figure N" 与外部 \\caption 双重编号。
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from mcmplot import charts, style

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "output", "clustering_demo")
os.makedirs(OUT, exist_ok=True)
style.use("mcm")
rng = np.random.default_rng(2026)

# 三簇结构 + 四个变量：v1/v2 携带分组信息，v3/v4 为弱噪声
n = 90
labels = np.repeat(["Coastal", "Inland", "Highland"], n // 3)
shift = {"Coastal": (-1.6, 1.2), "Inland": (0.4, -0.3), "Highland": (1.8, 0.9)}
df = pd.DataFrame({
    "v1": [rng.normal(shift[g][0], 0.55) for g in labels],
    "v2": [rng.normal(shift[g][1], 0.55) for g in labels],
    "v3": rng.normal(0, 1.0, n),
    "v4": rng.normal(0, 1.0, n),
    "region": labels,
})


def emit(fig, name):
    paths = style.save(fig, name, outdir=OUT)
    print("%-22s -> %s" % (name, ", ".join(os.path.basename(p) for p in paths)))


# 1. 先定 k——轮廓系数在 k=3 处取极大值
fig, _axes = charts.k_selection(df, cols=["v1", "v2", "v3", "v4"],
                                k_max=6, title="Choosing the number of clusters")
emit(fig, "01_k_selection")

# 2. 用已知分组画散点，质心取组均值（也可去掉 hue 让 KMeans 自己聚）
fig, _ax = charts.cluster_scatter(df, cols=["v1", "v2", "v3", "v4"],
                                  hue="region", title="Cluster structure")
emit(fig, "02_cluster_scatter")

# 3. PCA 双标图：解释 v1/v2 主导分组，v3/v4 接近原点
fig, _ax = charts.pca_biplot(df, cols=["v1", "v2", "v3", "v4"],
                             hue="region", title="PCA biplot")
emit(fig, "03_pca_biplot")

# 4. 层次聚类交叉验证
fig, _ax = charts.dendrogram(df, cols=["v1", "v2", "v3", "v4"],
                             max_leaf=18, title="Hierarchical clustering")
emit(fig, "04_dendrogram")

# 推荐器入口：clustering 意图会把适用性检验过的图型排到前面
for rec in charts.recommend(df, "clustering", top=3):
    print("recommend: %-18s %.2f  %s" % (rec.name, rec.score, rec.reason[:60]))
