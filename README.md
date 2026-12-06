# mcmplot —— 面向美赛编程手的通用论文级绘图库

> 版本 0.1.0 ｜ 建立日期 2026-11-28 ｜ 位置：`C:\Users\21001\WorkBuddy\spaces\2026_11_28_12-53-21\mcmplot\`
> 适用：MCM/ICM 建模结果展示与论文插图制作；与科研线 `plot_bank` 的 `style.save()` 约定保持一致。

---

## 1. 设计依据：近两年 O 奖论文的可视化特征

### 1.1 检索范围（可复核）

| 来源 | 具体内容 | 用途 |
|---|---|---|
| [dick20/MCM-ICM](https://github.com/dick20/MCM-ICM) `2024美赛特等奖/A/` | 逐页查看 **2024 A 题 2400996**（24 页） | 结构图、地图、多面板曲线、热力图、饼/环图 |
| [Jackksonns/MCM-ICM-Outstanding-Papers](https://github.com/Jackksonns/MCM-ICM-Outstanding-Papers) `2025/C/` | 逐页查看 **2025 C 题 2510006**（29 页，O 奖，SUSTech） | 流程图、AIC 热力图、相关矩阵、置信区间图、雷达、灵敏度面板、残差诊断 |
| [美赛详细写作指南](https://github.com/Lupynow/math-modeling-skills/blob/main/skills/math-modeling-paper/references/mcm-icm-guide.md) | 声明基于 **2024–2025 年 80 篇 Outstanding/Finalist 论文**分析 | 流程图、灵敏度分析、图注与多面板标注规范 |
| [mcmicm.org.cn 历年 O 奖分析](https://mcmicm.org.cn/news/1186.html)、[图表制作全攻略](http://hqwc.cn/a/1369867.html)、[O 奖流程图拆解](https://m.blog.csdn.net/Hou556/article/details/145082013) | 图表密度、色盲安全配色、流程图分块、雷达/折线细节 | 补充统计与版式经验 |

**边界说明**：逐页精读的是 2 篇原文；其余结论来自上述公开分析，属于经验性归纳，不是 COMAP 官方统计。不同来源对「图表密度」口径不一（每 10 页 6–8 幅 vs 平均 18 幅/篇），本库只采用它们共同指向的**图型与版式特征**，不把单一数字当规范。

### 1.2 从论文中实测到的特征

| 维度 | 观察到的做法 | 证据 |
|---|---|---|
| 结构图 | Our Work 流程图近乎必备；按 Task 分层着色（薄荷绿 / 蜜桃橙 / 天蓝 / 粉），圆角框 + 箭头 + 右上角色块图例，全英文节点 | 2025C p3 Figure 1；2024A p4–5 Figure 2/3；80 篇分析称「几乎每篇 Outstanding 都有」 |
| 统计对比 | 排名条形图用单一深蓝、按数值排序、带误差棒；分组柱一般 ≤3–4 组 | 2025C p15–16 Figure 16/17 |
| 时序 | 多曲线 + 半透明置信带；拐点带引线标注；ACF/PACF 双面板 + 95% 置信带；QQ 图 | 2025C p12 Figure 6/8/11、p14 |
| 热力矩阵 | 单色渐变（YlOrRd 类）+ 右侧色条 + 格内数值标注；相关矩阵用绿强红弱；坐标长标签旋转 45° | 2025C p12 Figure 7、p17 Figure 20 |
| 空间 | 经纬度伪彩 + 等值线 + 色条；站点散点按属性着色 | 2024A p6 地图、2025C p11 Figure 5 |
| 关系 | 网络/词云/流向图用于「因素—结果」传导 | 2025C p8 Figure 3、p20 Figure 22 |
| 雷达 | 多维 Min-Max 归一化、基准圈、半透明填充 | 公开 O 奖图表分析；2025C p18 |
| 字体字号 | Times New Roman；刻度 10 pt；图注 `Figure N: 描述性句子`；多面板 `(a)(b)(c)` | 两篇原文逐页可见；80 篇分析 |
| 线宽/配色 | 坐标轴线宽约 1.2 pt；相邻曲线色差明显、禁红绿对撞，推荐 ColorBrewer Set2/Dark2 | 公开 O 奖图表规范分析 |
| 输出 | 高分辨率（≥300 dpi）；全篇风格统一 | 多篇经验总结；本库统一为 600 dpi + 矢量 PDF |

---

## 2. 项目文件结构

```
mcmplot/
├── README.md                      本文件：检索结论 + 设计说明 + 使用约定
├── pyproject.toml                 包信息、依赖与 mcmplot 命令入口
├── mcmplot/                       可安装包
│   ├── __init__.py                统一导出：style / charts / workflows / config / io / utils
│   ├── cli.py                     统一 CLI：audit / contact / extract / frequency / train / tune / feedback / docs / latex
│   ├── config.py                  StyleConfig 数据类、色板、5 套预设、JSON 读写
│   ├── style.py                   use / figure / finalize / save / panel_labels / add_caption
│   ├── resources.py               模板与模型资源定位（包内优先，兼容源码树）
│   ├── utils.py                   输入归一化、透视、归一化、数值标注
│   ├── io.py                      只读数据入口（CSV/JSON/NPY/XLSX，BOM 兼容，路径可覆盖）
│   ├── charts/
│   │   ├── _base.py               轴解析内部工具
│   │   ├── comparison.py          grouped_bar / ranking_bar / box_compare / radar_compare / waterfall / pareto
│   │   │                          + radar_facets / radar_delta / radar_array / radar_matrix
│   │   │                          + radar_band / box_annotated / raincloud
│   │   ├── timeseries.py          line_band / sensitivity_sweep / acf_pacf
│   │   ├── dynamic.py             seasonal_decomposition / changepoint_line / stage_heatmap / evolution_snapshots
│   │   ├── uncertainty.py         fan_chart / ensemble_spread / forest_ci / tornado / exceedance_curve（投稿版式）
│   │   ├── tradeoff.py            pareto_front（多目标非支配前沿 + 拐点）
│   │   ├── distribution.py        scatter_fit / hist_kde / qq_plot
│   │   ├── matrix.py              heatmap_matrix / corr_heatmap / confusion_matrix
│   │   ├── spatial.py             grid_field / scatter_map / choropleth_map / 指北针 / 比例尺
│   │   ├── _geo.py                离线 Natural Earth 边界、CRS 投影与区域匹配（按需导入）
│   │   ├── network.py             network_graph / flow_diagram（轻量桑基）
│   │   ├── extra.py               扩展图型 16 类（见第 4 节）
│   │   ├── diagnostics.py         多方法一致性 / 排名分歧 / 双指标诊断
│   │   └── recommend.py           规则版图型推荐器 + 可选 ML 蒸馏后端
│   ├── tools/                     工具实现（随包分发，供 mcmplot 命令调用）
│   │   ├── figure_audit.py        图表质量自动审查
│   │   ├── style_extract.py       论文 PDF 样式统计（路径 A）
│   │   ├── chart_frequency.py     论文图题图型词频（路径 A）
│   │   ├── pdf_contact_sheet.py   PDF 逐页缩略图联系表
│   │   └── train_recommender.py   图型推荐器训练与评测（路径 B）
│   └── workflows/
│       └── pipeline.py            workflow_diagram（Our Work）/ mindmap（思维导图）
├── templates/                     样式配置 + 蒸馏模型（源码树副本，已随包分发）
│   ├── mcm.json  gray.json  warm.json  presentation.json  okabe.json
│   ├── mined_from_papers.json     25 篇 O 奖论文实测反推的候选配色（含来源标记）
│   ├── geo/                       Natural Earth 50m 离线边界 ZIP + 来源/许可说明
│   └── recommender_model.joblib   ML 后端模型（31 特征 / 14 标签）
├── examples/
│   ├── quickstart.py              18 张核心图型示例
│   ├── extra_figures.py           14 张扩展图型示例
│   ├── integration_demo.py        6 张 plot_bank 集成能力示例
│   ├── recommend_demo.py          推荐 → 出图 → 自动审查 端到端示例
│   ├── realdata_recommend.py      真实数据集跑推荐器并出图（14 张）
│   ├── clustering_demo.py         聚类/PCA 四图链（4 张）
│   ├── dynamic_uncertainty_demo.py 动态时序 + 不确定性九图链（9 张）
│   ├── radar_box_demo.py          雷达 / 箱线进阶四图链（4 张）
│   ├── radar_variants_demo.py     雷达阵列 / 矩阵 / 分位带三图链（3 张）
│   ├── validation_demo.py         模型验证四件套（4 张）
│   ├── tradeoff_demo.py           P3 敏感性 / 权衡三图链（3 张）
│   ├── great_lakes/               ICM 2024 D 题五大湖水位示例（脚本 + 建模骨架，3 张）
│   └── spatial_demo.py            中国散点 / 美国填色 / 世界 Robinson 三图链（3 张）
├── tests/
│   ├── run_all.py                 统一回归入口：自动发现全部 test_*，无 pytest 依赖
│   ├── test_smoke.py              配置 / 图型 / IO / 落盘 / 推荐 / 审查 / CLI 契约
│   ├── test_check_docs.py         文档计数校验器自测（3 项）
│   ├── test_spatial_geo.py        离线资源 / CRS / 底图 / 区域匹配 / 地理推荐五项契约
│   └── test_wordcloud.py          词云不重叠 / 字号下限 / 确定性 / 溢出告警 / 推荐语义
├── tools/                         兼容转发层（真实实现在 mcmplot/tools/）
│   ├── figure_audit.py            对应 mcmplot audit
│   ├── style_extract.py           对应 mcmplot extract
│   ├── chart_frequency.py         对应 mcmplot frequency
│   ├── pdf_contact_sheet.py       对应 mcmplot contact
│   └── train_recommender.py       对应 mcmplot train
├── output/quickstart/             18 × (PDF + PNG)，已实测渲染
├── output/extra/                  14 × (PDF + PNG)，已实测渲染
├── output/integration/            6 × (PDF + PNG)
├── output/recommend/              11 × (PDF + PNG)，推荐器产出并自动体检
├── output/realdata/               14 × (PDF + PNG)，真实数据集推荐产出
├── output/clustering_demo/        4 × (PDF + PNG)，聚类/PCA 四图链
├── output/dynamic_uncertainty/    9 × (PDF + PNG)，动态时序 + 不确定性九图链
├── output/radar_box/              4 × (PDF + PNG)，雷达 / 箱线进阶四图链
├── output/radar_variants/         3 × (PDF + PNG)，雷达阵列 / 矩阵 / 分位带
├── output/spatial/                3 × (PDF + PNG)，离线底图 / 投影 / 区域填色
├── output/validation/             4 × (PDF + PNG)，模型验证四件套
├── output/tradeoff/               3 × (PDF + PNG)，龙卷风 / 扇形 / 帕累托前沿
├── output/great_lakes/            3 × (PDF + PNG) + forcing.csv / summary.json / paper.tex|pdf
└── output/mined/                  style_report.json / audit_png.json / chart_frequency.json /
                                   recommender_benchmark.json / recommender_model.joblib
```

> `LICENSE` 为 MIT；`.gitignore` 忽略构建缓存但与常规做法相反——**不忽略 `output/`**，
> 因为 `tests/test_check_docs.py` 直接数产物张数，CI 也依赖它们。

> 工作区根目录的 `_research_mcm/` 只存放 O 奖论文 PDF 与页面截图（证据留痕），
> 已不再放可执行代码；原一次性脚本已提升为上面的通用工具。

---

## 3. 核心模块职责

| 模块 | 职责 | 明确不做什么 |
|---|---|---|
| `config.py` | 事实源：字号/图幅/线宽/色板/色图/输出格式；可序列化为 JSON | 不碰 matplotlib rcParams |
| `style.py` | 把配置应用到全局；建图、统一收尾、加图注/面板号、统一落盘 | 不承载业务数据逻辑 |
| `utils.py` | DataFrame / dict / ndarray → 统一长表；分组统计、归一化、标注 | 不改原数据、不做筛选式「美化」 |
| `charts/*` | 每个图型一个纯函数：输入数据 → 返回 `(fig, ax)` | 不写文件、不 `plt.show()` |
| `workflows/*` | 结构性插图（流程图、思维导图）参数化 | 不自动生成建模逻辑，节点文字由人给 |
| `templates/*` | 队友间共享的样式快照 | 不存敏感路径 |
| `tools/pdf_contact_sheet.py` | 论文 PDF → 页面缩略图总览（图表检索/版式核对用 CLI） | 不改源 PDF、不做论文内容分析 |
| `tools/style_extract.py` | 论文 PDF → 配色/字号/图幅统计；生成候选样式模板 | 不做审美判断、不覆盖人工预设 |
| `tools/figure_audit.py` | 图表质量自动审查（空白/压字/遮挡/拥挤/DPI） | 不改图、不自动修图 |
| `charts/recommend.py` | 数据画像 → 分析意图 → 图型推荐（带可反驳的理由） | 不训练模型、不自动改数据 |

**分层约定**：`charts` 只依赖 `style/config/utils`，模块之间不互相 import 业务函数；换配色只改配置，不改任何图型代码。

---

## 4. 主要函数设计

统一签名形态：`f(data, 语义列名..., *, ax=None, fig_kind='full', palette=None, **kwargs) -> (fig, ax)`。

| 场景 | 函数 | 关键输入 | 输出/特点 |
|---|---|---|---|
| 结构 | `workflow_diagram(stages, title=None, legend=True)` | `[{'name','items','color'}]` | 分层色带 + 箭头 + 右上图例 |
| 结构 | `mindmap(center, branches)` | `{'分支': ['叶节点']}` | 贝塞尔曲线放射图 |
| 统计对比 | `grouped_bar(data, x, y, hue=None, error='sd')` | 长表；误差支持 `'sd'/'se'/列名` | 分组柱，自动均值聚合 |
| | `ranking_bar(data, category, value, top, highlight, error, agg='mean', max_bars=30)` | 长表 | 排序横条 + 误差棒 + 前 k 高亮；`agg` 按类别聚合，`max_bars` 防条目过密 |
| | `box_compare(data, x, y, hue=None, showpoints=False)` | 长表 | 并排箱线 + 抖动点 |
| | `radar_compare(data, category, series, value, normalize=True, ci=None)` | 长表；可选置信界 | Min-Max 归一 + 基准圈 + 半透明填充 |
| | `radar_facets(data, category, series, value, max_series=6)` | 方案 × 指标长表 | 每方案一个小雷达，指标跨方案共用 0–100 标尺 |
| | `radar_delta(data, category, series, value, baseline)` | 方案 × 指标长表 + 基准名 | 相对基准的偏离；原点下移使负差值向内而非翻到对侧 |
| | `radar_array(data, category, series, value, condition)` | 方案 × 指标 × 场景长表 | 行=场景、列=方案，每格一幅画像；4 列以上自动加宽画幅防标签互压 |
| | `radar_matrix(data, category, series, value, cluster)` | 方案 × 指标长表 + 指标簇列 | 每簇一幅小雷达、面板内叠方案；不足 3 项指标的簇跳过 |
| | `radar_band(data, category, series, value, qlo=25, qhi=75)` | 每个 (方案, 指标) 有重复观测 | 中位数 + 分位带；归一化时上下界共用 min/max，带宽不失真 |
| | `box_annotated(data, x, y, pairs=None, control=None)` | 长表，每组 ≥3 | Mann-Whitney U + Bonferroni 校正，连线标显著性 |
| | `raincloud(data, x, y, hue=None)` | 长表 | 左半核密度 + 中央箱线 + 右侧抖动点 |
| | `waterfall(labels, values, start)` / `pareto(labels, values)` | 序列 | 贡献累加 / 累计占比右轴 |
| 时序变化 | `line_band(data, x, y, ylo=None, yhi=None, hue=None, marks=[])` | 长表 | 曲线 + 置信带 + 拐点引线标注 |
| | `sensitivity_sweep(data, x, y, by=None, label_map=None)` | 长表 | ±10%/±20% 参数扫描多面板 |
| | `acf_pacf(series, lags=20, alpha=0.05)` | 一维序列 | 双面板 + 95% 置信带 |
| 动态时序 | `seasonal_decomposition(data, x, y, period=12)` | 长表 ≥2 个周期 | 观测+趋势 / 季节 / 残差三面板 |
| | `changepoint_line(data, x, y, max_points=2)` | 长表 | 二分变点 + 分段拟合线，最多 2 个标注 |
| | `stage_heatmap(data, x, y, value, bins=12)` | 时间/序量 × 分组 × 值 | Hovmöller 式阶段演化，色条读数不逐格标值 |
| | `evolution_snapshots(data, group, y, value)` | 分组 × 截面 × 值 | 小多图，横轴尺度全图统一 |
| 不确定性 | `fan_chart(data, x, center, bands=[(lo,hi)])` | 分位数长/宽表 | 嵌套扇形区间 + 中心预测 |
| | `ensemble_spread(data, x, y, member=...)` | 成员长表或 T×M 矩阵 | 成员细线 + 均值 ±1 SD，最多 12 条成员线 |
| | `forest_ci(data, category, value, lo=None, hi=None)` | 长表 | 点估计 + 95% CI + 参考线，不给 lo/hi 时按组标准误算 |
| | `tornado(data, label, low, base, high)` | 四列扰动表 | 蓝/橙语义色的单参数影响排序 |
| | `exceedance_curve(values, thresholds=[])` | 一维数组 | Weibull 超越概率，可选对数纵轴 |
| 分布关系 | `scatter_fit` / `hist_kde` / `qq_plot` | 长表或数组 | 拟合带 / 密度 / 正态性 |
| 热力矩阵 | `heatmap_matrix(data,x,y,value)` 或 `matrix=2D` | 长表或矩阵 | 色条 + 格内标注（默认 2 位小数） |
| | `corr_heatmap(data, cols=None, mask_upper=False)` | DataFrame | 色盲安全 RdBu_r，可选隐藏上三角 |
| | `confusion_matrix(y_true, y_pred, normalize=False)` | 标签数组 | 分类结果矩阵 |
| 空间分布 | `grid_field(lon, lat, value, contour=True, max_labels=8, coast=None)` | 1D 或 meshgrid | 伪彩 + 等值线 + 色条；等值线只标少数几条防压字；无 geopandas 依赖 |
| | `scatter_map(data, lon, lat, value/size/hue, basemap=True, country=None, crs=None)` | 经纬度长表 | 离线国家/省州底图；CRS 可投影，数值/尺寸/分组映射 |
| | `choropleth_map(data, region, value, level='countries', country=None, crs=None)` | 区域名 + 数值长表 | Natural Earth 名称匹配 + 区域填色；失配告警、全失配报错 |
| 关系网络 | `network_graph(nodes, edges, group, weight)` | 节点表 + 边表 | 节点大小映射度、边宽映射权重 |
| | `flow_diagram(flows, source, target, value)` | 三列流表 | 贝塞尔色带桑基图 |
| 扩展：构成 | `stacked_bar(data,x,cols,normalize=False)` / `stacked_area(...)` | 宽表构成列 | 堆叠柱 / 面积，可 100% 堆叠 |
| 扩展：贡献 | `signed_bars(labels, values)` | 序列 | 正负柱，蓝/橙语义色 |
| 扩展：分布 | `violin_compare(data,x,y,hue)` / `swarm(...)` / `ridge(...)` | 长表 | 小提琴 / 蜂群 / 峰峦 |
| 扩展：矩阵 | `pair_matrix(data, cols, hue)` | DataFrame | 下三角散点 + 对角密度，返回 axes 矩阵 |
| 扩展：多维 | `parallel_coords(data, cols, hue)` | 宽表 | 全表归一化后折线对比（避免组归一化退化） |
| 扩展：占比 | `treemap(labels,values)` / `sunburst(labels,parents,values)` / `funnel(...)` | 序列 | 树图 / 两层旭日 / 漏斗 |
| 扩展：文本 | `wordcloud(data, word, weight=None, agg='sum', max_words=60)` | 词项 + 权重长表，或 `{词: 权重}` | 确定性螺旋布局、词不重叠、字号 ≥8pt、放不下跳过并告警 |
| 扩展：三维 | `surface_3d(X,Y,Z, cmap, cbar_label)` | 网格或 1D 坐标 | 3D 曲面 + 色条 |
| 输出 | `style.save(fig, name, outdir, formats, dpi)` | Figure | PDF + 600 dpi PNG，返回路径列表 |
| 图注 | `style.add_caption(fig, text, number)` / `panel_labels(axes)` | — | `Figure N: ...` 与 `(a)(b)(c)` |
| 推荐 | `charts.profile_frame(data)` | DataFrame | 数据画像：列角色、基数、坐标列、是否含负值 |
| | `charts.recommend(data, intent, top)` | DataFrame + 意图 | 带 `reason` 的图型推荐，`rec.call()` 直接出图 |
| | `charts.chart_plan(data, intent, max_charts)` | DataFrame + 意图 | 「主图 + 互补辅助图」成图方案 |

---

## 5. 默认样式方案（`templates/mcm.json`）

| 项 | 默认值 | 对应论文特征 |
|---|---|---|
| 字体 | Times New Roman（中文回退 SimSun） | 两篇 O 奖论文正文/图内字体 |
| 刻度字号 | 10 pt；轴名 10.5；子图标题 11；图注 9 | 公开 O 奖图表规范 |
| 坐标轴线宽 | 1.2 pt；主色 1.6 pt；标记 4 pt | 同上 |
| 网格 | y 向，alpha 0.25，位于图形下层 | 保证多曲线仍可读 |
| 边框 | 去上、右边框；图例无边框 | 期刊/O 奖通用清爽版式 |
| 图幅 | `column` 8.0×6.5 cm；`full` 16.5×9.0 cm；另有 square/tall | LaTeX 正文宽 6.5 in |
| 分类色 | 深蓝 `#2B5C8A` → 琥珀 → 青 → 紫 → 金 → 灰蓝，8 色循环 | 排序柱深蓝 + 相邻高色差，避开红绿对撞 |
| 语义色 | 正/负 = 蓝/橙，高亮 = 砖红 | 贡献分解不依赖红绿 |
| 流程色 | 薄荷 `#CFF0E9` / 蜜桃 `#FEEBD0` / 天蓝 / 粉 | 2025C Figure 1 实测主色 |
| 顺序色图 | `YlOrRd`（AIC、参数扫描） | 2025C Figure 7 同类 |
| 发散色图 | `RdBu_r`（相关矩阵），`RdYlGn` 由 warm 预设提供 | 色盲安全优先，论文风格可选 |
| 热力标注 | `.2f`（可覆盖） | 收敛 O 奖论文中 6 位小数的无效精度 |
| 输出 | PDF（TrueType 嵌入）+ 600 dpi PNG | 评审系统兼容 + 矢量可编辑 |

**预设**：`mcm`（默认）、`gray`（打印/灰度安全）、`warm`（更贴近论文暖色热力）、`presentation`（答辩大字号）、`okabe`（Okabe-Ito 色盲安全）。

---

## 6. 输入输出约定

1. **输入**：DataFrame 长表优先；支持 dict / ndarray；列名通过参数显式指定，不用位置猜。
2. **只读**：函数内部 `copy()`，不改传入数据；重复键按均值聚合，不静默剔除不利样本。
3. **返回**：一律 `(fig, ax)`；多面板返回 `axes` 数组；不落盘、不 `show()`。
4. **落盘**：只有 `style.save()` 写文件，返回**路径列表**；文件名用英文。
5. **样式**：`style.use()` 一次设定全篇生效；未调用时图型函数自动兜底默认样式。
6. **图注**：`add_caption()` 自动为短图幅预留底部空间；`save()` 把图注纳入 bbox。
7. **可复现**：网络布局、抖动点固定 `seed`，同一份数据两次出图一致。

---

## 7. 图表特征 → 库实现对应关系

| O 奖论文特征 | 本库落点 |
|---|---|
| Our Work 流程图按 Task 分色 + 图例 | `workflows.workflow_diagram(stages)`，默认便签色来自实测色值 |
| 思维导图/概念图 | `workflows.mindmap()`，贝塞尔连线 |
| 排序深蓝横条 + 误差棒 | `charts.ranking_bar()` |
| 多曲线 + 置信带 + 拐点标注 | `charts.line_band(marks=...)` |
| ±10%/±20% 灵敏度面板 | `charts.sensitivity_sweep(label_map=...)` |
| ACF/PACF + QQ 残差诊断 | `charts.acf_pacf()` / `charts.qq_plot()` |
| 季节项与趋势分离 | `charts.seasonal_decomposition()`（居中滑动均值 + 相位中心化） |
| 结构性转折定位 | `charts.changepoint_line()`（二分变点 + 分段拟合） |
| 分组—时间演化格局 | `charts.stage_heatmap()` / `charts.evolution_snapshots()` |
| 预测区间逐期变化 | `charts.fan_chart()`（q10/q50/q90 列名语义识别） |
| 多模型分歧 | `charts.ensemble_spread()`（成员细线 + 均值带） |
| 效应量 + 置信区间 | `charts.forest_ci()`（无现成界值时按组标准误计算） |
| 单参数扰动排序 | `charts.tornado()` |
| 风险阈值与超越概率 | `charts.exceedance_curve()` |
| AIC 热力图（色条 + 标注） | `charts.heatmap_matrix(cmap='YlOrRd', colorbar=True)` |
| 相关矩阵（绿强红弱） | `charts.corr_heatmap(cmap='RdBu_r'/RdYlGn)` |
| 经纬度伪彩 + 等值线 | `charts.grid_field()` |
| 站点属性地图 | `charts.scatter_map()` |
| 因素传导/流向 | `charts.network_graph()` / `charts.flow_diagram()` |
| 多维归一化雷达 + 基准圈 | `charts.radar_compare(normalize=True, baseline=100)` |
| 贡献分解/主次排序 | `charts.waterfall()` / `charts.pareto()` |
| `(a)(b)(c)` 多面板 + `Figure N:` 图注 | `style.panel_labels()` / `style.add_caption()` |
| 全篇字号/线宽/配色一致 | `config.py` 单一事实源 + `templates/*.json` |

---

## 8. 快速开始

```bash
# 一次性安装（可跳过，用 PYTHONPATH 亦可）
pip install -e .
# 可选后端：pip install -e '.[tools,ml,geo]'
#   tools → pymupdf / pillow（PDF 抽取与审查）
#   ml    → scikit-learn（backend="ml" 推荐器）
#   geo   → geopandas / pyogrio / pyproj（离线底图、真实 CRS 投影、区域填色）

# 跑通 18 张核心图型 + 14 张扩展图型
python examples/quickstart.py
python examples/extra_figures.py

# 离线地图：省界散点、Albers 州级填色、Robinson 世界填色
python examples/spatial_demo.py

# 全量回归（推荐入口，自动发现 tests/ 下全部用例，不需要 pytest）
python tests/run_all.py
python tests/run_all.py --only spatial    # 只跑地理相关
python tests/run_all.py --list            # 只列用例清单

# 冒烟测试（也可单独跑）
python tests/test_smoke.py

# 图型推荐 + 自动审查端到端（推荐 → 出图 → 体检）
python examples/recommend_demo.py
python tools/figure_audit.py --script examples/quickstart.py

# 真实数据集跑推荐器（数据根目录可用 MCM_REALDATA 覆盖）
python examples/realdata_recommend.py
python tools/figure_audit.py output/realdata

# 论文 PDF → 逐页缩略图总览（检索/核对图表页，可选依赖 pip install -e '.[tools]'）
python tools/pdf_contact_sheet.py paper.pdf --outdir output/scan --scale 0.6

# 从论文 PDF 挖配色/字号/图幅统计（路径 A）
python tools/style_extract.py "papers/*.pdf" \
    --out output/mined/style_report.json --template templates/mined_from_papers.json
```

```python
from mcmplot import style, charts, workflows

style.use("mcm")                       # 或 style.use("templates/gray.json")
fig, ax = charts.ranking_bar(df, "Country", "Medals", error="SD", highlight=1)
style.add_caption(fig, "Top countries by predicted medals", number=1)
paths = style.save(fig, "fig01_ranking", outdir="output")   # ['...pdf', '...png']
```

队友协作：只传 `templates/mcm.json`，对方 `style.use("mcm.json")` 即可得到同一套图风。

---

## 8.5 与本地 plot_bank 的结合

`plot_bank`（`C:\Users\21001\WorkBuddy\2026-11-09-17-44-09\plot_bank\`）是科研线专用库，
本库**独立可分发、不依赖它**，但吸收了其中三类可泛化能力：

| plot_bank 的能力 | mcmplot 的落点 | 泛化方式 |
|---|---|---|
| `data.py` 统一数据入口、BOM 兼容、只读不改数 | `mcmplot/io.py` | 去掉 RUSLE 主链绑定；路径由 `MCM_DATA_DIR` 覆盖，默认当前目录 `data/` |
| `rusle.py`「负面结果必须可见」：多方法独立纵轴、排序矛盾原样展示 | `charts/method_consistency_panel()`、`rank_disagreement()` | 抽象成方法×类别×数值的长表输入，适用任意多模型对比 |
| `anchor_panel` / `geocp_panel` 双指标（精度 vs 覆盖率、格局 vs 量级） | `charts/dual_metric_bars()` | 双轴柱线组合，可加参考线 |
| `charts.py` 的 `facet_panel` / `joint_scatter` / `kde_dist` | `charts/extra.py` 同名函数 | 用 matplotlib 原生实现，不依赖 seaborn 的 FacetGrid 返回值 |
| `style.save()` 约定（PDF + 600 dpi PNG、返回路径列表、英文文件名、`pdf.fonttype=42`） | `style.save()` | 直接沿用 |
| `rusle.py` 专用图（contrib_* / three_way / geocp 等） | **不搬** | 绑定具体研究线数据，仍用 `plotlib.rusle` |
| MATLAB 精选层与 vendor 原始模板 | **不搬** | 同一篇论文不混用 Python/MATLAB 图；vendor 有已知硬伤 |

**红线（沿用 plot_bank）**：数值只读不改、负面结果必须画出来、同一篇论文一套样式、
统一 `style.save()` 落盘。新增 `io.py` 只做读取，不做清洗或筛选。
运行 `python examples/integration_demo.py` 可一次看到上述全部集成能力的产出（6 张图）。

---

## 8.6 数据驱动的增强（路径 A + 规则版 B）

不训练模型，用两条可复核的路径让库随数据变好。

### 8.6.1 路径 A：从 O 奖论文挖样式统计

`tools/style_extract.py` 直接读 PDF 绘图指令与文本 span，不做主观审美判断：

```bash
python tools/style_extract.py "papers/*.pdf" \
    --out output/mined/style_report.json \
    --template templates/mined_from_papers.json --top 18
```

| 统计项 | 来源 | 用途 |
|---|---|---|
| 配色 | 矢量绘图指令（`get_drawings`）为主，位图插图像素为辅 | 候选分类色 |
| 字号 | 文本 span 的 `size`（正文 / 图内小字分开看） | 字号校准 |
| 图幅比例 | 嵌入图片的 `rect` | 通栏/半栏比例 |

**颜色按量化桶跨论文复现度排序**，不是精确 hex 像素计数——后者会让各篇论文微调的近白底色霸榜，真正通用的图表色反而被淹没。模板生成时再按"至少过半论文用过 + 饱和度/明度达标"过滤。

**实测结论（25 篇 2025 O 奖论文 + 2024A，650 页）**：

- 图表几乎全是**位图嵌入**：矢量绘图色总量极少（单篇最高仅数十像素），说明"从论文挖矢量配色"这条路在美赛样本上走不通；
- 跨论文复现度最高的是**浅色系**（25/25 篇都出现的 `#C1E5F5` 类浅蓝/浅青底色），这些是插图与流程图的底，不是分类色；
- 正文 12 pt、图内 8–11 pt，与本库 `base_size=10 / label_size=10.5 / title_size=11` 一致；
- 插图宽高比中位数 0.773。

因此 `templates/mined_from_papers.json` 保留为**带来源标记的候选模板**（`_provenance` 记录论文数、页数、过滤条件），**不覆盖人工预设** `mcm`——实测证据不足以推翻人工色板。

### 8.6.2 路径 B（规则版）：图型推荐器

`mcmplot/charts/recommend.py` 用可读规则从数据画像推出图型，**每条推荐都带 `reason`**，可以逐条反驳：

```python
from mcmplot import charts

prof = charts.profile_frame(df)          # 列角色：数值/类别/时间/坐标/ID
recs = charts.recommend(df, intent="compare", top=5)
for r in recs:
    print(r.name, r.score, r.reason)
    fig, ax = r.call()                   # 建议可直接出图

plan = charts.chart_plan(df, intent="compare", max_charts=3)
```

| 能力 | 说明 |
|---|---|
| `profile_frame` | 推断数值/类别/时间列、经纬度列、ID 列、基数、是否含负值、时间是否单调 |
| `recommend(data, intent)` | 规则命中 → 打分 → 排序；`intent` 取自 `INTENTS`（compare / trend / dynamic / distribution / relationship / composition / ranking / geography / flow / hierarchy / uncertainty / consistency / clustering / grid / prediction，共 15 个） |
| `chart_plan(data, intent)` | 组「主图 + 互补辅助图」，按图型家族去重，避免一组图重复表达同一件事 |
| `Recommendation.call()` | 按建议参数直接调用图型函数 |
| 聚合感知 | 一个类别对应多行时，排名类/双指标类建议自动先按类别聚合（否则每行一根柱，标注互相压字） |

规则来自图型函数的真实签名与已知适用条件、数据结构→图形语法的对应关系、论文插图惯例（相关性图必须配分布诊断、排名必须配 Pareto 累计线）。留了 `backend` 接口，未来可换成训练出来的分类器而不改调用方。

### 8.6.3 配套：图表质量自动审查

`tools/figure_audit.py` 把此前靠人眼做的渲染复核规则化：

```bash
# 审查已落盘的 PNG（分辨率 + 空白 + 边缘墨迹），路径可为文件或目录（目录会递归扫描）
python tools/figure_audit.py output/quickstart/*.png --out output/mined/audit_png.json
python tools/figure_audit.py output --out output/mined/audit_png.json

# 审查一个示例脚本创建的每一张图（压字/遮挡/越界/轴标签，最精确）
python tools/figure_audit.py --script examples/quickstart.py
```

**两种模式查的不是一回事，别混用口径**：传目录/PNG 只做 `audit_png`（分辨率、空白、边缘墨迹）；只有 `--script` 才做 `audit_figure`（几何 + 语义）。所以"某目录 N/0/0"是 PNG 级结论，**不代表图层级也干净**。

| 检查 | 级别 | 判据 |
|---|---|---|
| `blank` | error | 无可见数据元素 |
| `overlap` | error | 注释文字两两相交（重叠 > 阈值） |
| `text_over_line` | warn | 注释被折线/误差棒穿过（按线段求交，认 `LineCollection` 误差棒，跳过不可见占位线） |
| `text_over_data` | warn | 注释压在柱/面片等实体图元上（图元内部居中标注豁免） |
| `legend_cover` | warn | 图例**文字**被实体填充（柱/面片）压住；线条擦边记 info |
| `tick_crowded` | warn | 同一坐标轴内刻度标签压字（左右轴不互判） |
| `clipped` | warn | 文字 >3% 落在画布外（画布按 tight bbox + `pad_inches` 换算，避免误报） |
| `missing_axis_label` | warn | 数值轴缺 `xlabel`/`ylabel`（类别轴、色条轴、`axis("off")` 豁免） |
| `tiny_font` | warn | 字号低于 8 pt（印刷可读下限，`--min-font` 可调） |
| `edge_ink` | warn | PNG 四边 2 px 内非白占比 >0.002，即内容贴边被裁（`audit_png` 级） |
| `dpi` | warn | PNG 分辨率不足 300 dpi |

审查基于 artist 的**真实渲染几何**（折线顶点、散点坐标），不是粗略 bbox，否则"整条线的 bbox 与图例相交"会大量误报。注释量的是 `Text.get_window_extent`，不含 Annotation 的引线箭头。

图型可以显式声明豁免：`ax._mcm_no_axis_labels`（非直角坐标图）、`ax._mcm_skip_axis_labels = {"ylabel"}`（分面/矩阵只在外圈标量纲）、`ax._mcm_text_is_data`（词云等整图文字即数据）、`t._mcm_label_on_data`（单条文字是设计意图，如等值线 inline 标注、柱内数值）。

**这套审查在本次工作中抓出并修复的缺陷**见第 9.2 节；2026-12-02 补三条硬检查后，全库 89 张示例图图层级做到 **0 error / 0 warn**（见 9.5）。

---

## 9. 实测验证（2026-11-28 ~ 11-29）

- `examples/quickstart.py`：18 张核心图全部生成，PDF 均为 1 页，PNG 为 600 dpi。
- `examples/extra_figures.py`：14 张扩展图；`examples/integration_demo.py`：6 张集成能力图。
- `tests/run_all.py`：统一回归入口，69 个用例一次跑完（含 `test_audit_p0.py` 的 15 项审查器契约、`test_validation.py` 的 4 项验证图契约、`test_tradeoff.py` 的 7 项 P3 契约）；`tests/test_smoke.py` 覆盖配置往返、65 个图型入口、IO 契约、落盘契约。
- 渲染层目视复核：图注与坐标标签无重叠，图例无遮挡，网络/雷达/桑基图无空白图。

### 9.1 路径 A + B 规则版（2026-11-29）

- **样本扩充**：下载 2025 年 6 题各 4 篇 O 奖论文共 24 篇 + 2024A，合计 **25 篇 / 650 页**，存 `_research_mcm/papers/`。
- **抽取**：25 篇全部扫描成功（矢量色 + 位图色 + 字号 + 图幅比例）；统计口径两次修正——先改按精确 hex 像素计数（浅白底色霸榜）→ 再改按量化桶跨论文复现度（得到 25/25 篇的复现分布）。
- **结论**：O 奖论文的图表**几乎全是位图嵌入**（矢量绘图色单篇仅数十像素），"从论文挖矢量配色"在本样本上不可行；复现度最高的是浅色底而非分类色。`templates/mined_from_papers.json` 保留为带 `_provenance` 的候选模板，**不覆盖人工预设**。字号实测（正文 12 pt / 图内 8–11 pt）与现有预设一致。
- **推荐器**：`charts/recommend.py` 落地，`profile_frame` / `recommend` / `chart_plan` / `Recommendation.call()` 可用；未知 intent 抛 `KeyError` 而非静默返回；一个类别多行时自动聚合后再推荐。
- **审查器**：`tools/figure_audit.py` 落地，四组示例共 **46 张图**审查结果 **0 error / 0 warn**（另 49 张已落盘 PNG 的 DPI/空白审查同样 0 问题，46 个 PDF 均 1 页）；反向验证灵敏度（人造缺陷图能报出 legend_cover / overlap / blank 三类）。

### 9.2 审查器抓出并修复的 7 个真实缺陷

| # | 缺陷 | 根因 | 修复 |
|---|---|---|---|
| 1 | 排名图把"一个类别多行"的每一行都画成一根柱，200 根柱 + 200 个数值标注互相压字 | `ranking_bar` 假定「每行一实体」，无聚合 | 新增 `agg` 参数（默认按类别取均值），并对多行数据自动聚合 |
| 2 | 60 条目的排名图完全不可读（条形被压成细线、刻度标签叠压） | 固定画幅高度 + 逐条数值标注 | 新增 `max_bars`（默认 30 条，超出则截断、关标注、收缩刻度字号），画幅高度按条目数自适应 |
| 3 | 双指标图 200 根柱 + 200 个标注叠压成一团 | 同上，`dual_metric_bars` 无聚合 | 新增 `agg` 参数，重复类别先聚合 |
| 4 | `ranking_bar(error="SD")` 的误差棒**从未生效** | `utils.as_long()` 只保留 x/y 两列，把 error 列静默丢弃 | `as_long` 新增 `extra` 参数保留误差列；`ranking_bar` 补齐 `'sd'/'se'` 语义（此前只有列名生效，且列名也因丢列而失效） |
| 5 | 等值线图 12 条线的标签密集互压，整图不可读 | `grid_field` 对所有等值线逐条 `clabel` | 只标前 `max_labels`（默认 8）等距等值线，`inline_spacing=6` |
| 6 | 帕累托图图例压在最后一根柱上 | 图例用 `loc="lower right"`，落在数据区内 | 图例移到坐标区上方居中，柱状图留顶部 18% 空白，标题下移让位 |
| 7 | 堆叠柱/面积图图例压住第一根柱，图例文字叠在色块上 | `stacked_bar`/`stacked_area` 用默认 `legend_loc="best"`，落在数据区内 | 图例移到坐标区上方居中横排，堆叠柱留顶部 16% 空白 |

> 缺陷 4 是**长期潜伏**的问题：`error="SD"` 这个用法在文档里写了、示例里用了，但实际一直画不出误差棒。已补回归测试 `test_errorbar_contract`。

### 9.3 审查器自身的三次修正

审查器首版有误报与漏报，均已修正并加了反向验证：

1. **空白误判**：`scatter_map` 的点集 artist（`PathCollection`）无包围盒，被判成空白图 → 改为按"是否有数据点"判定。
2. **出界比例算错**：算的是 bbox 并集面积而非超出面积，出现 182636% 这类离谱数值 → 改为「自身面积 − 与画布交集」。
3. **图例遮挡误报**：折线的整体 bbox 必然与左上角图例相交 → 改为按**真实几何**（折线顶点 / 散点坐标）判断，且只比较图例**文字**区域；线条擦边降级为 info，实体填充压文字才是 warn。
4. **刻度压字误报**：左右双轴的刻度标签被拿来互判 → 改为只在同一坐标轴内比较。

审查工具自身的"figure 已关闭后取不到 artist"问题，通过包装 `plt.close` 在**关闭前**完成审查解决；`recommend_demo` 因 `if __name__ == "__main__"` 保护未被加载执行，改为显式补调 `main()`。
- 代码整理（同日完成）：`_research_mcm/contact.py` 一次性脚本提升为 `tools/pdf_contact_sheet.py` CLI；清理各模块未使用导入与失效参数（`scatter_fit` 的 `ci`、`distribution` 的空 `**kwargs`）；AST 复查无未使用导入，冒烟测试与 18 张示例复跑通过。
- 扩展图型（同日）：从 `plot_bank` 已验证图型中补齐 12 类（堆叠柱/面积、正负柱、小提琴、蜂群、成对矩阵、峰峦、平行坐标、树图、漏斗、旭日、3D 曲面），示例 13 张；渲染复核发现并修复两处缺陷——平行坐标按 hue 分组后归一化退化为 0.5（改为全表归一化）、column 短图幅 xlabel 与图注重叠（`add_caption` 按图高自适应边距）。
- plot_bank 集成（同日）：新增 `io.py`（只读数据入口）与 `charts/diagnostics.py`（多方法一致性、排名分歧、双指标诊断）；`extra.py` 补 `facet_panel`/`joint_scatter`/`kde_dist`；集成演示 6 张图全部生成并通过渲染复核（修复双指标图图例遮挡柱形、右轴标注出界）。
- 已知边界：基础绘图不强依赖 geopandas/cartopy；安装 `geo` 可选依赖后，`scatter_map`/`choropleth_map` 使用随包 Natural Earth 50m 离线边界与 pyproj 真实 CRS 投影，无地理后端时明确告警并退回无底线图。50m 边界只作竞赛示意，正式中国地图须改用自然资源部标准地图并按规定保留审图号；中文字体缺粗体时 matplotlib 会回退到常规字重（不影响英文论文图）。

### 9.4 真实数据接入推荐器（2026-11-29）

`examples/realdata_recommend.py` 直接读取 plot_bank 的真实数据集（只读，不复制不清洗），
跑完画像 → 推荐 → `Recommendation.call()` 出图全流程。可用 `MCM_REALDATA` 覆盖数据根目录。

| 数据集 | 意图 | 画像要点 | 命中推荐 |
|---|---|---|---|
| `california_cities.csv` (482×14) | geography | 识别 `longd/latd`，`Unnamed: 0` 判为索引 | scatter_map（海拔着色 + 色标）、ranking_bar |
| `mpg_ggplot2.csv` (234×11) | compare | 15 个厂商、每行多记录 | ranking_bar（自动聚合）、dual_metric_bars、scatter_fit |
| `AirPassengers.csv` (144×2) | trend | date + value | line_band、hist_kde |
| `mpg_ggplot2.csv` | distribution | 5 数值 + 6 类别 | hist_kde、kde_dist、qq_plot |
| `mpg_ggplot2.csv` | relationship | — | scatter_fit、joint_scatter、pair_matrix |
| `california_cities.csv` | ranking | — | ranking_bar、pareto |

**14 条推荐全部可调用出图，0 失败；14 张 PNG 审查 0 error / 0 warn。**

本轮又抓出并修复 4 个数据层 / 渲染层缺陷：

| # | 缺陷 | 根因 | 修复 |
|---|---|---|---|
| 1 | CSV 的 `Unnamed: 0` 被当成数值变量，占据相关性/着色推荐的首位 | `profile_frame` 只按 dtype 分类，不识别索引列 | 新增 `_is_index_like`，`FrameProfile.index_like` 字段；索引列留在原表但不进 `numeric` |
| 2 | `mpg` 的 `year`（1999–2008）被 `y` 模糊命中成纬度，`cyl` 也被误判 | `_guess_coord` 只匹配列名，且 `y` 子串命中 `year`/`cyl` | 列名 + 物理范围双重判据（纬度 ±90、经度 ±180）；单字母候选要求非字母边界；时间列不参与模糊匹配 |
| 3 | 多列数据请求 `distribution` 意图时推荐落到 ranking_bar/scatter_fit | 分布图规则要求「单数值列且无类别列」，候选全空；`kde_dist` 列在意图表里却无任何规则生成 | 有数值列即生成 hist_kde/kde_dist/qq_plot；`kde_dist` 补齐规则，附列名 xlabel |
| 4 | 15 个厂商的双轴柱线图 X 轴文字与数值标注严重叠字；数值着色的地图没有色标 | `dual_metric_bars` 无条件逐点标注、不旋转长标签；推荐器未传 `colorbar` | 类别 >10 时增高画幅、关闭逐点标注、旋转 X 标签；scatter_map 推荐带 `colorbar=True` |

> 缺陷 4 中 X 轴叠字是**审查器漏报**（`tick_crowded` 只查同轴刻度、不查数值标注），靠逐图目视复核发现。
> 这提示自动审查不能替代目视复核。相关契约已写入 `test_realdata_recommendation_fixes`。

### 9.5 A / B / C 三条增强路径的落地（2026-11-29）

#### A：数据驱动增强的边界确认

- 新增 `tools/chart_frequency.py`：从 PDF 图题抽取关键词做图型词频统计，输出 `output/mined/chart_frequency.json`。
- **实测覆盖率的硬约束**：24 篇 PDF 中只有 **4 篇有文本层**，其余是扫描件；43 条图题里 18 条无法按关键词判型。主类分布为 map 5 / line_trend 5 / cluster_pca 4 / distribution 4，样本集中在 2025F 网络安全题。
- 结论：图型频率只能作**候选证据**，不能外推为 O 奖论文总体分布。此前「图幅比例中位数 0.773」也被证实由位图插图主导，不能直接用来改图表画幅。
- 综合 A 的结论：**自动挖配色、自动挖图幅、自动挖图型频率三条都受样本形态限制**，可信的部分只有字号（8–11 pt）与「论文图表以位图为主」这个事实。

#### B：规则蒸馏分类器（可选后端）

- 新增 `tools/train_recommender.py`，标签来自规则版 `recommend()` 的 top-1 输出——**这是蒸馏，不是让模型学新审美**，上限由规则版决定。
- 样本：12 份真实 CSV + 25 张结构受控合成表 × 13 意图 = 467 条；31 维特征（画像 18 + 意图 one-hot 13）；留出 25%。
- 第二轮加特征：规则里决定「分组柱 vs 排名 vs 帕累托」的是类别基数落在哪一档，原先用 `max_cardinality` 会把 200 行 ID 和 15 类厂商混为一谈。补 `n_cat_lowcard/midcard/highcard`、`cat_card_ratio`、`n_dup_cat` 后，`compare` 从 0.60 提到 0.70，整体仍 0.897。
- 试过「意图外候选扣 0.5 分」以消除同分字母序，整体从 0.897 跌到 0.829（`trend` 掉到 0.545），已回退。**默认规则版不动，新特征只用于 ML 后端。**
- 结果（见 `output/mined/recommender_benchmark.json`）：

| 模型 | 留出集准确率 |
|---|---|
| 决策树（max_depth=7） | **0.897** |
| 随机森林（120 树） | 0.829 |
| 基线：按意图取众数图型 | 0.479 |

- 分意图看：`geography`/`ranking`/`hierarchy`/`distribution` 达 1.00；`compare` 0.70、`composition` 0.67。`composition` 的错例是「同分按字母序」这类隐含决策（pareto 4.0+2 与 scatter_map 6.0 打平），决策树学不会也不该学，属于蒸馏的固有边界，不是规则缺陷。
- 决策树模型存 `templates/recommender_model.joblib`，接入 `recommend(..., backend="ml")`。预测图型被提到首位并标注 `[ML 蒸馏预测 ...]`，其余候选与 `reason` 仍来自规则，可解释性不变。找不到模型时抛 `FileNotFoundError`，不静默回退。
- **默认仍用规则版**：模型增益来自规则边界的快速逼近，不是新的制图知识；`compare`/`composition` 的短板应回去修规则。

#### C：Agent Skill（不微调模型）

- 项目级技能 `.workbuddy/skills/mcmplot/SKILL.md` 落地，替代"训练会调 API 的小模型"这条高成本路径。
- 内容含：触发条件、库位置与解释器、9 条硬约束、5 步标准工作流、API 速查、图型清单（随版本同步，当前 65 个）、3 套 few-shot（相关/地理/时序）、已踩过的坑、审查命令、A/B/C 现状。
- 与 `academic-plotting` 分工：科研论文走 plot_bank，竞赛论文走 mcmplot。

#### 收尾回归与新增修复（同日）

A/B/C 完成后做全量回归，审查器又抓出两个密集轴问题并修复：

| # | 缺陷 | 根因 | 修复 |
|---|---|---|---|
| 8 | `line_band` 画 144 个月度数据时，X 轴 144 个日期标签挤成黑条 | 无任何刻度抽稀 | 唯一值 >12 时用 `MaxNLocator(nbins=8)` 并旋转 25° |
| 9 | Pareto 推荐对 482 个城市画 482 根柱，标签完全不可读 | 推荐器没传 `top`，图型默认画全量 | 推荐 `top=min(12, n)`——帕累托本意就是「关键少数」；>10 类自动旋转 32° |

同时修正审查器两处误判：

- `twinx()` 副轴带着一份未旋转的重复 X 标签，同一组标签被判两次；按「轴 + 标签文本序列」去重后消除。
- 旋转标签的轴对齐外接框必然相交，无法可靠判断是否真压字；**旋转标签不再参与自动 tick_crowded 判定**，改由目视复核。这是自动审查的明确边界，不是漏报掩盖。

当时六组示例（18 + 13 + 6 + 12 + 14 + 4）共 **67 张图，0 error / 0 warn**；落盘 PNG 审查 67 张同样 0 问题；冒烟测试新增 `test_ml_backend_contract` / `test_dense_axis_contract` 全过；`py_compile` 全过；AST 未使用导入 0。当前十三组示例共 96 张，见第 13–24 节。

### 9.6 打包与资源分发修复（2026-11-29）

发现并修复一个会导致**安装后功能失效**的工程缺陷：

- **问题**：`pyproject.toml` 没有声明 `templates/` 为包数据。构建 wheel 后实测只有 22 个条目、0 个模板文件。pip 安装后 `style.use("templates/mcm.json")` 与 `recommend(..., backend="ml")` 都会因找不到资源而失效。
- **修复**：
  1. 模板与模型复制到 `mcmplot/templates/`（随包分发），项目根 `templates/` 保留供源码运行。
  2. `pyproject.toml` 加 `[tool.setuptools.package-data]`（`mcmplot = ["templates/*.json", "templates/*.joblib"]`）与 `ml = ["scikit-learn>=1.3"]` 可选依赖组。
  3. 新增 `mcmplot/resources.py` 的 `resource_path()` / `resource_names()`：包内 `templates/` → 项目根 `templates/` → 调用方路径，找不到返回 `None`，不静默猜值。
  4. `style.use()` 以 `.json` 结尾时走资源解析；`backend="ml"` 未给路径时自动解析包内模型。
- **验证**：构建 wheel 后含 7 个模板资源；用 `pip install --target` 装到临时目录、脱离源码树（`cd /tmp`）运行，资源列表完整、`style.use("templates/mcm.json")` 正常、`backend="ml"` 正常出结果。临时构建产物已清理。
- 冒烟测试新增 `test_packaged_resources` 固化该契约。

### 9.7 统一 CLI 入口（2026-11-29）

- **缺口**：5 个工具只能 `python tools/xxx.py` 调用，且需设 PYTHONPATH；pip 安装后完全没有命令入口。
- **修复**：
  1. 工具实现移入包内 `mcmplot/tools/`（5 个模块），根目录 `tools/*.py` 改为薄转发层，`python tools/xxx.py` 旧命令继续可用。
  2. 新增 `mcmplot/cli.py` 子命令分发：`audit` / `contact` / `extract` / `frequency` / `train` / `tune` / `feedback` / `docs` / `latex`；改写 `sys.argv` 后调用原工具 `main()`，不重复参数定义。
  3. `pyproject.toml` 注册 `[project.scripts] mcmplot = "mcmplot.cli:main"`。
- **验证**：`python -m mcmplot.cli --help` 列出 5 个子命令；`mcmplot.cli audit output/realdata` 与旧 `python tools/figure_audit.py output/realdata` 结果一致（14 targets / 0 error）。构建 wheel 确认包内含 5 个工具模块与 cli.py；隔离安装到临时目录后从 `/tmp` 运行子命令正常。
- 冒烟测试新增 `test_cli_contract`；临时构建产物已清理。

安装后的调用方式：

```bash
pip install -e '.[tools,ml]'
mcmplot --help
mcmplot audit output/figs
mcmplot contact paper.pdf --outdir output/scan
mcmplot train --data /path/to/csvs
```

### 9.8 文档一致性校验（2026-11-29）

- **问题**：README/SKILL 里容易散落「图型个数」「PNG 张数」「0.897/0.479」「4/24 文本层」这类数字，改代码后极易忘记同步。此前已发现并修正过 README 里 `output/recommend/` 少算、`tools/` 少列两个工具、项目结构未包含 `cli.py`/`resources.py`/`mcmplot/tools/`；校验器口径先后从「39 图型 / 61 PNG」更新到「56 图型 / 80 PNG」，现为「65 图型 / 96 PNG」（新增地理图型、三张地图示例、词云、模型验证四图、P3 权衡三图与五大湖示例三图）。
- **修复**：新增 `tools/check_docs.py`（同时入包、注册为 `mcmplot docs` 子命令），从源码与 `output/` 重新数一遍并对照文档：图型函数数、十三组示例 PNG 数量与总数、ML 样本/特征/准确率、论文文本层覆盖率、CLI 子命令是否都在 README 说明。不一致即非零退出，可接 CI。清单常量 `EXPECTED_CHARTS` / `EXPECTED_PNGS` 是单一事实源，计数模块清单必须覆盖全部图型模块（`tests/test_check_docs.py` 守着这条）。
- 校验器自身修了两处：`_find_root()` 逐级向上找 `pyproject.toml`（源码树在 `tools/`、安装后在 `mcmplot/tools/`，层数不同）；CLI 子命令改为动态读取，不再写死数量。
- 首跑即抓到 SKILL.md 未说明包内工具位置、README 缺 `docs` 子命令，均已补齐。
- 当前输出：`65 图型 + 3 工作流，96 张 PNG，ML 0.897/0.479（13 意图旧模型），论文 4/24 文本层，CLI 10 子命令`。

## 10. LaTeX 联动（2026-11-29）

### 10.1 能力边界

mcmplot 产出的 PDF 是**真矢量**（实测 25 条矢量路径、0 图片对象、Times New Roman 嵌入），
可直接 `\includegraphics`，缩放不失真。环境里 MiKTeX 25.12 + `ctex`/`xeCJK`/
`graphicx`/`booktabs`/`amsmath` 齐全，中文用 xelatex 编译验证通过。

### 10.2 新增模块与命令

- `mcmplot/latex.py`：
  - `FigureSpec` / `TableSpec` 数据类；`figure_block()` / `table_block()` 生成规范片段
  - `tex_escape()` 转义 `_ % $ & # { } ~ ^` 等特殊字符（实测 `line_band` 会触发 `Missing $ inserted`）
  - `build_paper()` 生成中文 ctexart / 英文 article 骨架
  - `compile_paper()` 多遍编译解析交叉引用；`check_pdf()` 用 PyMuPDF 校验页数/正文/矢量路径
  - `find_engine()` 定位引擎，支持 `MCM_LATEX_ENGINE` / `MCM_LATEX_BIN`
- `examples/latex_pipeline.py`：端到端演示（需求 1/2/4）
  真实数据 → `recommend` → 出图 → 生成 LaTeX 段落 → 编译 → 校验
- `templates/latex/paper_cn.tex` / `paper_en.tex`：可手改的论文骨架
- `mcmplot latex <tex>` 子命令：编译并校验已有 .tex

### 10.3 端到端实测

```
python examples/latex_pipeline.py
```

产出 `output/latex_pipeline/paper.pdf`：**3 页、885 字符正文、534 条矢量路径、0 问题**。

逐页目视复核：中文标题/摘要正常，3 张矢量图（时序折线、横向排名、带色标散点地图）完整嵌入，
三线表正常，`\ref` 交叉引用二次编译后正确。

### 10.4 踩过的坑

| 现象 | 原因 | 修复 |
|---|---|---|
| `Missing $ inserted`（表格 `line_band`） | 下划线在 LaTeX 数学模式有特殊含义 | `tex_escape()` 统一转义 |
| `Missing endcsname`（`\texttt{\includegraphics}`） | 命令在 texttt 参数里被展开 | 正文改纯文字描述 |
| 项目符号挤成一行 | LaTeX 单换行不产生新行 | 用 `$\\bullet$ ... \\\\` 显式断行 |
| 表格出现两次 | 同时传了 `tables=` 和写进 `sections` | 只在 `tables=` 传一次 |
| 交叉引用显示 `??` | 只编译一遍 | `compile_paper(passes=2)` |
| MiKTeX 首次编译卡住 | 后台自动装宏包 | 重试一次即可；避开 natbib 等额外包 |

## 11. 增强训练：从规则蒸馏走向外部反馈（2026-12-01）

### 11.1 最终目标

以 **O 奖论文插图水准**为北极星：图型选择贴合分析意图、零渲染缺陷、
出版级矢量图、可直接 LaTeX 嵌入。库本身不"得奖"，但产出必须达到该水准。

### 11.2 路径 1：论文图型频率先验（实测未通过，配置不落盘）

- 新增 `tools/tune_rules.py`（CLI `mcmplot tune`）：把 43 条论文图题词频
  压成 chart→权重，**只在近似同分区间内**做弱裁决；按数据文件切分训练/测试，
  留出集验证 alignment / intent_match，任一退化即不写配置。
- 实测：24 篇论文仅 4 篇有文本层，样本太薄。全网格候选要么无增益，
  要么把意图内的 `pareto`/`kde_dist` 换成意图外的 `scatter_map`（语义伤害）。
  收窄到 `mismatch_only` 后仍无改判。**结论：保留规则版原排序，不写配置。**
- 该工具保留为守卫：以后拿到更好的频率数据可重跑，不涨就不落盘。

### 11.3 路径 2：体检反馈闭环（主攻，真缺陷清零）

- 新增 `tools/audit_feedback.py`（CLI `mcmplot feedback`）：
  真实数据 × 全意图 → 推荐 → 实际出图 → `audit_figure` 审查，
  负样本分 `render`（压字/出界）、`call`（调用崩溃）、`intent_gap`（语义失配），
  并区分 `data_intent_mismatch`（数据缺列，预期行为，不算缺陷）。
- 基线：11 文件 × 13 意图 × Top2 = 263 次调用，**124 条负样本**。
- 修复后：**262 次调用 / 262 张图审查 / 0 error / 0 warn / 0 调用失败**，
  负样本降至 46 条且**全部是数据意图不匹配**，真缺陷归零。

| 轮次 | render | call | intent_gap | 数据意图不匹配 |
|---|---|---|---|---|
| 修复前 | 40 | 16 | 68 | 0（未区分） |
| 修复后 | **0** | **0** | **0** | 46 |

修掉的五个真 bug：

1. `confusion_matrix` 规则把基数=1 的字符串元数据列（`STATION`）当真值/预测列，
   传给只接受数值的 `to_array` 崩溃 → 加数值类型 + 取值空间一致 + 基数≥2 判据。
2. `corr_heatmap` 对 26 列矩阵逐格标数值，相邻注释重叠 60%+ → 边长 >10 时
   关闭逐格标注，改由颜色与色标表达。
3. `profile_frame` 把 `YYYYMMDD` 整数日期列（NOAA 的 `DATE=20140101`）当数值，
   trend 意图落到 `scatter_fit` → 新增 `_is_compact_date_col`（100% 可解析才认），
   并在推荐参数里转成真日期。
4. `flow`/`hierarchy` 显式意图下，`workflow_diagram`/`mindmap` 只有 3.0/2.5 分，
   打不过任何数据图 → 提到 8.0 并给可运行骨架（2 分支 × 2 叶 × 6 字符，
   避免长标签压字）。
5. `grid_field` 规则给散点经纬度生成候选，`pcolormesh` 需要 2D 网格而崩溃 →
   加规则格网判据（`lon_n × lat_n == n_rows`），散点数据不再给这条候选。

所有修复由 `test_audit_feedback_fixes` 固化。CLI 现 9 个子命令。

## 12. 聚类 / PCA 图族（2026-12-01）

### 12.1 缺口来源

已提取的 43 条 O 奖论文图题中，`cluster_pca` 出现 **4 次**，
仅次于 `map` / `line_trend` / `distribution`，而原图库 39 种图型里完全没有对应能力。
新增 `mcmplot/charts/clustering.py`：

| 函数 | 用途 |
|---|---|
| `pca_biplot()` | 标准 correlation biplot：样本归一到单位圆，载荷 = 变量与 PC 的相关系数 |
| `cluster_scatter()` | KMeans 分组 + 质心；已有分组标签时按 `hue` 画组均值；超过 2 维先 PCA |
| `k_selection()` | 双面板：肘部曲线 + 轮廓系数，自动标出最优 k |
| `dendrogram()` | 层次聚类树状图，样本 >12 时折叠尾部叶子 |

依赖 scikit-learn（可选）：`pip install mcmplot[ml]`；树状图只用 SciPy。
新增 `clustering` 意图与 `examples/clustering_demo.py`（4 张图，0 error / 0 warn）。

### 12.2 PCA 适用性判据（关键）

不是所有多列数据都该画 PCA。实测气象日值数据平均 |r|=0.11、前两主成分只解释
42--50%，双标图的载荷箭头挤成一团、标签压字 90%，画出来只是"看起来专业"的空图；
而 mpg 数据平均 |r|=0.53、解释 90.7%，biplot 才有信息量。

`_pca_applicable()` 满足其一才生成 PCA 候选：列间平均 |r| ≥ 0.25，或前两主成分解释率 ≥ 60%。
不满足时 `clustering` 意图改推 `k_selection` / `dendrogram`——它们能诊断"数据无结构"，
而不是硬造一张无信息的图。

### 12.3 体检反馈结果

| 轮次 | 调用 | render | call | intent_gap |
|---|---|---|---|---|
| 初版 | 282 | 15 | 0 | 0 |
| 角度贪心筛选 | 282 | 1 | 0 | 0 |
| 包围盒径向避让 + 适用性判据 | **282** | **0** | **0** | **0** |

剩余 50 条为 `data_intent_mismatch`（数据缺列，预期行为）。

### 12.4 踩过的坑

1. 载荷标签是用户注释，重叠 >30% 直接判 error。按角度贪心筛选（间隔 32°、距离 0.35）
   把共线变量压到只剩一个，15 → 1 条。
2. 文本宽度不同，角度筛选后 AWND/PRCP 仍重叠 37%。补一层真实 bbox 的径向避让，1 → 0。
3. 载荷公式写错：`components × sqrt(n-1)` 把箭头放大 40 倍，散点被压在原点。
   正确公式是 `components × sqrt(explained_variance)`（标准化数据下即变量与 PC 的相关系数）。
4. `ax.text` 不参与 autoscale，标签推到单位圆外会被判"注释出界 100%"，需显式扩轴。
5. 图内嵌图题与 LaTeX `\caption` 双重编号——示例脚本不调用 `add_caption`，图题统一交给 LaTeX。

`test_clustering_family_contract` 固化适用性判据与零缺陷；全量回归六组示例
67 张图 0 error / 0 warn。

## 13. 动态时序 / 不确定性图族（2026-12-01）

### 13.1 新增能力

前面已有 `line_band`（趋势+置信带）、`sensitivity_sweep`（参数扫描）、
`acf_pacf`（残差诊断），但论文里还有两类问题没有对应图型：**过程何时改变了**、**结论有多不确定**。
新增两个模块，共 9 个图型；图型函数总数从 43 增至 52，意图从 14 增至 15。

| 模块 | 函数 | 设计约束 |
|---|---|---|
| `charts/dynamic.py` | `seasonal_decomposition` | 居中滑动均值 + 相位中心化；至少两个完整周期，否则报错 |
| | `changepoint_line` | 二分搜索使段内 SSE 下降最多的切点；最多标 2 个点，密集时只画线 |
| | `stage_heatmap` | 时间/序量分箱 × 分组均值；不逐格标值，量级交色条 |
| | `evolution_snapshots` | 小多图共用横轴范围，避免各面板自适应让"增长"在视觉上消失 |
| `charts/uncertainty.py` | `fan_chart` | 只认 q10/q50/q90 或 `pred_lo/pred/pred_hi` 这类列名语义 |
| | `ensemble_spread` | 成员细线最多 12 条，离散度由 ±1 SD 带表达 |
| | `forest_ci` | 无现成上下界时按组均值 ±1.96 标准误计算 |
| | `tornado` | 只认 low/base/high 三元组，不拿三个无关指标假装扰动 |
| | `exceedance_curve` | Weibull plotting position i/(n+1)，阈值线最多两条 |

新增 `dynamic` 意图；`uncertainty` 偏好表补入 5 个新图型。`chart_plan` 为它们分配了
`trend` / `space_time` / `interval` / `effect` / `sensitivity` / `risk` 六个家族，
避免"主图+辅助图"里重复表达同一件事。

### 13.2 适用性判据与反例

- 分位数列名必须带语义：`_fan_columns()` 从 `p10/p50/p90`、`q25/q75` 或 `pred_lo/pred/pred_hi` 配对。
  气象表的 `TMIN/TMAX` 是极值而不是预测区间，不生成扇形图。
- 扰动三元组同理：只有 `rate_low/rate_base/rate_high` 这类命名结构才推龙卷风图。
- `p10`/`q25` 在短序列上取值可能恰好是 1..n；`_is_index_like()` 增加分位数列名豁免，
  否则这些列会被当行索引丢掉，扇形图推荐连带失效。
- 森林图基础分压在 5.0（低于 `ridge`/`scatter_fit`）：`births.csv` 这类
  year/month/day 为数值列的数据请求 `trend` 时，趋势图型仍应排在首位。

### 13.3 验证结果

| 项目 | 结果 |
|---|---|
| `examples/dynamic_uncertainty_demo.py` | 9 张图，PDF + 600 dpi PNG；`figure_audit` 脚本模式 0 error / 0 warn |
| 落盘 PNG 审查 | 9 张，0 error / 0 warn |
| `audit_feedback`（真实数据） | 11 文件 × 15 意图 × Top2 = **302 次调用 / 302 张审查** |
| 负样本 | render 0 / call 0 / intent_gap 0；50 条为 `data_intent_mismatch`（数据缺列，预期行为） |
| 冒烟测试 | 新增 `test_dynamic_uncertainty_contract`，当时 52 个图型入口全部返回 axes |

### 13.4 目视复核抓到、自动审查漏报的两处缺陷

审查器只查 `ax.texts` 之间的重叠与注释出界，下面两类它看不见，已补回归测试：

1. `stage_heatmap` 横轴日期全显示 `1970-01`：pandas 2.x 的 `Series.astype('int64')`
   对 datetime64 返回**微秒**，传给 `pd.to_datetime` 被当成纳秒。改用 `Timestamp.value` 取纳秒。
2. `tornado` 图例压住标题：图例放在 `bbox_to_anchor=(0.5, 1.14)`、标题仍在默认位置，
   两者在同一高度。标题加 `pad=54`、图例降到 1.10 后分离；测试直接比较两者渲染包围盒。

**结论**：自动审查是必要条件，不是充分条件。新增图族仍按"审查器 → 联系表目视 → 单图放大"三步交付。

## 14. 雷达图 / 箱线图进阶（2026-12-01）

库里早有 `radar_compare` 与 `box_compare` 两个基础版。这一轮补的不是重名函数，
而是论文里真正高频、基础版做不到的四种形态：

| 图型 | 解决的缺口 |
|---|---|
| `radar_facets(data, category, series, value)` | 基础版把 ≥4 个方案叠在一张极坐标上必然互相遮挡；改为每方案一面板，指标跨方案共用 0–100 标尺 |
| `radar_delta(data, category, series, value, baseline)` | 归一化后所有方案都接近满圈，看不出优劣方向；改画相对基准的百分比偏离，原点下移使负差值向内 |
| `box_annotated(data, x, y, pairs=None, control=None)` | 箱线图只能说"看起来不同"；补 Mann-Whitney U 双侧检验与 Bonferroni 校正，连线标显著性，组样本 <3 跳过 |
| `raincloud(data, x, y, hue=None)` | 箱线丢失双峰、小提琴丢失原始样本；左半核密度 + 中央箱线 + 右侧抖动点三者同位并排 |

### 14.1 推荐器接入

新增 `multicriteria` 意图（第 16 个意图），偏好表只包含雷达族与平行坐标，
保证方案×指标数据上雷达图排在分组柱之前。没有雷达结构的数据由
`parallel_coords` 兜底，避免在"多准则"意图下落到时序图。
`box_annotated` / `raincloud` 进入 `compare` / `distribution` / `uncertainty`
偏好表；`chart_plan` 把 `box_annotated` 单独归为 `inference` 家族，
使"统计检验"不会被普通分布图去重掉。

### 14.2 验证结果

| 项目 | 结果 |
|---|---|
| `examples/radar_box_demo.py` | 4 张图，PDF + 600 dpi PNG；脚本模式与落盘 PNG 双层体检均 0 error / 0 warn |
| `audit_feedback`（真实数据） | 11 文件 × 17 意图 × Top2 = **342 次调用 / 342 张审查** |
| 负样本 | render 0 / call 0 / intent_gap 0；54 条为 `data_intent_mismatch`（数据缺列，预期行为） |
| 冒烟测试 | 新增 `test_radar_box_contract`，56 个图型入口全部返回 axes |

### 14.3 本轮抓到并修掉的三处真缺陷

1. `_radar_columns()` 把"方案"与"指标"两列传反：两个低基数列都落在 3–8 区间时，
   先遍历到的列被当成指标。现按基数差选方向，并断言小多图面板数等于方案数。
2. `radar_facets` 面板编号、子图标题、总标题与顶部类别标签四向挤压。
   编号并入子图标题，`top` 收到 0.78，`wspace` 增到 0.52。
3. `radar_delta` 图例压标题（与上一轮 `tornado` 同类问题）。图例移到坐标区右侧，
   测试直接比较两者渲染包围盒。

自动审查对这三处全部漏报——第 2、3 条靠联系表目视发现，第 1 条靠语义断言发现。

## 15. 雷达图变体：阵列 / 矩阵 / 分位带（2026-12-01）

上一节的四种形态仍是一维展开（只沿方案或只相对基准）。这轮补的是另外三个维度：

| 图型 | 输入结构 | 解决的缺口 |
|---|---|---|
| `radar_array(data, category, series, value, condition)` | 方案 × 指标 × 场景长表 | 行=场景、列=方案，每格一幅画像；回答"同一方案换场景后优势是否还在" |
| `radar_matrix(data, category, series, value, cluster)` | 方案 × 指标长表 + 指标簇列 | 每簇一幅小雷达、面板内叠全部方案；12 项指标不再缠成一团 |
| `radar_band(data, category, series, value)` | 每个 (方案, 指标) 有重复观测 | 中位数多边形 + 25–75% 分位带；不用手填置信界 |

`radar_array` 与 `radar_matrix` 都从长表读第四列，但语义不同：前者是**外部条件**（场景/年份），后者是**指标自身的分组**（准则簇）。推荐器按列名线索判别，`dimensions` / `criterion` / `cluster` 一类归簇，`scenario` / `year` / `condition` 一类归条件；名称无线索时按基数决定。少于 3 项指标的簇跳过，不画空面板。

### 15.1 验证结果

| 项目 | 结果 |
|---|---|
| `examples/radar_variants_demo.py` | 3 张图，PDF + 600 dpi PNG；脚本模式与落盘 PNG 双层体检均 0 error / 0 warn |
| `audit_feedback`（真实数据） | 11 文件 × 17 意图 × Top2 = **342 次调用 / 342 张审查** |
| 负样本 | render 0 / call 0 / intent_gap 0；54 条为 `data_intent_mismatch`（预期行为） |
| 冒烟测试 | 新增 `test_radar_variants_contract`，59 个图型入口全部返回 axes |

### 15.2 本轮抓到并修掉的三处缺陷

1. `_radar_columns()` 的指标基数上限为 10，12 项指标时把「方案列」误当指标列，
   连带把不同指标当重复观测推了 `radar_band`。上限放到 14，并加入列名语义判向
   （`metric` / `criterion` 对 `plan` / `scenario` / `cluster`）。
2. `radar_array` 4 列布局时相邻面板的 0°/180° 极坐标标签互压。
   按列数加宽画幅、`wspace` 提到 0.70，不靠缩字号掩盖。
3. 非归一化面板的径向刻度显示成 `47.1728` 这类长小数，统一保留一位小数。

第 2 条靠联系表目视发现，第 1 条靠语义断言，第 3 条靠单图放大。
`check_docs.py` 口径同步为 **59 图型 / 82 PNG**。

## 16. 离线底图、真实投影与区域填色（2026-12-02）

空间图不再只有坐标轴上的散点。安装 `pip install -e '.[geo]'` 后，`scatter_map` 默认读取随包的 Natural Earth 50m 国家/省州边界，运行时无需联网；未安装地理后端时明确告警并退回无底线图，不伪造边界。

| 能力 | 用法 | 约束 |
|---|---|---|
| 国家/省州底图 | `scatter_map(..., country="China", basemap_kind="provinces")` | 输入始终是 EPSG:4326 经纬度；指定国家但未显式给经纬度范围时展示完整国界 |
| 真实投影 | `scatter_map(..., crs="EPSG:3857")`；`choropleth_map(..., crs="ESRI:102003")` | 用 pyproj 转换点与边界，米制投影刻度以 km 显示，不是把经纬度换个轴名 |
| 区域填色 | `choropleth_map(df, "state", "score", level="provinces", country="United States of America")` | 国家默认匹配 `ADMIN`，省州默认匹配 `name`；部分失配告警、全部失配报错，重复区域按均值聚合 |
| 自带边界 | 两个函数均接受 `boundaries="your.gpkg"`，区域匹配列用 `region_key` 指定 | 50m 数据不覆盖全球所有下级行政区，高精度或本地行政区应使用自己的边界 |

`examples/spatial_demo.py` 生成三张合成数据示例：中国省界上的 12 城市散点、美国 10 州 Albers 等积填色、15 国 Robinson 世界填色。数值均为 synthetic，不是统计结论。`tests/test_spatial_geo.py` 覆盖离线资源、中国 31 个省级单元、Web Mercator 数值投影、底图与散点共存、部分/全部失配和语义化地理推荐。

**合规边界**：Natural Earth 50m 适合竞赛示意，不替代法定地图。正式中国地图应使用自然资源部标准地图，并按规定保留审图号；来源与许可见 `templates/geo/README.md`。

当前单一事实源为 **60 图型 + 2 工作流，十组示例共 85 张 PNG**（该节写于地图轮，最新口径见第 17 节）。三张地图在 8pt 阈值下自动审查为 **3 targets / 0 error / 0 warn**，报告见 `output/mined/audit_spatial.json`；全库 smoke 与文档一致性测试均通过。两份边界 ZIP 与许可说明同时放在源码 `templates/geo/` 和包内 `mcmplot/templates/geo/`，wheel 已实测包含三项资源，并在独立安装目录成功读取 200+ 国家与中国 31 个省级单元。

## 17. 词云与统一回归入口（2026-12-02）

### 17.1 `wordcloud`：唯一有论文词频证据的缺口

`output/mined/chart_frequency.json` 的 `primary_counts` 里，`wordcloud` 出现 1 次而库中无对应实现；`tools/tune_rules.py` 的映射表此前是 `"wordcloud": ()`，本轮补为 `("wordcloud",)`，证据与实现首次对上。

| 设计点 | 做法 | 为什么 |
|---|---|---|
| 输入 | `wordcloud(df, "term", "freq")`，也接受 `{词: 权重}` | 与全库 `DataFrame + 列名` 契约一致 |
| 聚合 | 重复词默认 `agg="sum"`（词频语义），评分数据可传 `mean/max/min` | 不静默按均值抹掉词频 |
| 布局 | 阿基米德螺旋 + 实测文本包围盒避让，**无随机数** | 同一份数据两次出图完全一致 |
| 字号 | 权重开方后线性映射，下限硬性 ≥8 pt | 避免 `tiny_font`，印刷可读 |
| 填充 | 布局完成后整簇等比放大贴合画幅（上限 1.8×） | 词少时不缩在中央留大片空白；矩形同比缩放不新增重叠 |
| 放不下 | **跳过并告警**，列出被跳过的词 | 不靠缩字号或压字掩盖 |
| 依赖 | 纯 matplotlib，不引入 wordcloud 包 | 基础依赖不变 |

审查器同步做了一处**窄口径**修正：词云只有 Text artist，原判据会当成空白图。现在图型可显式声明 `ax._mcm_text_is_data = True`，审查器才把文字计入可见数据；普通空坐标轴仍照常报 `blank`，并有反向测试守着。

### 17.2 统一回归入口

新增 `tests/run_all.py`：自动发现 `tests/test_*.py` 中的 `test_*` 函数并逐个执行，失败即非零退出。支持 `--only` / `--list` / `--fail-fast`，**不依赖 pytest**（本机 3.13 没装），装了 pytest 时 `pytest tests` 等价可用。脚本自行把项目根加入 `sys.path`，不设 `PYTHONPATH` 也能跑。当前 35 个用例全过。

顺带修掉一处**校验器自身的事实源分裂**：根目录 `tools/check_docs.py` 原是独立副本，硬编码旧口径（59 图型 / 83 PNG），而 README 与 SKILL 教用户跑的恰恰是它，导致包内实现正确、命令行却永远报失败。现已改为与其余五个工具一致的薄转发，并新增 `test_root_tools_are_forwarders` 守住「根目录工具不得再复制实现」。

CI 配置见 `.github/workflows/ci.yml`。仓库已于 2026-12-03 `git init` 并完成首次提交，推到远端后工作流即生效；`test_check_docs` 依赖 `output/` 下的 PNG 与 `output/mined/*.json`，这些产物已随首次提交入库（`.gitignore` 有意不忽略 `output/`），否则 CI 会因缺产物而红。

当前单一事实源为 **65 图型 + 3 工作流（`workflow_diagram` / `framework` / `mindmap`），十三组示例共 96 张 PNG**。

---

## 18. 审查器补三条硬检查 + 全库归零（2026-12-02）

### 18.1 为什么"0 warn"当时不可信

复核 O 奖差距时发现一个口径问题：`figure_audit` 传目录只跑 `audit_png`（分辨率/空白），**几何与语义检查只在 `--script` 模式生效**。此前台账里所有"某目录 N/0/0"其实都是 PNG 级结论，图层级从未真正体检过。跑 `--script` 才发现四类漏报：数值标注压在误差棒上、面板标签被 tight bbox 切掉、数值轴缺量纲、文字 >15% 出界仍放行。

补了三条检查（`text_over_line` / `text_over_data` / `missing_axis_label`，并把 `out_of_canvas` 15% 阈值改为 `clipped` 3%），同时修掉一批让检查失效的实现缺陷：

| 现象 | 根因 | 修法 |
|---|---|---|
| 面板标签 `(a)` 被裁 | `fig.get_tightbbox()` **不含 `ax.texts`**，`save` 只把图注登记进 `bbox_extra_artists` | `panel_labels` 把 Text 登记进 `fig._mcm_extra`；`save` 再按"是否伸出坐标区"兜底登记所有文字 |
| 色条标题、`Density` 被误报 100% 出界 | 拿原始 figure canvas 判出界，而 `save` 用 tight bbox | 画布改用 `get_tightbbox(bbox_extra_artists=...)` × `dpi` + `pad_inches` |
| 误差棒压字查不到 | `ax.lines` 里只剩 `linestyle='None'` 的占位线，真几何在 `ax.collections` 的 `LineCollection` | 新增 `_line_is_drawn()` 跳过不可见线，`_segment_hits_box` 支持 `get_segments()` |
| 误差棒压根没进检查列表 | `LineCollection.get_window_extent()` 返回 `inf`，被当"无包围盒"跳过 | 无 bb 但可提供线段时仍纳入 `local_data` |
| 避让算法跟箭头较劲 | `Annotation` 的 extent 含引线箭头（9.5 pt 文字量出 148 px 高） | 统一改用 `Text.get_window_extent` |
| 陡坡穿字仍漏 | 只采样折线**顶点**，文字窄窗口内可能一个顶点都没有 | 按线段与文字 x 窗口求端点插值 |
| 双轴图抬错轴 | 压字的是兄弟轴折线，扩本轴 ylim 它不动 | 记下最高线所属轴，扩**那个轴**的 ylim |
| 条形末端数字被裁 | 固定 20% 留白在四面板窄图里不够 | 按实测 `Text` 宽度算 xlim，并在 `save` 的 `_mcm_pre_save` 钩子里按最终尺寸重算 |

### 18.2 图型侧同步修正

- `ranking_bar` / `grouped_bar` / `signed_bars` / `box_*` 等补 `xlabel or x` / `ylabel or y` 默认，数值格式走 `fmt="auto"`（整数不写 `.00`）。
- `ranking_bar` 传 `errors=` 给 `annotate_values`，标注落到端帽之外，并按字宽扩 xlim。
- `dual_metric_bars`：柱值改白字写在**柱内顶端**，折线值带半透明白底板——两套数字都往外写必然互压（实测 `0.86` 与 `58.10` 重叠 94%）。
- `rank_disagreement`：画幅高度改按"每面板条数"而非方法数（3 条 × 4 方法原会被拉成 1.8 倍高，下半幅全空）。
- `k_selection`：参考竖线只画到曲线为止，`axvline` 贯穿面板必然穿过峰顶文字。
- `pair_matrix` / `facet_panel` / `method_consistency_panel`：量纲名只标最外圈，内圈用 `_mcm_skip_axis_labels` 逐轴豁免——分面图每格都是同一量纲，重复标反而噪声。
- `sunburst` 环内居中标签、`grid_field` 等值线 inline 标注，按设计意图逐条豁免。
- `mindmap` 节点框改按 `TextPath` 实测文字宽高定尺寸，叶子半径外移、角间距按实测宽度算。

### 18.3 结果

| 口径 | 命令 | 结果 |
|---|---|---|
| 图层级（全库 89 图） | 遍历 `examples/*.py` 跑 `audit_script(--min-font 8)` | **0 error / 0 warn** |
| PNG 级（十组 86 张） | `figure_audit.py output/<组> --min-font 8` | **86 targets \| 0 error \| 0 warn** |
| 专项契约 | `tests/test_audit_p0.py` | **15/15 通过**（含 6 条防误报守卫） |
| 全量回归 | `tests/run_all.py` | **50 tests \| 50 passed** |
| 文档计数 | `python -m mcmplot.cli docs` | 61 图型 + 3 工作流 / 86 PNG 一致（当轮口径） |

口径澄清：**目录模式只查 PNG，`--script` 才查几何与语义**。两者都归零，才谈得上"可进论文"。

---

## 19. 分层框架图 `framework`（2026-12-02，P1）

旧 `workflow_diagram` 是"能看懂就行"的简易版：四条色带 + 文字箭头，右端参差、无编号、无反馈回路，放进论文当 Figure 1 太像 PPT。新增 `workflows.framework` 复用同一套实测文字定框逻辑，但版式按投稿标准重做：

```python
fig, ax = workflows.framework([
    {"name": "Data",     "items": ["Collect", "Clean", "EDA"]},
    {"name": "Model",    "items": ["Clustering", "ARIMA+RF", "Monte Carlo"]},
    {"name": "Solve",    "items": ["Scenario", "Optimise"]},
    {"name": "Validate", "items": ["Backtest", "Sensitivity"]},
    {"name": "Report",   "items": ["Policy", "Memo"]},
], feedback={"from": 3, "to": 1, "label": "Re-calibration"}, title="Our Work")
```

| 设计点 | 做法 | 为什么 |
|---|---|---|
| 分层 | 每层一条色带，左栏 `L1 · Data` 作为层标 | "输入—模型—求解—验证—输出"的分层是审稿人读图的第一线索 |
| 模块编号 | 全局连续 `M1..Mn`，徽标压深色写在模块框内左侧 | 正文可以写"见框架图 M5"，图与文字才对得上 |
| 对齐 | 层标宽度取**全局最大**再定色带左边界；层内模块等宽、两端对齐 | 旧版逐层按字数排，右端必然参差 |
| 层间推进 | 从本层末模块底边落到下一层上沿，方向由上往下 | 首版画反了（箭头朝上），靠看图发现 |
| 反馈回路 | 右侧虚线折线 + 末端箭头，把验证层指回模型层，竖排标注 | 审计闭环在图上的唯一可见证据；缺了它只是流水线 |
| 纵向裁切 | `ylim` 贴住实际内容而非 `0..1` | `axis("off")` 时 tight bbox 取坐标区，`0..1` 的空白会原样变成图下空洞 |
| 图注边距 | `add_caption` 对无刻度坐标轴改留 `0.095`（原 `0.20`） | 框架图没有 xlabel/刻度，`0.20` 是一条醒目空白 |

同时 `workflow_diagram` 保留原样（简易流程图仍有人用），`mindmap` 未动。`check_docs` 的工作流计数改为直接数导出函数，不再写死"2"。

契约测试 `tests/test_framework.py` 6 项：编号连续、层标/色带数对齐、**模块文字落在自身框内 >0.95**、反馈回路是 ≥4 顶点虚线、无 feedback 时不画、整图过审查器 0 error/0 warn。

### 19.1 顺带重写 `mindmap`（同一轮，同一根因）

思维导图原先和框架图共用"按实测宽度定框"的思路，但坐标系用 data 单位、宽度靠 `px→量程` 换算，量程又会随内容长大——**正反馈**：字变宽 → 框变宽 → 量程变大 → 换算出的字又更宽。实测在 3 分支样例上量程从 3.3 涨到 5.2，`Validation` 的字压出圆外。

现在整张图直接以 **pt 为坐标单位**（1 数据单位 = 1 磅），文字宽度用 `TextPath` 的 pt 值，框宽 = 字宽 + 固定内边距，"字多宽 → 框多宽"变成恒等关系；画布最后由内容外包反算（`fig.set_size_inches(span/72/axes_frac)`），内容自然撑满，不再有空洞。同轮还修了三处观感问题：分支圆改**统一半径**（旧版 Validation 比 Data 大一圈）、叶子按"相邻框半宽 + 5pt"反解圆心角（旧版 Cleaning/Sources 互压）、叶框按径向投影整体推离圆外（旧版 Forecast 压在 Models 圆上）。

---

## 20. 模型验证四件套（2026-12-02，P2）

O 奖评审看"模型可信度"这一段，最直接的证据不是多画一张预测图，而是**残差、校准、判别**三件事说得清。原库只有 `qq_plot` 和 `confusion_matrix`，缺了"模型错在哪里"的可视化。本轮新增 `mcmplot/charts/validation.py`，补齐四件套里的三张（QQ 复用既有 `distribution.qq_plot`，混淆矩阵复用 `matrix.confusion_matrix`，**没有重复造**）：

```python
from mcmplot import charts
fig, axes = charts.residual_panel(df, "y_true", "y_pred")        # 三面板，返回 3 axes
fig, axes = charts.calibration_curve(df, "y_true", "prob", n_bins=10)
fig, ax   = charts.roc_curve(df, "y_true", "score", show_operating_point=True)
```

| 图型 | 版式 | 关键口径 |
|---|---|---|
| `residual_panel` | (a) 残差 vs 拟合值（橙线为分位数分箱均值，浅蓝带 ±2σ）；(b) 残差 vs 观测顺序；(c) 残差分布 + 正态对照 | 标题内嵌 `R² / RMSE / skew / excess kurt`，正文可直接引用；不用 scipy |
| `calibration_curve` | 上：可靠性曲线（对角线 + 模型折线）；下：逐箱样本量条（共享 x 轴） | 标题内嵌 **ECE / Brier**；概率越界、样本 <5、单类标签直接报错 |
| `roc_curve` | 曲线 + Chance 对角虚线 + 可选 Youden 工作点（空心橙点） | 标题内嵌 **AUC** 与阈值；`aspect="equal"` 保证 1:1 不失真 |

三处实现细节值得写进方法附录：

1. **同分阈值必须合并**。ROC 用"分数降序 + 组末累计"（`np.r_[s[1:] != s[:-1], True]`）取点；若取组首，同分组会被拆成"先算一半"的假台阶——全并列时实测 AUC 掉到 **0.333**，正确值是 0.5。这条已固化成契约测试。
2. **二值标签不猜多分类**。`_binary_labels` 只接受两类：`1/True/"yes"/"fraud"/"default"` 优先视为正类，否则按字符串排序取后者；多于两类直接 `ValueError`，提示先做 one-vs-rest——多分类该由建模者决定，画图函数不该替人拍板。
3. **残差轴留 5% 余量**。`_pad_limits` 按数据范围外扩，否则最小值 -2.6 正好贴底边，会被审查器判 `clipped`。

示例脚本 `examples/validation_demo.py` 故意造两个"病人"：回归数据带异方差 + 漏掉二次项（残差必现喇叭口与弯曲），分类概率做 `p^1.55` 幂变换（典型过度自信，ECE≈0.12）。四图落盘在 `output/validation/`。

### 20.1 两轮目视修正（自动审查漏报的部分）

- 残差 (c) 面板图例压住直方图（`legend_cover` 18%）→ 删图例，改把"直方图 / 正态对照"写进面板标题。
- ROC 阈值注释被曲线穿过（`text_over_line`）→ 删注释，AUC 与阈值合并进标题；同时把三行长图例压成 `Chance / Model` 两条短名——窄栏图里长图例曾横向撑出坐标区、盖掉 y 刻度 `0.2`。
- 观测顺序面板原用 `-o` 折线，180 个点连成一团噪声 → 改纯散点。
- 校准图标题原用 `title_size`，一排 `ECE/Brier` 几乎顶满画幅 → 降一级字号；直方图柱宽 0.86→0.97，箱间不再留缝。

### 20.2 验证结果

| 口径 | 命令 | 结果 |
|---|---|---|
| 图层级 | `figure_audit.py --script examples/validation_demo.py --min-font 8` | **4 targets / 0 error / 0 warn** |
| 契约测试 | `tests/run_all.py --only validation` | **4/4 通过**（残差三面板与 R²、ECE/Brier 手算对账、AUC 端点/单调/并列、越界与单类报错、产物存在） |
| 文档计数 | `python -m mcmplot.cli docs` | 65 图型 + 3 工作流 / 96 PNG / 十三组一致 |

### 20.3 顺带修掉一个全库级裁剪缺陷（重要）

做残差图时发现：**带图注的多面板图，总标题被整行裁掉**。原以为是标题位置问题，实测 `fig.get_tightbbox()` 顶层是 3.201 in、`savefig` 出来的 PNG 只有 2.665 in 高——差的那 0.54 in 正好是 suptitle。

根因不在图型，在 `style.save`：它给 `savefig` 传了 `bbox_extra_artists=fig._mcm_extra`（图注、伸出坐标区的数值标签）。matplotlib 的 `Figure.get_tightbbox` 一旦收到这份名单，就**只按名单里的 figure 级文字**裁剪，suptitle 与 figure 级图例不在名单里 → 被裁掉。此前所有"标题莫名不见"的图都栽在这里，只是没人把"标题消失"和"图注"联系起来。

修法：只要走 extra 这条路，就把 `fig.texts` / `fig.legends` 里可见且 `in_layout` 的 artist 一并登记。回归测试 `test_suptitle_survives_caption_crop` 直接把"tight bbox 顶边 ≥ suptitle 顶边"写成断言。修后全库重建，`quickstart/05_sensitivity` 的 "Parameter sweep (±10%, ±20%)" 恢复显示，93 张图层级仍是 0 error / 0 warn。

边界说明：这三张图目前**不进推荐器**（`recommend` 的 `prediction` 意图仍只给 `confusion_matrix`）。原因是要挂上去就得先判断"这列是不是真实标签 / 概率是否归一"，而数据里往往没有可靠标记，误推一张校准曲线给没有概率的数据集，比不推更糟。验证图应当由人按数据语义显式调用。

---

## 21. 敏感性与权衡标准版式（2026-12-02，P3）

O 奖评分表的"模型分析"栏几乎必问两件事：**哪个参数最能撬动结果**、**两个目标冲突时怎么取舍**。原库虽有 `tornado` / `fan_chart` / `pareto`，但前两者版式停在"能画出来"，后者其实是"贡献排序 + 累计占比"的二八图，跟多目标优化里的帕累托前沿完全不是一回事。本轮按投稿标准重做两张、新增一张。

### 21.1 三张图的差别

| 图型 | 之前 | 现在 |
|---|---|---|
| `tornado` | 参数名一律截到 10 字符（`Precipitat`），条端无数值，基准值不可见 | 完整参数名（可配 `max_label_chars`），条端标带符号变化量，横轴写明 `baseline = ...`；右侧留白按 22% 固定，数值不压条 |
| `fan_chart` | 图例是裸列名 `p10–p90` | 自动翻成 `80% interval (p10–p90)` / `50% interval`；末梢标 `中心值 [下限, 上限]`，右轴留白按实测文本宽度反解，日期轴同样适用 |
| `pareto_front`（新） | 无 —— 只有 `pareto` 二八图 | `mcmplot/charts/tradeoff.py`：O(n²) 非支配判定，前沿按目标排序连线，星形标拐点（距理想点最近的前沿解），被支配点淡灰；四种 min/max 方向组合都支持 |

`pareto_front` 的另一个守恒点：**判据收窄**。只有"低基数列每个取值恰好一行、至少 3 个方案"才推出前沿候选；重复观测的数据画散点更合适，不会被硬塞成假权衡前沿。新增 `tradeoff` 意图（第 17 个）承载它，Family 映射里单独成族。

### 21.2 验证结果

| 口径 | 命令 | 结果 |
|---|---|---|
| 图层级 | `figure_audit.py --script examples/tradeoff_demo.py --min-font 8` | **3 targets / 0 error / 0 warn** |
| 落盘 PNG | `figure_audit.py output/tradeoff --min-font 8` | **3 targets / 0 error / 0 warn** |
| 契约测试 | `tests/test_tradeoff.py` | **7/7 通过**（前沿手算对账、四种方向、拐点、向后兼容、推荐守卫、三图审查） |
| 真实数据反馈 | `audit_feedback.py --top 2` | **11 文件 × 17 意图 = 342 次调用 / 342 张审查**，call / render / intent_gap 全 0 |
| 文档计数 | `python -m mcmplot.cli docs` | 65 图型 + 3 工作流 / 96 PNG / 十三组一致 |

示例 `examples/tradeoff_demo.py` 造了三个"有话可说"的场景：参数名用完整英文、扇形区间随预见期张开、六个调度方案里塞 3 个被支配方案。三图落 `output/tradeoff/`。

### 21.3 反馈闭环顺带修掉的三处历史缺陷

新增意图改变排序后，反馈闭环把三处旧缺陷顶进 Top2 暴露出来，一并修掉：

1. **choropleth 在州缩写列上必失败**：`state/region` 值为 `AL/CA` 两字母缩写，边界属性是全名 `Alabama/California`，11 次 call 失败全源于此。推荐器加判据：区域值平均长度 ≤3 时不推 choropleth（可能是 FIPS 代码）。
2. **`stacked_area` 缺 ylabel**：4 张图报 `missing_axis_label`。推荐器传 `ylabel=num[0]`，函数也兜底 `"Value"`。
3. **`ridge` 组名被密度曲线穿**：标签原放在 `centers[0]`（曲线起点）。改到坐标区左外侧（`transAxes`），审查 0 warn。

这三条再次印证：**加意图会改变排序，反馈闭环必须在每次改推荐器后重跑**，不能只看新增图型自己的体检结果。

### 21.4 目视复核抓到、审查器漏报的一处

`pareto_front` 的方案名标在右上角时被前沿折线穿（`text_over_line`）。第一次改到左下，审查过了但标签悬空、与点脱节；第二次改到**左上**（单调上升折线的垂直安全区），审查与目视同时通过。这条写进契约与本节，免得下次再试右上/左下。

## 22. 论文图集装配与引用体检（2026-12-02，P4）

`latex.py` 解决了"一张图进 tex / 一篇 tex 编译"，成稿还差一层：多图怎么编号、caption 写在哪、哪些图画了却没被正文引用。O 奖稿件常见硬伤之一就是"图 5 从没在正文出现过"。本轮补 `mcmplot/figurebook.py` 与 `figures` 子命令。

### 22.1 三条设计约定

| 约定 | 做法 | 为什么 |
|---|---|---|
| 编号 | `FigureRegistry` 按装配顺序给 `Figure 1..N`；`fig:label` 全篇唯一 | label 是正文 `\ref` 的锚点，重复则交叉引用失效 |
| caption | **编号不写进 `\caption{}`**，由 article/ctexart 自动排 `Figure N:` / `图 N：` | 手写会得到"图 1: 图 1:"双编号——本轮目视抓到并修掉 |
| 引用体检 | 默认剔除 `build_paper` 生成的「图表索引」段 | 那段列全了所有 `\ref`，不剔除则每个孤儿图都误报"已引用" |

`build_paper` 新增 `append_index` 开关（默认 True）；做引用体检时传 False，正文引用才是唯一依据。

### 22.2 API 与体检范围

```python
from mcmplot.figurebook import FigureRegistry, check_tex_figures
from mcmplot.latex import build_paper

reg = FigureRegistry(language="cn")
reg.add("fig01.pdf", "各参数扰动对目标值的影响", label="sensitivity", width=0.78)
reg.add("fig02.pdf", "预测区间随预见期张开", label="fan")
reg.to_json("output/figurebook/registry.json")      # 可复现清单
reg.write_fragment("output/figurebook/figures.tex") # 可直接粘贴的 figure 环境

tex = build_paper("标题", "作者", "摘要", language="cn",
                  figures=reg.to_specs(), sections={"结果": r"见图~\ref{fig:sensitivity}。"},
                  append_index=False)
report = check_tex_figures(tex)
```

`add(copy_to=目录)` 把 PDF 复制进 tex 同目录，tex 里只写文件名；Windows 绝对路径的反斜杠也会在 `figure_block` 里统一转正斜杠。JSON 往返保留相对文件名，不擅自改成绝对路径。

体检抓三类问题：

- **未引用图**：有 `\label{fig:x}` 但正文没有 `\ref{fig:x}`；
- **幽灵引用**：`\ref` 了不存在的 label；
- **编号错位**：人工粘贴时把第 2 张 caption 写成"图 7:"——LaTeX 自动编号会与手写数字打架。

CLI：`mcmplot figures paper.tex [--registry registry.json] [--json] [--strict] [--list]`。`--strict` 有问题退出码 1，可直接接 CI。

### 22.3 验证结果

| 口径 | 命令 | 结果 |
|---|---|---|
| 契约测试 | `tests/test_figurebook.py` | **13/13 通过**（编号唯一、caption 不重复编号、索引假阴性、JSON 往返、Windows 路径、CLI 严格模式） |
| 端到端 | `examples/figurebook_demo.py` | 3 图装配 → 2 页 PDF，107 条矢量路径；体检抓到 1 张故意留下的孤儿图 |
| 逐页目视 | `pdftoppm` + 读图 | 图注各一次、编号图 1/2/3 正确、无裁切压字 |
| 全量回归 | `python tests/run_all.py` | **82 tests / 82 passed / 0 failed** |

示例刻意留一张"画了却不讨论"的图，用来证明体检有效；同一份 tex 若不剔除索引段则显示 PASS，正是必须剔除它的证据。

## 23. 中国地图合规（2026-12-02，P5）

官方口径（自然资源部标准地图服务系统，2026-12-02 核实）：标准地图服务 `http://bzdt.ch.mnr.gov.cn` 免费提供标准地图；**直接使用标准地图需标注审图号**；对底图编辑（含放大、缩小、裁切）后公开使用前需重新送审。常见"问题地图"错误：漏绘钓鱼岛、赤尾屿、南海诸岛，错误表示台湾省，错绘藏南与阿克赛钦地区国界线。

**库的边界**：随包 Natural Earth 50m 边界只用于草稿迭代，**不满足正式发表的中国地图要求**。本轮不伪造合规底图，只补三件可验证的事——审图号注记、风险提示、审查抓手。审图号格式未在官方说明页查到统一规则，库**不预设格式、不代填、不编造**；具体号码按标准地图下载页原样抄录。

### 23.1 API

```python
from mcmplot import charts
from mcmplot.map_compliance import MapCompliance, set_default

comp = MapCompliance("GS(2024)xxxx号", note="底图经裁切需重新送审")
fig, ax = charts.scatter_map(
    df, "lon", "lat", country="China",
    basemap_path="标准地图.geojson",   # 换成自然资源部标准底图
    compliance=comp)                   # 右下角画注记并登记进 tight bbox

set_default(comp)                      # 全篇共用时，compliance=True 即可
```

| 能力 | 行为 |
|---|---|
| `check_approval_no` | 只挡占位符（空 / 待填 / todo / xxx）与明显过短的输入，不做格式校验 |
| `add_map_compliance(ax, comp)` | 右下角白底注记，字号 ≥ 8pt；登记进 `fig._mcm_extra`，save 时不裁 |
| `warn_natural_earth_china(country, path)` | 用随包边界画中国地图时发 `UserWarning`；`strict_compliance=True` 直接 `RuntimeError` |
| `MapCompliance(edited=True)` | 注记追加"底图经编辑，公开前需重新送审" |

`scatter_map` / `choropleth_map` / `grid_field` 均接受 `compliance`；前两者另有 `strict_compliance`。自定义 `basemap_path` / `boundaries` 时不发风险警告（假定调用方已换成标准底图）。

### 23.2 审查器抓手

`figure_audit.audit_figure` 新增 `compliance` 检查：对图型显式标记的中国地图，若没有审图号注记则报 **warn**；有注记则归零。注记本身标记 `_mcm_label_on_data`，不会被当成"注释压数据"误报。

### 23.3 验证结果

| 口径 | 命令 | 结果 |
|---|---|---|
| 契约测试 | `tests/test_map_compliance.py` | **9/9 通过**（占位拒绝、注记登记与字号、strict 拦截、审查器有无注记对照） |
| 示例图层级 | `audit_script(spatial_demo.py / map_compliance_demo.py)` | **5 图 / 0 error / 0 warn** |
| 逐页目视 | `output/compliance/01_china_draft.png` | 初版注记贴 x 轴线且白底半透明，被线穿过；改为 `y=0.055` + 不透明底衬后清晰可读 |
| 全量回归 | `python tests/run_all.py` | **91 tests / 91 passed / 0 failed** |

示例里的 `GS(TEST)0001号` 是测试号，**不是有效审图号**；图上明确标注"草稿演示，非正式用图"。正式发表请换标准底图和真实审图号。


---

## 24. 收尾：五大湖示例收编、观感打磨与打包（2026-12-03）

### 24.1 `great_lakes` 从产物目录收编为正式示例

原先 `great_lakes_model.py` 躺在 `output/great_lakes/`，既不进示例口径也不进回归。本轮迁到 `examples/great_lakes/`（脚本 + `建模骨架.md`），产物仍写 `output/great_lakes/`：

- `--out` 默认值改为 `ROOT/output/great_lakes`，不再"脚本在哪就写哪"。
- 脚本顶部把仓库根加入 `sys.path`，不设 `PYTHONPATH` 也能直接跑。
- `check_docs` 增加第十三组 `great_lakes: 3`，示例 PNG 总数 93 → **96**；README/SKILL/台账同步为"十三组"。
- 数据仍是 `--demo` 合成 forcing，`summary.json` 已注明"示意性率定参数"；收编不改变这条诚实边界。

顺带被审查器抓出并修掉的三处：

| 现象 | 根因 | 修法 |
|---|---|---|
| `--script` 审查报 `dataclasses ... NoneType` | `audit_script` 用 `spec_from_file_location` 加载脚本但没登记 `sys.modules`，`@dataclass` 解析 `cls.__module__` 拿到 None | exec 前登记 `sys.modules["_audit_target"]`，结束后还原 |
| 审查时脚本自己报 `unrecognized arguments: --script` | 脚本有 argparse；审查器"没建出图就补调 `main()`"时沿用审查器的 `sys.argv` | 补调前临时把 `sys.argv` 换成 `[script_path]`，让脚本走自己的默认值 |
| `fig02_satisfaction` 图例压住最右一组柱（61%） | 满意度上限 1.0，图例 "best" 只能落在柱子上 | `ylim` 抬到 1.18 + 图例右上，复审 0 warn |

### 24.2 观感两处

- **雷达标签**：先试"白色底衬"，实测把外圈黑线擦出一道缺口（`Response` 处的圆环断开），弃用；改为 `style.finalize` 对 `ax.name=="polar"` 统一 `tick_params(axis="x", pad=12)`，指标名整体外推到圆环之外。契约测试断言每个 theta 标签中心距圆心 ≥ 半径 + 8px。
- **`pareto_front` 标签**：原标签离点 7pt 且无引线，读不出对应关系；加 0.4pt 浅灰引线（`shrinkA=1.5, shrinkB=2.5`），拐点用同色系深金引线。

### 24.3 又一个全库级裁剪缺陷（`bbox_extra_artists` 的第三个坑）

`savefig(bbox_extra_artists=[...])` 时，matplotlib 的 `get_tightbbox` **只按名单**计算边界——不仅 figure 级文字（suptitle，P2 已修），连 `Axes` 本体也不在名单里。于是伸出坐标区的刻度文字被裁：雷达 PNG 里 "Response" 只剩 "Respons"（实测首列非白像素贴着 0）。

修法：`style.save` 在登记 `fig.texts` / `fig.legends` 之后，再把 `fig.axes` 全部登记进同一份名单。轴刻度、轴标题随之回到 tight bbox。该修复对全库生效，重跑 104 张图（含辅助产物）图层级仍 0 error / 0 warn。

### 24.4 打包元数据与版本控制

- `pyproject.toml`：`0.1.0 → 0.2.0`，补 `readme` / `license` / `authors` / `keywords` / `classifiers`（Python 3.10–3.13）。
- 新增 `LICENSE`（MIT）。作者与版权署名暂用 "mcmplot contributors"——如需挂个人或实验室名称，改这两处即可。
- 新增 `.gitignore`：忽略 `build/`、`dist/`、`__pycache__` 等；**有意不忽略 `output/`**，因为 `test_check_docs` 直接数产物。
- `git init -b main` + 首次提交 `68fe54a`（50 MB 左右，含 96 张示例 PNG/PDF 与 mined 统计）。`.github/workflows/ci.yml` 的"未生效"注释已改为"推送即生效"，并加入 great_lakes 重建步骤。

### 24.5 验证

| 口径 | 命令 | 结果 |
|---|---|---|
| 文档计数 | `python -m mcmplot.cli docs` | 65 图型 + 3 工作流 / **96 PNG / 十三组**一致 |
| 全量回归 | `python tests/run_all.py` | **91 tests / 91 passed / 0 failed** |
| 雷达图层级 | `--script radar_box_demo.py` / `radar_variants_demo.py` | 4 图 + 3 图，各 0 error / 0 warn |
| 权衡图层级 | `--script tradeoff_demo.py` | 3 图 / 0 error / 0 warn（引线未触发 text_over_line） |
| 五大湖图层级 | `--script examples/great_lakes/great_lakes_model.py` | 3 图 / 0 error / 0 warn |
| 全库普查 | 遍历 `examples/*.py` + great_lakes | **104 图 / 0 error / 0 warn**（1 条 info 为 integration_demo 既有状态） |

仍未拍板的一项：中文正文字体 SimSun 是否换 YaHei/SimHei；改了会影响所有中文示例的重排，建议单独一轮做。

---

## 25. 2025 MCM C 全链路实战与 65 图型压测（2026-12-03）

### 25.1 2025 C 全链路

`examples/battle_2025C/battle_2025c.py` 用 COMAP 官方 5 张表（1896–2024）跑通「原始表 → 清洗 → 国家-届次面板 → 收缩模型 → 2024 回测 → 2028 预测 → 9 图 → figurebook → LaTeX」：

| 口径 | 实测 |
|---|---|
| 2024 回测（90 个获奖 NOC） | R²=0.902 / RMSE=6.17 / MAE=3.40 |
| 名义 80% 区间覆盖 | 84.4% |
| 2028 前三 | United States 127 [74, 262]；China 68 [40, 142]；Great Britain 55 [32, 114] |
| 图层级审查 | `9 targets / 0 error / 0 warn` |
| PDF | `output/battle_2025C/battle_2025c.pdf`，5 页（图宽 0.62\linewidth） |

真实脏点：`programs.csv` 不是合法 UTF-8（回退 cp1252/latin-1）；奖牌表 NOC 尾部有 `\xa0`；官方没有 NOC 代码↔国家名表，只能按同年 Team 与 NOC 精确同名配对。2028 没有参赛表与设项表，用 2024 代表团和 738 小项做显式 proxy，不当作真实数据。

### 25.2 65 图型脏数据压测

`tools/fuzz_charts.py`（实现在 `mcmplot/tools/fuzz_charts.py`）从 smoke 测试录制 59 个图型的真实调用参数，再补 6 个未覆盖图型；对每个调用施加 9 类变异（30% NaN、5% inf、单类别、单行、重复索引、超长标签、常数列、5000 行、空表）：

```powershell
python tools\fuzz_charts.py
```

当前结果：**65 图型 / 471 用例 / 382 ok / 89 guard / 0 crash / 0 blank**。89 个 guard 都是图型自己的 `ValueError`（空表、单行、只有 1 个 x、类别不足、二分类输入等），属于受控拒绝，不是退化空图。报告在 `output/fuzz/fuzz_report.json` 与 `.md`。

压测暴露并修掉的代表性问题：

- `frame` 空表直接拒绝、数值列 ±inf 先转 NaN，避免大批空图和 NaN/Inf 轴范围；
- `_matrix` 对 pandas `to_numpy()` 只读数组赋值报错，改 `np.array(copy=True)`；
- `method_consistency_panel` 重复索引 `reindex` 失败，先按 method/category/value 去重；
- `ranking_bar` 概率条标注方向误判，`annotate_values` 增加显式 `horizontal`；
- `hist_kde` 常数列 `gaussian_kde` 奇异，`qq_plot`/`acf_pacf` 单行或空表低层报错；
- `grid_field` 增加 value 与 lon/lat 网格形状一致性检查；
- `box_compare` / `violin_compare` 无组、`radar_compare` 类别不足、`ensemble_spread`/`fan_chart` 只有 1 个 x 全部改为显式拒绝；
- LaTeX 浮动页 `\@fpsep` 弹性间距把两张图上下拉开半页，已在公共导言区固定。

`python tests\run_all.py` → **91/91**；`python -m mcmplot.cli docs` → 65 图型 + 3 工作流 / 96 PNG 一致；`tools/fuzz_charts.py` 根目录入口保持薄转发，避免第二份实现。

## 26. guard 验收口径：把"受控拒绝"变成可判定的契约（2026-12-04）

#025 留下一个悬而未决的问题：**92 个 guard 算不算合格？** 当时的判定是"看消息里有没有"至少/必须/为空"这类关键词"，靠猜——一条 `TypeError` 只要消息里带"至少"就会被误判成合格。本节把它换成可复跑、可回归的六条口径。

### 26.1 六条口径

| 编号 | 口径 | 判定方式 |
|---|---|---|
| R1 类型 | 受控拒绝只认 `ValueError`；其它异常类型一律算崩溃 | 按异常类型判定，不看消息内容 |
| R2 前置 | guard 必须在建 figure 之前抛出，不留半成品图 | 异常前后 `plt.get_fignums()` 差值 |
| R3 可执行 | 消息要能指明缺什么、怎么改 | 中文 + 动作词（至少/必须/需要/缺少/只接受…） |
| R4 自洽 | 阈值与实测值不矛盾；不暴露无效派生值与 numpy repr | 正则比对"至少 N"与"当前 M" |
| R5 不过严 | 清洗掉无效行后能画的数据不许被直接拒绝 | 清洗后重跑对照 |
| R6 中文 | 库层异常消息统一中文 | 字符集检查 |

判定器在 `mcmplot/tools/fuzz_charts.py`（`classify_exception` / `check_guard_message` / `sanitize_value`），契约测试在 `tests/test_fuzz_guards.py`（11 项），两边共用同一套规则——改判定逻辑必然打破契约测试，不会无声退化。

### 26.2 口径一落地就抓出 12 条不合格 guard

首次跑新口径（改消息之前）：**guard_bad=12**，全部是消息层问题：

- **8 条仍是英文**：`radar_facets` / `radar_delta` / `radar_array` / `radar_matrix` / `radar_band` / `box_annotated` / `acf_pacf` 等；
- **1 条自相矛盾**：`qq_plot` 报「至少需要 3 个有限值…；当前 60 个」——用户看到 60 只会更困惑。改成先判数量、再判是否为常数两条独立消息；
- **1 条暴露脏派生值**：`seasonal_decomposition` 报「当前 n=1, period=0」，`period=0` 本身是周期推断失败的产物，不该出现在用户面前；
- **2 条泄漏 numpy repr**：`[np.int64(0)]` → 改成 `[0]`。

### 26.3 顺带补上三个从没进过压测的图型

`framework`（分层框架图）、`add_north_arrow`、`add_scale_bar` **从未被压测覆盖**——后两个装饰器传 `ax=None` 会抛 `AttributeError`（崩溃而非受控拒绝）。现在：

- 两个装饰器显式要求已创建的坐标轴，缺轴给中文 `ValueError`；
- 压测新增"静态用例"通道：合法输入 + 退化输入各一条；
- 契约测试断言 **65 图型 + 3 工作流 = 68 个入口全部进压测集**，漏一个就红。

### 26.4 类型归一：用户输入路径不再抛 KeyError

`require_columns`（缺列）、`recommend`（未知意图 / 主图不在推荐里）、`radar_delta`（找不到基准 series）原来抛 `KeyError`——KeyError 的 str() 带引号，语义上也不是"字典查找失败"，而是"你的输入不合法"。统一改成 `ValueError`；`map_compliance` 的 strict 模式同理从 `RuntimeError` 改成 `ValueError`。

**库层（图表 + 工作流 + utils/style/latex/map_compliance）不再有任何 `raise KeyError` / `raise RuntimeError`**，契约测试用 AST 扫描源码守住这条。工具层（`tools/`）不受此限。

### 26.5 顺带查出的推荐器缺陷：推荐了却画不出来

口径一旦立起来，"合法输入必须能画"这条就自然延伸到推荐器：**用户拿到一条点开就报错的推荐没有价值**。把 17 个意图 × 6 组数据共 714 条推荐逐条 `call()` 实测，查出三类：

| 症状 | 根因 | 修法 |
|---|---|---|
| 3 行的表被推 `stage_heatmap` | 规则只看了列类型，没看行数 | 新增 `MIN_ROWS_REQUIRED`（15 个图型的最小样本量门槛） |
| 每组只有 1 行的表被推 `violin_compare` | 密度图要每组 ≥2 观测才有形状 | 改为每组 ≥2 观测才推 |
| 三个普通数值列被推 `surface_3d` | Z 是一维，matplotlib 抛底层错误；且"三个列 = 曲面"本身是伪造结构 | 只在 (lon, lat, value) 构成**完整网格**（行数 = 经度唯一值 × 纬度唯一值且无缺格）时才推，并现建二维高度场；`surface_3d` 入口补 Z 必须二维的显式 guard |

修完复测：**714 条推荐，0 条画不出来**；`surface_3d` 只在真网格数据里出现。契约测试 `test_recommended_charts_are_callable` 守住这条。

### 26.6 现状

```powershell
python tools\fuzz_charts.py
```

→ **68 图型 / 542 用例 / 450 ok / 92 guard / 0 guard_bad / 0 base_bad / 0 crash / 0 blank**，报告末尾给出 `gate: PASS`，不合格时退出码 1（可直接接 CI）。

两个新增口径给出的实证结论：

- **`base_bad=0`**：65 图型 + 3 工作流在**合法输入**下必须能画出图，不许被 guard 挡住；
- **`R5_strict=0`**：**92 个 guard 没有一个是过严的**——把无效行清洗掉之后仍然画不出来，拒绝是必要的。

`python tests\run_all.py` → **102/102**；`python -m mcmplot.cli docs` → 65 图型 + 3 工作流 / 96 PNG 一致。

---

## 27. Web 工作台：把推荐器变成能点的界面（2026-12-05，P6）

前面 26 节的能力都只能通过 Python / CLI 使用——想看"这组数据适合什么图"
必须先写代码。P6 补上这一层：**上传 CSV → 看画像 → 选意图 → 拿推荐 →
渲染预览 → 下载 PDF/PNG**，全部在浏览器里完成。

```powershell
pip install "mcmplot[web]"
$env:MCMPLOT_WEB_HOST = "127.0.0.1"
mcmplot web            # 或 python -m mcmplot.web
```

打开 <http://127.0.0.1:8765/>。`/docs` 是自动生成的 OpenAPI 文档。

### 27.1 分层

```
mcmplot/web/
├── config.py         环境变量集中校验（启动失败即退出）
├── errors.py         类型化错误 → HTTP 语义
├── logging_setup.py  结构化 JSON 日志 + 请求 ID
├── repository.py     内存会话仓储（TTL + 容量上限）
├── service.py        业务编排（推荐/渲染/体检）
├── roles.py          列角色修正（补推荐器的年份盲区）
├── api.py            控制器（只解析请求、格式化响应）
├── app.py            装配：中间件、CORS、安全头、健康检查
└── static/           前端（原生 JS，无构建步骤）
```

**Web 栈是可选依赖**：`fastapi` / `uvicorn` 不进核心依赖，不装也不影响
绘图库的任何功能——**`import mcmplot.web` 在没装 fastapi 时仍然成功**
（否则 `mcmplot.cli` 的其它子命令会被一起拖垮），此时调用 `create_app()`
会得到 `pip install "mcmplot[web]"` 的可执行提示而非裸 ImportError。
`tests/test_web.py` 在缺少 Web 依赖时整组跳过。

### 27.2 安全边界（三条硬约束）

**① 参数白名单。** HTTP 边界只允许覆写"列名角色"参数
（`x` / `y` / `hue` / `label` / `category` / `value` / `series` / `cols` …），
且新列名必须真实存在于该会话的数据表中。其它 kwargs（图幅、配色、
统计开关）**不接受外部传入**——否则等于开放任意参数注入，
图型函数的 `**kwargs` 会把未知键原样转发给 matplotlib。

**② 数据不出服务端。** `Recommendation.args` 里带着真实的 DataFrame，
它只存在于服务进程内存；HTTP 响应只有画像（列名、类型、基数），
**不含任何原始数据行**。会话过期或进程退出即清空。

**③ 参数校验先于业务判断。** 传了非法参数时，先报"参数不允许覆写"，
而不是先报"图型不可用"——否则错误信息把人引向错误方向。

CORS 用显式来源（**拒绝 `*`**，配置时直接抛错），安全头齐全，
API Key 可选（`MCMPLOT_WEB_API_KEY`），健康检查 `/api/health` 与
`/api/ready` 不鉴权（探针要能匿名访问）。

### 27.3 补上了推荐器的一个盲区

库里的 `profile_frame` 只把**紧凑日期格式**（如 `20200101`）与真正的
datetime 列认作时间轴。`year=2020` 这种**年份整数**会被当成普通数值列，
于是推荐器把 `year` 选成 y 轴指标，画出一根"年销量"的柱子。

Web 层提供**显式、可撤销**的修正（`overrides`）：

```json
POST /api/sessions/{id}/recommend?intent=trend
{"overrides": {"year": "datetime"}}
```

修完后 `line_band` 会正确地把 `year` 当 x 轴、`sales` 当 y 轴。
`GET /api/sessions/{id}/time_candidates` 会主动提示哪些列"像时间轴"。

**没有直接改 `profile_frame`**——它是全库共用的画像函数，改动会影响
既有推荐结果与数十条契约测试。选择权交回用户，默认行为不变。

### 27.4 接口一览

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` `/api/ready` | 健康 / 就绪探针（免鉴权） |
| GET | `/api/intents` | 17 个分析意图及其候选图型 |
| GET | `/api/settings` | 公开的运行配置（**不含** API Key） |
| POST | `/api/sessions` | 上传 CSV，返回会话 ID 与画像 |
| GET | `/api/sessions/{id}/profile` | 查看画像 |
| GET | `/api/sessions/{id}/time_candidates` | 疑似时间轴但被当数值的列 |
| POST | `/api/sessions/{id}/recommend` | 按意图推荐（可带 `overrides`） |
| POST | `/api/sessions/{id}/plan` | 成图方案（主图 + 互补辅助图） |
| POST | `/api/sessions/{id}/render` | 渲染，返回审查结论与图片 URL |
| GET | `/api/sessions/{id}/figures/{chart}.{png\|pdf}` | 下载图片 |
| DELETE | `/api/sessions/{id}` | 删除会话 |

渲染响应里的 `findings` 直接来自库内的 `figure_audit`——
**压字、越界、空白会被当场抓出来**，而不是等论文排版时才发现。

### 27.5 中文标题放 body，别放 URL

```bash
# 对：中文标题走请求体
curl -X POST -H "Content-Type: application/json" \
  -d '{"roles":{"x":"year","y":"sales"},"title":"销售趋势"}' \
  "http://127.0.0.1:8765/api/sessions/$SID/render?chart=line_band"
```

未编码的非 ASCII 字节会让 **HTTP 请求行本身失效**，uvicorn 直接返回
`Invalid HTTP request received.`，请求根本到不了应用层。查询参数里的
`title` 仍作兼容保留，但新代码应放 body。

### 27.6 三个真踩到的坑

1. **Windows 上 `pkill -f` 杀不掉 Python 进程。** 改代码后重启服务，
   旧进程仍占着端口，curl 全部打到旧代码上——连续几轮"验证"测的
   都是没改过的版本。**必须用 `taskkill //PID <pid> //F`**，
   并用 `netstat -ano | grep :8765` 确认端口已释放。

2. **静态资源被浏览器缓存。** 改了前端但页面没变，让人以为"改了没生效"。
   静态资源已加 `Cache-Control: no-store`；生产环境若要长缓存，
   应对文件名做版本化（`app.<hash>.js`）而不是靠缓存头。

3. **`from ..charts import recommend` 拿到的是函数不是模块。**
   `mcmplot.charts` 把函数 `recommend` 导出到了包级，遮蔽了同名子模块，
   于是 `rec_mod.INTENT_LIST` 报 `'function' object has no attribute`。
   常量要显式按模块路径导入。

4. **"可选依赖"差点只是嘴上说说。** 第一版在模块顶层 `import fastapi`，
   没装 fastapi 时 `import mcmplot.web` 直接 ImportError，
   `mcmplot.cli` 的其它子命令会被一起拖垮。
   用 `MetaPathFinder` 拦截模拟"未安装"才发现——注意 Python 3.12+ 已弃用
   `find_module` 协议，**用老写法写的拦截器不会生效，会给出假的"通过"**。
   已改为：顶层 try/except + `_NullRouter` 替身 + 真实导入延迟到
   `create_app()` 内部。

5. **注解字符串化会打断 FastAPI。** 把 `Request` 改成 `TYPE_CHECKING` 下的
   字符串注解后，FastAPI 的 `get_type_hints` 解析不到它，
   所有端点返回 400 "Field required"。运行时必须能拿到真实名字
   （缺依赖时用 `Any` 占位）。

### 27.7 验证（实测）

- `python tests\run_all.py` → **127 tests / 127 passed / 0 failed**（原 108 + Web 19）
- Web 契约测试 19/19：配置校验、参数白名单、越权列名、认证、错误结构、安全头
- 真实 HTTP 冒烟：上传 → 时间轴提示 → 带修正推荐 → 渲染 → 下载 PNG/PDF 全通
- **浏览器真实交互验证**（Chrome DevTools Protocol 驱动，非静态截图）：
  上传 → 6 张推荐卡片 → 点击渲染 → 预览图加载 → 体检结论显示 →
  角色编辑器展开（`x`/`y`/`hue` 单列 + `cols` 多列勾选）→
  **改 hue 并应用后预览图确实变化** → 体检仍通过
- wheel 71 个文件，含 `mcmplot/web/` 与 `web/static/*`（前端随包分发）
- **CI run #4 success**：Ubuntu 双 job（Python 3.11 / 3.12）各 11 步全绿，
  日志实测 `127 tests | 127 passed | 0 failed` —— Web 层跨平台通过

## 28. 图集装配：从工作台一键导出 LaTeX 图集（2026-12-06，P6 续）

上一节的 Web 工作台解决了"选图 + 出图 + 体检"，但论文里要的是**一组编号统一、能直接 `\input` 的图**。本节把 `figurebook` 装配能力接进工作台：勾选已渲染的图 → 自动编号 → 导出 LaTeX 片段 / 完整文档 → 尽力编译 PDF。

### 28.1 用法

```
上传 CSV → 选意图 → 点卡片渲染 → 点"加入图集"
→ 编辑图题 / 语言 / 文档标题 → "装配 / 刷新"
→ 下载 figures.tex（粘进已有论文）或 paper.tex（全文）
→ "编译 PDF"（需本机有 xelatex；缺引擎时给出安装提示，不报 500）
```

新增 API（均在 `/api/sessions/{id}/figurebook` 下）：

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/figurebook` | 图集清单 + 自检结论 |
| POST | `/figurebook/add?chart=` | 加入一张已渲染的图（body: `caption` / `label` / `width`） |
| POST | `/figurebook/remove?chart=` | 移除 |
| POST | `/figurebook/caption?chart=` | 改图题（不改编号） |
| POST | `/figurebook/reorder` | 重排并重新编号（body: `charts` 数组） |
| POST | `/figurebook/build` | 装配（body: `title` / `author` / `abstract`；query: `language=cn|en`） |
| GET | `/figurebook/fragment.tex` | 下载片段 |
| GET | `/figurebook/document.tex` | 下载完整文档 |
| POST | `/figurebook/compile` | 编译 PDF（引擎缺失给提示） |
| GET | `/figurebook/paper.pdf` | 下载编译产物 |

### 28.2 三条硬约束

1. **图集只认会话里已渲染的图。** `\includegraphics` 指向任意路径等价于一个任意文件读取原语——用户只能给"图型名"，PDF 由服务端从会话渲染产物里取。未渲染的图加入图集返回 404。
2. **文本一律过 `tex_escape`。** `build_paper` 的 title/author/abstract 是**原样写入**的（库层文档明确要求调用方自行转义），`%` `_` `$` `&` 不转义会直接破坏排版。图题在 `add` 时转义，文档标题在 `build` 时转义。
3. **片段里必须是相对路径。** PDF 与 tex 同目录，`\includegraphics{01_line_band.pdf}`；写服务端绝对路径会让用户下载后粘进自己论文必然编译失败。编号前缀保证顺序稳定。

### 28.3 本轮踩到的坑

1. **`\includegraphics` 曾写入服务端绝对路径。** 首轮装配把 `mkdtemp` 的完整路径传给了 registry，用户下载片段到自己机器上必然找不到图。已修为"写文件用绝对路径、传给 registry 用文件名"，并固化为测试断言（正则匹配含可选 `[width=...]`）。
2. **静态资源挂载收到的是类而不是实例。** 上一节可选依赖重构时 `_NoCacheStaticFiles.build()` 返回了类，`app.mount` 把类当 ASGI app 调用，静态资源全 500 而 API 测试全绿——潜伏两轮。已修为返回实例并补静态资源契约测试（`/` 与两个静态文件必须 200 + `no-store`）。
3. **编译失败只回 "exit 5"。** `compile_paper` 其实返回了完整 `log`，但服务层没透传。现在从日志里抽第一条 `!` 开头的 xelatex 错误行，并附 4000 字符日志尾部。

### 28.4 验证（实测）

- `python tests\run_all.py` → **134 tests / 134 passed / 0 failed**（原 127 + 图集 6 + 静态资源守护 1）
- 图集契约测试：只认已渲染图、编号连续、caption/标题转义、无双编号、**片段内相对路径**、重复/非法标签/非法 width 拒绝、移除重排、编译降级与 PDF 下载、空图集守护
- 真实 HTTP 端到端：上传 → 时间轴修正 → 推荐 → 渲染 → 加入图集 → 装配 → 编译 → 下载 `fragment.tex` / `paper.pdf`（35 KB，`%PDF` 头）
- **浏览器真实交互验证**（Chrome CDP，非静态截图）：上传 → 6 张卡片 → 渲染 → 加入图集 → 装配 → 自检通过 → 编译成功 → PDF 链接出现；截图目视图集面板编号/图题/下载链接齐全
- `tools\check_docs.py` 一致；`tools\fuzz_charts.py` gate PASS
