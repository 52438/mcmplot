# 65 图型脏数据压测 + guard 验收口径

- 图型：68；用例：542
- 汇总：{'ok': 450, 'guard': 92, 'guard_bad': 0, 'base_bad': 0, 'gate': 'PASS'}

- 闸门：PASS（要求 crash=0 / blank=0 / guard_bad=0 / base_bad=0）

## 验收口径

- R1 类型：受控拒绝只认 ValueError，其它异常类型一律算崩溃；
- R2 前置：guard 必须在建 figure 之前抛出，不留半成品图；
- R3 可执行：消息为中文且含动作词，能指明缺什么、怎么改；
- R4 自洽：阈值与实测值不矛盾，不暴露无效派生值与 numpy repr；
- R5 不过严：清洗掉无效行后能画的数据不得被直接拒绝；
- R6 中文：guard 消息统一中文。

## 崩溃

- 无

## 退化空图

- 无

## 不合格的受控拒绝（违反口径）

- 无

## 合法输入画不出来（base 失败）

- 无

## 受控拒绝明细（合格部分）

- `pair_matrix` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `grouped_bar` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `ranking_bar` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `box_compare` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `radar_compare` × `one_row`：ValueError: radar_compare 至少需要 3 个 category 和 1 个 series
- `radar_compare` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `line_band` × `one_row`：ValueError: line_band 至少需要 2 个不同 x 值；当前只有 1 个
- `line_band` × `constant`：ValueError: line_band 至少需要 2 个不同 x 值；当前只有 1 个
- `line_band` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `sensitivity_sweep` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `acf_pacf` × `one_row`：ValueError: series 至少需要 3 个有限值；当前只有 1 个
- `acf_pacf` × `empty`：ValueError: series 至少需要 3 个有限值；当前只有 0 个
- `heatmap_matrix` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `corr_heatmap` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `grid_field` × `one_row`：ValueError: grid_field 的 value 形状 (1, 3) 必须与经度/纬度网格 (2, 3) 一致
- `grid_field` × `empty`：ValueError: grid_field 的 value 形状 (0, 3) 必须与经度/纬度网格 (2, 3) 一致
- `scatter_map` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `scatter_fit` × `nan30`：ValueError: scatter_fit 没有可用的 (x, y) 有限值
- `scatter_fit` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `hist_kde` × `empty`：ValueError: hist_kde 没有可用的有限值
- `qq_plot` × `one_row`：ValueError: qq_plot 至少需要 3 个有限值；当前只有 1 个
- `qq_plot` × `constant`：ValueError: qq_plot 需要至少 2 个不同的值才能拟合分位数；当前 60 个值全部相同
- `qq_plot` × `empty`：ValueError: qq_plot 至少需要 3 个有限值；当前只有 0 个
- `network_graph` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `flow_diagram` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `stacked_bar` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `stacked_area` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `violin_compare` × `one_row`：ValueError: violin_compare 每组至少需要 2 个有限值
- `violin_compare` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `swarm` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `ridge` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `parallel_coords` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `kde_dist` × `one_row`：ValueError: kde_dist 至少需要 2 个有限值且不能全为常数；当前没有可绘制的组
- `kde_dist` × `constant`：ValueError: kde_dist 至少需要 2 个有限值且不能全为常数；当前没有可绘制的组
- `kde_dist` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `joint_scatter` × `one_row`：ValueError: joint_scatter 至少需要 2 行 (x, y) 同时有限的数据
- `joint_scatter` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `facet_panel` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `method_consistency_panel` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `dual_metric_bars` × `nan30`：ValueError: dual_metric_bars 没有可用数值：category/metric 至少需要一行有限值
- `dual_metric_bars` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `rank_disagreement` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `pca_biplot` × `one_row`：ValueError: pca_biplot 至少需要 2 个数值列和 3 行样本
- `pca_biplot` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `cluster_scatter` × `one_row`：ValueError: cluster_scatter 至少需要 2 个数值列和 3 行样本
- `cluster_scatter` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `k_selection` × `one_row`：ValueError: k_selection 至少需要 2 个数值列和 5 行样本
- `k_selection` × `constant`：ValueError: k_selection 需要至少 3 个不同样本；当前数据在标准化后只有 1 个
- `k_selection` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `dendrogram` × `one_row`：ValueError: dendrogram 至少需要 2 个数值列和 3 行样本
- `dendrogram` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `seasonal_decomposition` × `one_row`：ValueError: seasonal_decomposition 至少需要 2 个完整周期；当前只有 1 行数据，无法推断周期
- `seasonal_decomposition` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `changepoint_line` × `one_row`：ValueError: changepoint_line 至少需要 4 个有限点且 x 至少有 2 个不同值
- `changepoint_line` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `stage_heatmap` × `one_row`：ValueError: stage_heatmap 至少需要 4 个有效样本
- `stage_heatmap` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `evolution_snapshots` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `fan_chart` × `one_row`：ValueError: fan_chart 至少需要 2 个不同 x 值
- `fan_chart` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `ensemble_spread` × `one_row`：ValueError: ensemble_spread 至少需要 2 个不同 x 值才能画轨迹
- `ensemble_spread` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `forest_ci` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `tornado` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `exceedance_curve` × `one_row`：ValueError: exceedance_curve 至少需要 5 个有限值
- `exceedance_curve` × `empty`：ValueError: exceedance_curve 至少需要 5 个有限值
- `radar_facets` × `one_row`：ValueError: radar_facets 至少需要 1 个 series 和 3 个 category
- `radar_facets` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `radar_delta` × `one_row`：ValueError: radar_delta 需要一个基准 series 加至少 1 个对比 series，且 category 不少于 3 个
- `radar_delta` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `radar_array` × `one_row`：ValueError: radar_array 至少需要 3 个 category，且要同时给 series 与 condition
- `radar_array` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `radar_matrix` × `one_row`：ValueError: radar_matrix 至少需要 1 个指标簇，且每簇至少 3 个指标
- `radar_matrix` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `radar_band` × `one_row`：ValueError: radar_band 至少需要 3 个 category 和 1 个 series
- `radar_band` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `box_annotated` × `one_row`：ValueError: box_annotated 至少需要 2 个分组
- `box_annotated` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `raincloud` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `calibration_curve` × `one_row`：ValueError: ROC/校准曲线只接受二分类标签，实际有 1 类：0
- `calibration_curve` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `choropleth_map` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `pareto_front` × `one_row`：ValueError: pareto_front 至少需要 2 个候选方案
- `pareto_front` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `residual_panel` × `one_row`：ValueError: 残差诊断至少需要 3 个有效样本，实际 1
- `residual_panel` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `roc_curve` × `one_row`：ValueError: ROC/校准曲线只接受二分类标签，实际有 1 类：0
- `roc_curve` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `wordcloud` × `empty`：ValueError: 输入数据为空：至少需要一行有效记录
- `framework` × `degenerate`：ValueError: framework 至少需要 1 层
- `add_north_arrow` × `degenerate`：ValueError: add_north_arrow 需要一个已创建的坐标轴；请先调用出图函数拿到 (fig, ax) 再叠加指针
- `add_scale_bar` × `degenerate`：ValueError: add_scale_bar 需要一个已创建的坐标轴；请先调用出图函数拿到 (fig, ax) 再叠加比例尺
