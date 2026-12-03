# -*- coding: utf-8 -*-
"""通用图型模块：comparison / timeseries / dynamic / uncertainty / distribution /
matrix / spatial / network / extra / diagnostics / validation / clustering。"""
from . import (clustering, comparison, diagnostics, distribution, dynamic, extra,
               matrix, network, recommend, spatial, timeseries, tradeoff,
               uncertainty, validation)
from .clustering import cluster_scatter, dendrogram, k_selection, pca_biplot
from .comparison import (box_annotated, box_compare, grouped_bar, pareto,
                         radar_array, radar_band, radar_compare, radar_delta,
                         radar_facets, radar_matrix, raincloud,
                         ranking_bar, waterfall)
from .distribution import hist_kde, qq_plot, scatter_fit
from .matrix import confusion_matrix, corr_heatmap, heatmap_matrix
from .network import flow_diagram, network_graph
from .spatial import (add_north_arrow, add_scale_bar, choropleth_map,
                      grid_field, scatter_map)
from .timeseries import acf_pacf, line_band, sensitivity_sweep
from .tradeoff import pareto_front
from .dynamic import (changepoint_line, evolution_snapshots,
                      seasonal_decomposition, stage_heatmap)
from .uncertainty import (ensemble_spread, exceedance_curve, fan_chart,
                          forest_ci, tornado)
from .extra import (facet_panel, funnel, joint_scatter, kde_dist,
                    parallel_coords, pair_matrix, ridge, signed_bars,
                    stacked_area, stacked_bar, sunburst, surface_3d, treemap,
                    violin_compare, swarm, wordcloud)
from .diagnostics import dual_metric_bars, method_consistency_panel, rank_disagreement
from .validation import calibration_curve, residual_panel, roc_curve
from .recommend import (INTENTS, FrameProfile, Recommendation, chart_plan,
                        frame_features, profile_frame, recommend)

__all__ = [
    "comparison", "timeseries", "dynamic", "uncertainty", "distribution",
    "matrix", "spatial", "network", "extra", "diagnostics", "validation",
    "clustering", "tradeoff", "recommend",
    "pca_biplot", "cluster_scatter", "k_selection", "dendrogram",
    "seasonal_decomposition", "changepoint_line", "stage_heatmap",
    "evolution_snapshots", "fan_chart", "ensemble_spread", "forest_ci",
    "tornado", "exceedance_curve",
    "grouped_bar", "ranking_bar", "box_compare", "radar_compare", "waterfall", "pareto",
    "radar_facets", "radar_delta", "radar_array", "radar_matrix",
    "radar_band", "box_annotated", "raincloud",
    "line_band", "sensitivity_sweep", "acf_pacf",
    "scatter_fit", "hist_kde", "qq_plot",
    "heatmap_matrix", "corr_heatmap", "confusion_matrix",
    "grid_field", "scatter_map", "choropleth_map", "add_north_arrow", "add_scale_bar",
    "network_graph", "flow_diagram",
    "stacked_bar", "stacked_area", "signed_bars", "violin_compare", "swarm",
    "pair_matrix", "ridge", "parallel_coords", "treemap", "funnel", "sunburst",
    "surface_3d", "kde_dist", "joint_scatter", "facet_panel", "wordcloud",
    "method_consistency_panel", "dual_metric_bars", "rank_disagreement",
    "residual_panel", "calibration_curve", "roc_curve",
    "pareto_front",
    "Recommendation", "FrameProfile", "profile_frame", "frame_features", "recommend",
    "chart_plan", "INTENTS",
]

