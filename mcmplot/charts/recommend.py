# -*- coding: utf-8 -*-
"""recommend.py —— 规则版图型推荐器（路径 B）。

设计立场
--------
**不训练模型**。推荐结论由可读规则产生，每条推荐都带 ``reason``，
使用者可以逐条反驳或替换。这比黑箱分类器更适合"论文插图"这种
一次性的、要求可解释的决策场景。

工作流程
--------
1. ``profile_frame()`` —— 推断数据画像：列角色（数值/类别/时间/坐标）、
   基数、唯一值比例、正负号分布等；
2. ``recommend()`` —— 规则命中 → 打分 → 排序，输出
   ``Recommendation(name, reason, score, args)``；
3. ``chart_plan()`` —— 针对一个分析意图，给出"主图 + 辅助图"的成图方案。

规则来源
--------
* 图型库 ``mcmplot.charts`` 的实际函数签名与已知适用条件；
* 数据结构 → 图形语法的一一对应（组成→堆叠、相关→散点、时序→折线…）；
* 论文插图惯例（相关性图必须配分布诊断、排名必须配 Pareto 累计线）。

留好接口
--------
``recommend(..., backend="rules")`` 保留 ``backend`` 参数，未来若要换成
训练出来的分类器，只需实现同签名的 ``_backend`` 即可，调用方无感。
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .. import utils

# 图型的最小样本量门槛。数据不够时不推荐该图型——推荐一个 ``call()``
# 必然抛错的图型没有意义（实测 3 行表被推 stage_heatmap，直接报
# "至少需要 4 个有效样本"）。阈值与各图型入口的 guard 对齐；类别数、
# 分组数这类结构要求不在此表，由图型自身的 guard 兜底。
MIN_ROWS_REQUIRED: Dict[str, int] = {
    "seasonal_decomposition": 8,   # 至少 2 个周期（短序列按 period=4 计）
    "changepoint_line": 4,
    "stage_heatmap": 4,
    "acf_pacf": 3,
    "qq_plot": 3,
    "k_selection": 5,
    "dendrogram": 3,
    "pca_biplot": 3,
    "cluster_scatter": 3,
    "exceedance_curve": 5,
    "calibration_curve": 5,
    "roc_curve": 5,
    "residual_panel": 3,
    "line_band": 2,
    "pareto_front": 2,
}

__all__ = [
    "Recommendation",
    "FrameProfile",
    "profile_frame",
    "frame_features",
    "recommend",
    "chart_plan",
    "INTENTS",
]

# 已知分析意图 → 规则偏好的图型（用于排序加权，不做硬过滤）
INTENTS: Dict[str, List[str]] = {
    "compare": ["grouped_bar", "ranking_bar", "box_compare", "box_annotated",
                "violin_compare", "raincloud", "radar_compare", "swarm",
                "dual_metric_bars"],
    "multicriteria": ["radar_facets", "radar_delta", "radar_array",
                      "radar_matrix", "radar_band", "radar_compare",
                      "parallel_coords"],
    "tradeoff": ["pareto_front", "parallel_coords", "scatter_fit"],
    "trend": ["line_band", "stacked_area", "sensitivity_sweep", "ridge",
              "acf_pacf", "facet_panel"],
    "dynamic": ["seasonal_decomposition", "changepoint_line", "stage_heatmap",
                "evolution_snapshots", "line_band", "stacked_area"],
    "distribution": ["hist_kde", "kde_dist", "violin_compare", "ridge",
                     "qq_plot", "swarm", "box_compare", "raincloud"],
    "relationship": ["scatter_fit", "joint_scatter", "corr_heatmap",
                     "pair_matrix", "parallel_coords", "method_consistency_panel"],
    "composition": ["stacked_bar", "stacked_area", "treemap", "sunburst",
                    "funnel", "pareto", "wordcloud"],
    "ranking": ["ranking_bar", "pareto", "treemap", "rank_disagreement"],
    "geography": ["scatter_map", "choropleth_map", "grid_field",
                  "add_north_arrow", "add_scale_bar"],
    "flow": ["flow_diagram", "network_graph", "funnel", "workflow_diagram"],
    "hierarchy": ["sunburst", "treemap", "mindmap", "workflow_diagram"],
    "uncertainty": ["fan_chart", "ensemble_spread", "forest_ci", "tornado",
                    "exceedance_curve", "radar_band", "box_compare",
                    "box_annotated", "violin_compare", "raincloud",
                    "line_band", "ridgeline", "swarm", "kde_dist"],
    "consistency": ["method_consistency_panel", "rank_disagreement",
                    "dual_metric_bars", "corr_heatmap"],
    "clustering": ["pca_biplot", "cluster_scatter", "k_selection",
                   "dendrogram", "pair_matrix"],
    "grid": ["surface_3d", "grid_field", "heatmap_matrix"],
    "prediction": ["confusion_matrix"],
}

# 意图缺省值：未显式给出 intent 时用到的通用图型（做基础分）
_GENERIC_BONUS = 0.4

INTENT_LIST: List[str] = sorted(INTENTS)


def frame_features(data: Any, intent: str = "") -> Dict[str, float]:
    """把数据画像压成定长数值特征，供可选 ML 后端使用。

    规则版不依赖这个函数；它的存在是为了让训练脚本与推理共用同一套特征，
    避免「训练时一套、调用时另一套」这种常见事故。
    """
    p = profile_frame(data)
    cards = [p.cardinality.get(c, 0) for c in p.categorical]
    # 规则里真正决定「分组柱 vs 排名 vs 帕累托」的是类别基数落在哪一档，
    # 只用 max_cardinality 会把 200 行 ID 和 15 类厂商混为一谈。
    low_card = sum(2 <= c <= 12 for c in cards)
    mid_card = sum(13 <= c <= 50 for c in cards)
    high_card = sum(c > 50 for c in cards)
    dup_cat = sum(1 for c in p.categorical
                  if p.cardinality.get(c, 0) < p.n_rows)
    f: Dict[str, float] = {
        "log_rows": float(np.log1p(p.n_rows)),
        "n_cols": float(p.n_cols),
        "n_numeric": float(len(p.numeric)),
        "n_categorical": float(len(p.categorical)),
        "n_datetime": float(len(p.datetime)),
        "frac_numeric": len(p.numeric) / max(p.n_cols, 1),
        "has_lonlat": float(bool(p.lon and p.lat)),
        "n_index_like": float(len(p.index_like)),
        "n_id_like": float(len(p.id_like)),
        "max_cardinality": float(max(p.cardinality.values(), default=0)),
        "has_negative": float(sum(p.has_negative.values())),
        "monotonic_time": float(bool(p.monotonic_time)),
        "n_cat_lowcard": float(low_card),
        "n_cat_midcard": float(mid_card),
        "n_cat_highcard": float(high_card),
        "cat_card_ratio": float(max(cards, default=0)) / max(p.n_rows, 1),
        "n_dup_cat": float(dup_cat),
        "n_num_with_neg": float(sum(p.has_negative.values())),
    }
    for k in INTENT_LIST:
        f[f"intent={k}"] = 1.0 if k == intent else 0.0
    return f


@dataclass
class Recommendation:
    """一条图型推荐。"""

    name: str                      # mcmplot.charts 中的函数名
    reason: str                    # 命中的规则说明（可反驳、可替换）
    score: float                   # 排序分
    args: Dict[str, Any] = field(default_factory=dict)   # 建议的调用参数
    module: str = "charts"         # charts / workflows

    def call(self):
        """按建议参数直接调用该图型，返回 (fig, ax)。"""
        import importlib

        mod = importlib.import_module(f"mcmplot.{self.module}")
        fn = getattr(mod, self.name)
        kwargs = {k: v for k, v in self.args.items() if v is not None}
        return fn(**kwargs)

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "reason": self.reason,
                "score": round(self.score, 3), "args": self.args,
                "module": self.module}


@dataclass
class FrameProfile:
    """数据画像：推荐规则的输入。"""

    n_rows: int
    n_cols: int
    columns: List[str]
    numeric: List[str]
    categorical: List[str]
    datetime: List[str]
    lon: Optional[str] = None
    lat: Optional[str] = None
    id_like: List[str] = field(default_factory=list)
    index_like: List[str] = field(default_factory=list)
    cardinality: Dict[str, int] = field(default_factory=dict)
    has_negative: Dict[str, bool] = field(default_factory=dict)
    monotonic_time: bool = False
    n_groups: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_rows": self.n_rows, "n_cols": self.n_cols,
            "columns": self.columns, "numeric": self.numeric,
            "categorical": self.categorical, "datetime": self.datetime,
            "lon": self.lon, "lat": self.lat, "id_like": self.id_like,
            "index_like": self.index_like,
            "cardinality": self.cardinality, "has_negative": self.has_negative,
            "monotonic_time": self.monotonic_time,
        }


# ---------------------------------------------------------------- 画像推断

_LON_NAMES = ("lon", "lng", "long", "longitude", "经度", "x")
_LAT_NAMES = ("lat", "latitude", "纬度", "y")
_TIME_PAT = re.compile(r"(time|date|year|month|day|时刻|时间|日期|年|月)", re.I)


def _coord_name_hit(c: Any, candidates: Sequence[str]) -> bool:
    low = str(c).lower()
    if low in candidates:
        return True
    # 保留 latd / longd / lat_deg 这类常见缩写，但时间列不参与模糊匹配
    if _TIME_PAT.search(low):
        return False
    for k in candidates:
        if len(k) == 1:
            # x/y 必须独立成词：否则 "cyl" 里的 y 也会被当成纬度
            if re.search(rf"(?<![a-z]){re.escape(k)}(?![a-z])", low):
                return True
        elif k in low:
            return True
    return False


def _guess_coord(df: pd.DataFrame, candidates: Sequence[str],
                 lo: float, hi: float) -> Optional[str]:
    """按列名 + 数值范围双重判据识别经纬度。

    仅凭列名会误判：mpg 数据集的 ``year``（1999–2008）会被 ``y`` 模糊命中，
    必须再用经纬度物理范围校验，否则后续所有数值列排序都会被这个假坐标带偏。
    """
    def plausible(s: pd.Series) -> bool:
        v = pd.to_numeric(s, errors="coerce").dropna()
        if len(v) == 0:
            return False
        return bool(((v >= lo) & (v <= hi)).mean() >= 0.95)

    for c in df.columns:
        if _coord_name_hit(c, candidates) and plausible(df[c]):
            return c
    return None


def _is_index_like(df: pd.DataFrame, c: Any) -> bool:
    """识别行索引列：名字是 Unnamed/index/序号，或值恰好是 0..n-1 / 1..n。"""
    name = str(c).strip()
    if re.match(r"^(unnamed:?\s*\d*|index|idx|row_?id|row_?number|序号)$",
                name, re.I):
        return True
    # 列名带分位数语义时，取值恰好是 1..n 也不能当索引：
    # p10/q25 这类列在短序列上经常与行号重合，剔除它们会连带毁掉扇形图推荐。
    if re.match(r"^(?:p|q)\d{1,3}$", name, re.I) or _TIME_PAT.search(name):
        return False
    v = pd.to_numeric(df[c], errors="coerce")
    n = len(df)
    if n <= 1 or v.isna().any():
        return False
    a = v.to_numpy(dtype=float)
    return bool(np.array_equal(a, np.arange(n)) or
                np.array_equal(a, np.arange(1, n + 1)))


def _is_datetime_col(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
        return False
    sample = s.dropna().astype(str).head(20)
    if sample.empty:
        return False
    if _TIME_PAT.search(str(s.name)):
        return True
    # 尝试解析
    try:
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    except Exception:
        return False
    return parsed.notna().mean() > 0.8


def _is_compact_date_col(s: pd.Series) -> bool:
    """识别 YYYYMMDD 形式的整数日期列（如 NOAA 的 DATE=20140101）。

    反馈闭环（2026-12-01）抓到：这类列是 int64，原先只按 dtype 分类会被
    当成普通数值，导致时序规则完全不触发，trend 意图落到 scatter_fit。
    判据收紧到 100% 可解析且全为 8 位，避免把 20140101 量级的普通计数误判。
    """
    if not pd.api.types.is_integer_dtype(s):
        return False
    v = s.dropna()
    if v.empty or len(v) < 3:
        return False
    txt = v.astype("int64").astype(str)
    if not txt.str.fullmatch(r"(19|20)\d{6}").all():
        return False
    parsed = pd.to_datetime(txt, format="%Y%m%d", errors="coerce")
    return bool(parsed.notna().all())


def profile_frame(data: Any) -> FrameProfile:
    """推断 DataFrame 的结构画像（只读，不修改原数据）。"""
    df = utils.frame(data)
    index_like = [c for c in df.columns if _is_index_like(df, c)]
    numeric, categorical, datetime_cols = [], [], []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            if _is_compact_date_col(s):
                datetime_cols.append(c)
            # 行索引不是分析变量：留在原表里供追溯，但不参与图型推荐
            elif c not in index_like:
                numeric.append(c)
        elif _is_datetime_col(s):
            datetime_cols.append(c)
        else:
            categorical.append(c)

    lon = _guess_coord(df, _LON_NAMES, -180, 180)
    lat = _guess_coord(df, _LAT_NAMES, -90, 90)
    if lon and lon == lat:
        lon = lat = None

    cardinality = {c: int(df[c].nunique(dropna=True)) for c in df.columns}
    id_like = [c for c in df.columns
               if cardinality.get(c, 0) >= max(2, int(0.95 * len(df))) and c not in (lon, lat)]

    has_negative = {}
    for c in numeric:
        v = pd.to_numeric(df[c], errors="coerce")
        has_negative[c] = bool((v < 0).any())

    monotonic_time = False
    for c in datetime_cols:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            if df[c].is_monotonic_increasing:
                monotonic_time = True
        else:
            try:
                parsed = pd.to_datetime(df[c], errors="coerce")
                if parsed.is_monotonic_increasing:
                    monotonic_time = True
            except Exception:
                pass

    n_groups = {c: cardinality[c] for c in categorical}

    return FrameProfile(
        n_rows=len(df), n_cols=len(df.columns), columns=list(df.columns),
        numeric=numeric, categorical=categorical, datetime=datetime_cols,
        lon=lon, lat=lat, id_like=id_like, index_like=index_like,
        cardinality=cardinality,
        has_negative=has_negative, monotonic_time=monotonic_time,
        n_groups=n_groups,
    )


# ---------------------------------------------------------------- 规则引擎

def _hit(prof: FrameProfile, name: str, reason: str, score: float,
         args: Optional[Dict[str, Any]] = None,
         module: str = "charts") -> Recommendation:
    return Recommendation(name=name, reason=reason, score=score,
                          args=args or {}, module=module)


def _grid_matrix(df: pd.DataFrame, lon: str, lat: str, value: str):
    """把 (lon, lat, value) 转成完整网格的 ``(X, Y, Z)``。

    只有当数据恰好构成完整矩形网格（行数 = 经度唯一值 × 纬度唯一值，
    且没有缺失格子）时才返回矩阵，否则返回 ``None``——不完整网格画出的
    曲面会插值出并不存在的高程，属于伪造结构。
    """
    sub = df[[lon, lat, value]].dropna()
    if sub.empty:
        return None
    xs = np.sort(sub[lon].unique())
    ys = np.sort(sub[lat].unique())
    if len(xs) < 2 or len(ys) < 2 or len(sub) != len(xs) * len(ys):
        return None
    pivot = sub.pivot_table(index=lat, columns=lon, values=value, aggfunc="first")
    if pivot.isna().any().any():
        return None
    if len(pivot) != len(ys) or len(pivot.columns) != len(xs):
        return None
    X, Y = np.meshgrid(xs, ys)
    return X, Y, pivot.to_numpy(float)


def _aggregate(df: pd.DataFrame, category: str, values: Sequence[str],
               how: str = "mean") -> pd.DataFrame:
    """按 ``category`` 聚合数值列（一个类别多行时用）。

    直接把"一个类别多行"的原始表丢给排名图/双指标图，会把每一行都画成
    一根柱，导致柱与数值标注互相压字。推荐器在给这类图型建议时先聚合。
    """
    agg_map = {"mean": "mean", "sum": "sum", "median": "median",
               "max": "max", "min": "min", "first": "first"}
    keep = [category] + [v for v in values if v in df.columns]
    return (df.groupby(category, observed=True)[keep[1:]]
              .agg(agg_map.get(how, "mean")).reset_index())


def _pca_applicable(df: pd.DataFrame, cols: Sequence[str]) -> bool:
    """数据是否真的存在可压缩的低维结构（避免给无关列硬推 PCA）。

    实测：mpg 数据平均 |r|=0.53、前两主成分解释 90.7%，双标图有信息量；
    气象日值数据平均 |r|=0.11、前两主成分只解释 42--50%，载荷箭头挤成一团，
    画出来只是"看起来专业"的空图。判据满足其一即可：列间平均相关够强，
    或前两主成分解释率够高。
    """
    x = df[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    x = np.where(np.isnan(x), 0.0, x)
    sd = x.std(axis=0)
    x = (x - x.mean(axis=0)) / np.where(sd > 1e-9, sd, 1.0)
    # 常数列的标准差已置零，corrcoef 会产生 0/0 警告；这里按"无相关"处理。
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(x, rowvar=False)
    iu = np.triu_indices_from(corr, 1)
    r = np.abs(corr[iu])
    r = r[~np.isnan(r)]
    mean_r = float(r.mean()) if r.size else 0.0
    sv = np.linalg.svd(x, compute_uv=False)
    ratio = float((sv[:2] ** 2).sum() / max((sv ** 2).sum(), 1e-12))
    return mean_r >= 0.25 or ratio >= 0.60


def _radar_columns(df: pd.DataFrame, prof: FrameProfile):
    """识别「方案 × 指标」长表：一个低基数方案列 + 一个中低基数指标列。

    雷达图不该从任意类别列硬凑——两个类别列都必须是离散标签，
    且实际覆盖足够多的 (方案, 指标) 单元，否则画出来是稀疏折线而非雷达。
    """
    # 上限放到 14：准则簇场景常见 12 项指标，若排除它就会把「方案列」
    # 误当指标列、把「指标簇」误当方案，雷达语义整体颠倒。
    metrics = [c for c in prof.categorical if 3 <= prof.cardinality.get(c, 0) <= 14]
    series = [c for c in prof.categorical if 2 <= prof.cardinality.get(c, 0) <= 8]
    metric_words = ("metric", "criterion", "indicator", "index", "kpi",
                    "attribute", "variable", "feature")
    plan_words = ("plan", "scheme", "strategy", "option", "method", "model")
    condition_words = ("scenario", "year", "period", "season", "region",
                       "site", "case", "stage")
    cluster_words = ("cluster", "group", "family", "dimension", "domain")

    def role(name: str, want_metric: bool) -> int:
        s = str(name).lower()
        if want_metric:
            if any(w in s for w in metric_words):
                return 2
            if any(w in s for w in (plan_words + condition_words + cluster_words)):
                return -2
            return 0
        if any(w in s for w in plan_words):
            return 3
        if any(w in s for w in condition_words):
            return 1
        if any(w in s for w in cluster_words):
            return -2
        if any(w in s for w in metric_words):
            return -2
        return 0

    hits = []
    for m in metrics:
        for s in series:
            if s == m:
                continue
            covered = df[[s, m]].dropna().drop_duplicates().shape[0]
            if covered >= max(6, prof.cardinality.get(m, 0)):
                gap = prof.cardinality.get(m, 0) - prof.cardinality.get(s, 0)
                if gap <= 0:
                    continue
                hits.append((role(m, True) + role(s, False), gap, m, s))
    if not hits:
        return None, None
    # 先按列名语义定方向，再用基数差消歧；纯靠基数差会把
    # 「4 方案 × 3 场景 × 6 指标」里的场景误当方案。
    best = max(hits, key=lambda h: (h[0], h[1]))
    return best[2], best[3]


def _radar_group_column(df: pd.DataFrame, prof: FrameProfile,
                        metric: str, series: str):
    """在「方案 × 指标」之外找第三列，并判定它是场景还是指标簇。

    列名含 scenario/year/condition 一类词时作场景（radar_array），
    含 cluster/domain/group 一类词时作指标簇（radar_matrix）；
    名称无语义线索时按基数决定：指标多则优先拆簇，否则当场景。
    覆盖度不足半数的组合直接拒绝，避免从稀疏长表硬凑雷达。
    """
    expected = max(prof.cardinality.get(metric, 0) * prof.cardinality.get(series, 0), 1)
    for c in prof.categorical:
        if c in (metric, series):
            continue
        card = prof.cardinality.get(c, 0)
        if not 2 <= card <= 8:
            continue
        covered = df[[series, metric, c]].dropna().drop_duplicates().shape[0]
        if covered < 0.5 * expected:
            continue
        low = str(c).lower()
        if any(k in low for k in ("cluster", "group", "dimension", "domain",
                                  "category", "facet", "family", "criterion")):
            return c, "cluster"
        if any(k in low for k in ("scenario", "year", "period", "condition",
                                  "season", "case", "stage", "time", "regime")):
            return c, "condition"
        return c, "cluster" if card >= 3 and prof.cardinality.get(metric, 0) > 6 else "condition"
    return None, None


# ------------------------------------------------------- 动态/不确定性规则工具

_Q_PAT = re.compile(r"^(.*?)[\s_-]?(?:q|p)(\d{1,3})$", re.I)
_MEMBER_PAT = re.compile(r"(member|model|run|sim|scenario|ensemble)", re.I)


def _fan_columns(df: pd.DataFrame, numeric: Sequence[str]):
    """从列名识别分位数族：q10/q50/q90 或 pred_lo/pred/pred_hi。

    不按"数值大小接近"配对——气象表里的 TMIN/TMAX 会被误当成中心值的区间，
    画出来是一条假装很专业的假置信带。列名没有分位数语义就返回空。
    """
    groups = {}
    for c in numeric:
        m = _Q_PAT.match(str(c).strip())
        if m:
            groups[(m.group(1).strip().lower(), int(m.group(2)))] = c
    for stem in sorted({s for s, _ in groups}):
        mid = groups.get((stem, 50))
        if mid is None:
            mid = next((c for c in numeric
                        if str(c).lower() in ("median", "mean", "pred", "prediction", "fit")
                        or str(c).lower().startswith(stem + "_mean")), None)
        pairs = [(groups[(stem, lo)], groups[(stem, hi)])
                 for lo, hi in ((10, 90), (25, 75), (5, 95))
                 if (stem, lo) in groups and (stem, hi) in groups]
        if mid and pairs:
            return mid, pairs
    for c in numeric:
        m = re.match(r"^(.*?)[\s_-]?(?:lo|low|lower|lb)$", str(c).strip(), re.I)
        if not m:
            continue
        stem = m.group(1).strip().lower()
        hi = next((d for d in numeric if re.fullmatch(
            re.escape(stem) + r"[\s_-]?(?:hi|high|upper|ub)", str(d).strip(), re.I)), None)
        mid = next((d for d in numeric if str(d).strip().lower() in
                    (stem, "median", "mean", "pred") or str(d).lower().startswith(stem + "_mean")), None)
        if hi and mid and hi != mid:
            return mid, [(c, hi)]
    return None, []


def _tornado_columns(df: pd.DataFrame, prof: FrameProfile, numeric: Sequence[str]):
    """识别 low/base/high 三元组；只认列名语义，避免拿三个无关指标假装扰动。"""
    for c in numeric:
        m = re.match(r"^(.*?)[\s_-]?(?:low|lo|min)$", str(c).strip(), re.I)
        if not m:
            continue
        stem = m.group(1).strip().lower()
        high = next((d for d in numeric if re.fullmatch(
            re.escape(stem) + r"[\s_-]?(?:high|hi|max)", str(d).strip(), re.I)), None)
        base = next((d for d in numeric if re.fullmatch(
            re.escape(stem) + r"[\s_-]?(?:base|baseline|mean|mid)", str(d).strip(), re.I)), None)
        if high and base:
            label = next((c0 for c0 in prof.categorical
                          if re.search(r"param|factor|variable|name|item", str(c0), re.I)),
                         prof.categorical[0] if prof.categorical else None)
            return label, c, base, high
    return None, None, None, None


def _ordered_x(df: pd.DataFrame, prof: FrameProfile, exclude=()):
    """给无时间列的数据找一条可作横轴的有序数值列；实在没有才造行号列。"""
    if prof.datetime and prof.datetime[0] not in exclude:
        return df, prof.datetime[0]
    cands = [c for c in prof.numeric
             if c not in exclude and df[c].nunique(dropna=True) > 1]
    if cands:
        return df, max(cands, key=lambda c: df[c].nunique(dropna=True))
    out = df.copy()
    out["_order"] = np.arange(len(out))
    return out, "_order"


def _ci_table(df: pd.DataFrame, category: str, value: str) -> pd.DataFrame:
    """按组构造点估计与 95% 标准误区间（组内外都只读，不改原表）。"""
    sub = df.loc[:, [category, value]].dropna().copy()
    sub[value] = pd.to_numeric(sub[value], errors="coerce")
    sub = sub.dropna(subset=[value])
    agg = (sub.groupby(category, observed=True)[value]
           .agg(["mean", "std", "count"]).reset_index())
    sem = agg["std"] / np.sqrt(agg["count"].clip(lower=1))
    agg["_est"] = agg["mean"]
    agg["_lo"] = agg["mean"] - 1.96 * sem
    agg["_hi"] = agg["mean"] + 1.96 * sem
    return agg[[category, "_est", "_lo", "_hi"]]


def _low_card_cat(df: pd.DataFrame, prof: FrameProfile, lo: int = 2,
                  hi: int = 8, exclude=()) -> Optional[str]:
    return next((c for c in prof.categorical
                 if c not in exclude and lo <= prof.cardinality.get(c, 0) <= hi), None)


def _bin_column(df: pd.DataFrame, col: str, name: str = "_phase", n: int = 4):
    """把有序列等频分成 Q1..Qn，供无类别列的数据也能画阶段图。"""
    out = df.copy()
    vals = pd.to_datetime(out[col], errors="coerce") if pd.api.types.is_datetime64_any_dtype(out[col]) \
        else pd.to_numeric(out[col], errors="coerce")
    codes = pd.qcut(vals.rank(method="first"), n, labels=False, duplicates="drop")
    out[name] = ["Q%d" % (int(c) + 1) if pd.notna(c) else "NA" for c in codes]
    return out, name


def _stage_y_column(df: pd.DataFrame, prof: FrameProfile, snap_col: str):
    """演化小多图的纵轴：优先第二个低基数列，否则把时间/有序列分成四个阶段。"""
    other = _low_card_cat(df, prof, exclude=(snap_col,))
    if other:
        return df, other
    if prof.datetime:
        return _bin_column(df, prof.datetime[0])
    if prof.numeric:
        return _bin_column(df, prof.numeric[0])
    out = df.copy()
    out["_phase"] = [f"row{i}" for i in range(min(8, len(out)))] + ["rest"] * max(0, len(out) - 8)
    return out, "_phase"


def _rule_recommendations(prof: FrameProfile, df: pd.DataFrame) -> List[Recommendation]:
    """全部命中规则。"""
    out: List[Recommendation] = []
    cat = prof.categorical
    num = prof.numeric
    dtime = prof.datetime

    # --- 地理 ---
    if prof.lon and prof.lat:
        value = next((c for c in num if c not in (prof.lon, prof.lat)), None)
        out.append(_hit(prof, "scatter_map",
                        f"检测到经纬度列（{prof.lon}/{prof.lat}），"
                        f"且存在数值列 {value or '（无）'} 可作着色量",
                        6.0, {"data": df, "lon": prof.lon, "lat": prof.lat,
                              "value": value,
                              # 数值着色必须配色标，否则颜色无法解读
                              "colorbar": bool(value)}))
        # grid_field 需要 2D 规则格网（pcolormesh 要求 C 为二维）。
        # 反馈闭环抓到：散点经纬度数据（california_cities）也会命中这条规则，
        # 调用时抛 "not enough values to unpack"。用经纬度唯一值乘积是否等于
        # 行数来判定规则格网，不满足就不给这条候选。
        lon_n, lat_n = df[prof.lon].nunique(), df[prof.lat].nunique()
        is_regular_grid = bool(value and lon_n * lat_n == len(df) and lon_n > 1 and lat_n > 1)
        if is_regular_grid:
            out.append(_hit(prof, "grid_field",
                            "经纬度构成规则格网，可用等值线图表达空间格局",
                            5.0, {"lon": np.sort(df[prof.lon].unique()),
                                  "lat": np.sort(df[prof.lat].unique()),
                                  "value": df.pivot(index=prof.lat, columns=prof.lon,
                                                    values=value).to_numpy()}))

    # 没有经纬度、但列名明确是国家/省州时，才推荐区域填色；普通类别列
    # 不猜成地名（例如 method/model 不能拿去做 choropleth）。
    if not (prof.lon and prof.lat) and num:
        region_col = next((c for c in cat if any(k in c.lower() for k in
                           ("country", "nation", "state", "province", "region",
                            "国家", "省", "州"))), None)
        # 值若是 AL/CA 这类两三个字母的缩写，边界属性的全名（Alabama/
        # California）匹配不上，调用必失败。这类列可能是 FIPS 代码，
        # 不推 choropleth（反馈闭环 v5：11 次 call 失败全源于此）。
        region_vals = df[region_col].dropna().astype(str) if region_col else []
        abbreviation = bool(len(region_vals) and
                            region_vals.str.len().mean() <= 3)
        if region_col and not abbreviation:
            level = "provinces" if any(k in region_col.lower() for k in
                                       ("state", "province", "省", "州")) else "countries"
            out.append(_hit(prof, "choropleth_map",
                            f"区域列 {region_col} + 数值列 {num[0]}，可匹配离线边界填色",
                            5.6, {"data": df, "region": region_col,
                                  "value": num[0], "level": level,
                                  "colorbar": True, "colorbar_label": num[0]}))

    # 词频表：列名明确是词/关键词/主题时才推词云，普通高基数类别列不推
    # （城市名、厂商名做成词云没有分析意义，仍走排名图）。
    if num:
        term_col = next((c for c in cat if any(k in c.lower() for k in
                         ("word", "term", "keyword", "token", "词", "关键词", "主题"))), None)
        if term_col:
            out.append(_hit(prof, "wordcloud",
                            f"词项列 {term_col} + 数值列 {num[0]}，词云可快速呈现主题权重",
                            4.6, {"data": df, "word": term_col, "weight": num[0]}))

    # --- 时间序列 ---
    if dtime:
        t = dtime[0]
        # YYYYMMDD 整数列转成真日期再交给绘图函数，否则 x 轴是 20140101 这样的
        # 巨大数值（刻度不可读，且时序语义丢失）。原表保持只读。
        plot_df = df
        if _is_compact_date_col(df[t]):
            plot_df = df.copy()
            plot_df[t] = pd.to_datetime(df[t].astype("int64").astype(str),
                                        format="%Y%m%d", errors="coerce")
        y = num[0] if num else None
        if y:
            out.append(_hit(prof, "line_band",
                            f"时间列 {t} + 数值列 {y}，时序趋势的标准表达",
                            5.5, {"data": plot_df, "x": t, "y": y}))
        if len(num) >= 2:
            out.append(_hit(prof, "stacked_area",
                            f"时间列 {t} + {len(num)} 个数值列，适合展示构成随时间变化",
                            4.2, {"data": plot_df, "x": t, "cols": num[:4],
                                  "ylabel": num[0]}))
        if len(cat) >= 1:
            out.append(_hit(prof, "facet_panel",
                            f"时间列 {t} 可按分组变量 {cat[0]} 分面，比较各组走势",
                            4.0, {"data": plot_df, "x": t, "y": y, "row": cat[0]}))

    # --- 动态时序 ---
    # 只有先回答"何时变、是否周期、分组格局怎么迁移"，折线图才不只是好看。
    if dtime and num:
        t, y = dtime[0], num[0]
        if len(plot_df) >= 24:
            out.append(_hit(prof, "seasonal_decomposition",
                            f"时间列 {t} 有 {len(plot_df)} 期，足以分离趋势/季节/残差",
                            5.8, {"data": plot_df, "x": t, "y": y, "period": 12}))
        if len(plot_df) >= 16:
            out.append(_hit(prof, "changepoint_line",
                            f"对 {y} 做二分变点搜索，定位结构性转折而非只看平滑曲线",
                            5.0, {"data": plot_df, "x": t, "y": y}))
        snap = _low_card_cat(df, prof, exclude=(t,))
        if snap and len(plot_df) >= 12:
            out.append(_hit(prof, "stage_heatmap",
                            f"时间 × {snap} 的阶段演化热力图，可看出哪一组先变化",
                            4.8, {"data": plot_df, "x": t, "y": snap, "value": y}))
            ydf, ycol = _stage_y_column(plot_df, prof, snap)
            out.append(_hit(prof, "evolution_snapshots",
                            f"按 {snap} 切成时间截面，统一横轴尺度比较各组",
                            4.6, {"data": ydf, "group": snap, "y": ycol, "value": y}))
    if not dtime and num:
        xdf, xcol = _ordered_x(df, prof, exclude=(num[0],))
        if len(xdf) >= 12:
            out.append(_hit(prof, "changepoint_line",
                            f"沿 {xcol} 排序后检验 {num[0]} 的结构变点",
                            4.8, {"data": xdf, "x": xcol, "y": num[0]}))
        snap = _low_card_cat(df, prof)
        if snap and len(num) >= 2 and xcol != "_order":
            out.append(_hit(prof, "stage_heatmap",
                            f"{xcol} 分箱 × {snap} 的均值热力图，展示分组随序量变化",
                            4.4, {"data": xdf, "x": xcol, "y": snap, "value": num[0]}))
        elif len(num) >= 2 and xcol != "_order":
            sdf, ycol = _bin_column(xdf, xcol, "_phase")
            out.append(_hit(prof, "stage_heatmap",
                            f"把 {xcol} 分成四个阶段，观察 {num[0]} 的逐段演化",
                            4.4, {"data": sdf, "x": xcol, "y": ycol,
                                  "value": num[0]}))
        if snap:
            ydf, ycol = _stage_y_column(df, prof, snap)
            if ycol != snap:
                out.append(_hit(prof, "evolution_snapshots",
                                f"按 {snap} 分面看 {num[0]} 的分布迁移",
                                4.2, {"data": ydf, "group": snap, "y": ycol,
                                      "value": num[0]}))

    # --- 不确定性 ---
    # 列名带分位数语义才推扇形图：TMIN/TMAX 这类气象极值不是预测区间。
    mid, bands = _fan_columns(df, num)
    if mid and bands:
        xdf, xcol = _ordered_x(df, prof, exclude=tuple([mid] + [c for p in bands for c in p]))
        out.append(_hit(prof, "fan_chart",
                        f"{mid} 与分位列 {bands[0]} 构成预测区间，扇形图表达区间随序量变化",
                        5.6, {"data": xdf, "x": xcol, "center": mid, "bands": bands}))
    lab, lo, base, high = _tornado_columns(df, prof, num)
    if base:
        tdf, lab = (df, lab) if lab else (df.assign(_item=[str(i) for i in range(len(df))]), "_item")
        out.append(_hit(prof, "tornado",
                        f"{lo}/{base}/{high} 是标准的基准+扰动结构，龙卷风图按影响排序",
                        5.4, {"data": tdf, "label": lab, "low": lo,
                              "base": base, "high": high}))
    if dtime and cat and num:
        member = next((c for c in cat if _MEMBER_PAT.search(str(c))
                       and 3 <= prof.cardinality.get(c, 0) <= 30), None)
        if member:
            out.append(_hit(prof, "ensemble_spread",
                            f"{member} 是模型/成员标识，用细线+均值带展示集合分歧",
                            5.2, {"data": df, "x": dtime[0], "y": num[0],
                                  "member": member}))
    else:
        mcol = [c for c in num if _MEMBER_PAT.search(str(c))]
        if len(mcol) >= 3:
            xdf, xcol = _ordered_x(df, prof, exclude=tuple(mcol))
            out.append(_hit(prof, "ensemble_spread",
                            f"{len(mcol)} 个成员列，用细线+均值带展示集合分歧",
                            4.8, {"data": xdf, "x": xcol, "y": mcol[0],
                                  "members": df[mcol].to_numpy(float)}))
    if cat and num:
        c0, v0 = cat[0], num[0]
        counts = df.groupby(c0, observed=True)[v0].count()
        usable = list(counts[counts >= 2].index)
        if usable:
            ci = _ci_table(df[df[c0].isin(usable)], c0, v0)
            out.append(_hit(prof, "forest_ci",
                            f"{c0} 各组有重复观测，森林图给出均值与 95% 标准误区间",
                            # 分数压在 ridge/scatter_fit 之下：无真日期列的数据
                            # （如 births.csv 的 year/month/day）请求 trend 时，
                            # 不能让森林图抢走趋势意图的首位。
                            5.0, {"data": ci, "category": c0, "value": "_est",
                                  "lo": "_lo", "hi": "_hi"}))
    if num:
        v0 = num[0]
        vals = pd.to_numeric(df[v0], errors="coerce").dropna()
        if len(vals) >= 5:
            out.append(_hit(prof, "exceedance_curve",
                            f"{v0} 的超越概率曲线，可直接读出 95% 分位阈值",
                            4.6, {"values": vals,
                                  "thresholds": [float(vals.quantile(0.95))],
                                  "xlabel": v0}))

    # --- 聚类 / 降维 ---
    # O 奖论文图题里 cluster_pca 出现 4 次（仅次于 map/line_trend/distribution），
    # 但只在多数值列且样本足够时才有统计意义。hue 仅在低基数列上启用：
    # 高基数列做颜色分组会让图例膨胀，且标签压字风险由反馈闭环实测确认。
    if len(num) >= 3 and len(df) >= 8:
        cluster_cols = num[:8]
        hue_col = next((c for c in cat if prof.cardinality.get(c, 99) <= 8), None)
        if _pca_applicable(df, cluster_cols):
            out.append(_hit(prof, "pca_biplot",
                            f"{len(num)} 个数值列存在低维结构，双标图同时呈现样本分组与变量载荷",
                            4.8, {"data": df, "cols": cluster_cols, "hue": hue_col}))
            out.append(_hit(prof, "cluster_scatter",
                            f"{len(num)} 个数值列支持聚类，散点图展示分组与质心",
                            4.6, {"data": df, "cols": cluster_cols, "hue": hue_col}))
        out.append(_hit(prof, "k_selection",
                        "肘部曲线 + 轮廓系数联合确定聚类数，并检验数据是否存在可分离结构",
                        4.6, {"data": df, "cols": cluster_cols}))
        out.append(_hit(prof, "dendrogram",
                        "层次聚类树状图展示样本的嵌套分组结构",
                        3.9, {"data": df, "cols": cluster_cols}))

    # --- 单变量分布 ---
    # 原先只在「单数值列 + 无类别列」时生成分布图，导致多列表 requesting
    # distribution 意图时候选全空，最终返回排名图/散点图。改为有数值列即可。
    if num:
        v = num[0]
        alone = len(num) == 1 and not cat
        out.append(_hit(prof, "hist_kde",
                        (f"仅一个数值列 {v}，直方图 + 核密度是分布的首选表达" if alone
                         else f"先看 {v} 的边际分布，再谈组间差异或相关关系"),
                        4.5, {"values": df[v], "xlabel": v}))
        out.append(_hit(prof, "kde_dist",
                        f"{v} 的核密度曲线，可与直方图互校带宽选择",
                        4.0, {"data": df, "x": v, "xlabel": v}))
        out.append(_hit(prof, "qq_plot",
                        "单变量分布需配正态性检验图（QQ 图）作为稳健性证据",
                        3.0, {"values": df[v]}))

    # --- 类别 × 数值 ---
    if cat and num:
        c0, y0 = cat[0], num[0]
        groups = prof.cardinality.get(c0, 0)
        # 一个类别对应多行 → 排名类/双指标类图型必须先聚合，否则柱与标注互压
        multi_row = bool(df[c0].duplicated().any())
        agg_df = _aggregate(df, c0, [y0]) if multi_row else df
        if 2 <= groups <= 12:
            out.append(_hit(prof, "grouped_bar",
                            f"类别 {c0}（{groups} 组）× 数值 {y0}，分组柱状图",
                            5.0, {"data": df, "x": c0, "y": y0}))
            out.append(_hit(prof, "box_compare",
                            f"同一分组下 {y0} 的离散程度，用箱线图比柱状图更能暴露异常",
                            4.4, {"data": df, "x": c0, "y": y0}))
            repeated = [v for v, n in df.groupby(c0, observed=True)[y0].count().items() if n >= 3]
            if len(repeated) >= 2:
                out.append(_hit(prof, "box_annotated",
                                f"{c0} 各组有重复观测，箱线图叠加 Mann-Whitney 检验"
                                "与 Bonferroni 校正，区分'看起来不同'和'统计显著'",
                                4.2, {"data": df[df[c0].isin(repeated)],
                                      "x": c0, "y": y0}))
                out.append(_hit(prof, "raincloud",
                                "雨云图同时给出分布形状、四分位与原始样本，避免箱线丢失双峰信息",
                                3.9, {"data": df[df[c0].isin(repeated)],
                                      "x": c0, "y": y0}))
            # 密度图每组至少要 2 个观测才有形状；每组只有 1 个值时
            # violin_compare 会在入口被拒——不推荐一条点开就报错的建议。
            multi_obs = [v for v, n in df.groupby(c0, observed=True)[y0].count().items()
                         if n >= 2]
            if len(multi_obs) >= 2:
                out.append(_hit(prof, "violin_compare",
                                "组间分布形状对比（密度）比箱线图更完整",
                                3.8, {"data": df, "x": c0, "y": y0}))
            out.append(_hit(prof, "ridge",
                            f"多组 {y0} 的分布脊图，适合组数较多（{groups}）时排布",
                            3.2, {"data": df, "x": y0, "hue": c0}))
        if groups >= 8:
            out.append(_hit(prof, "ranking_bar",
                            f"类别 {c0} 有 {groups} 个取值，排名条形图比柱状图更易读"
                            + ("（原始表一个类别多行，已按类别取均值聚合）" if multi_row else ""),
                            5.2, {"data": agg_df, "category": c0, "value": y0}))
            out.append(_hit(prof, "pareto",
                            "排名图应配 Pareto 累计曲线，给出少数关键项的贡献占比",
                            4.0, {"labels": list(agg_df[c0]),
                                  "values": list(agg_df[y0]),
                                  # Pareto 表达"关键少数"，类别太多既不可读也无意义
                                  "top": min(12, len(agg_df))}))
        if len(num) >= 2:
            dual_df = _aggregate(df, c0, num[:2]) if multi_row else df
            out.append(_hit(prof, "dual_metric_bars",
                            f"类别 {c0} 同时有 {num[0]} 与 {num[1]} 两个量级不同的指标，"
                            "双轴柱线图可避免量纲混淆"
                            + ("（原始表一个类别多行，已按类别取均值聚合）" if multi_row else ""),
                            4.6, {"data": dual_df, "category": c0,
                                  "metric_a": num[0], "metric_b": num[1]}))

    # --- 多准则雷达 ---
    # 只在「方案 × 指标」结构成立时给候选；分数低于分组柱，
    # 显式 multicriteria 意图才把它抬到首位。
    r_metric, r_series = _radar_columns(df, prof)
    if r_metric and r_series and num:
        base = df[r_series].dropna().iloc[0]
        out.append(_hit(prof, "radar_facets",
                        f"{r_series}（{prof.cardinality.get(r_series)} 个方案）× "
                        f"{r_metric}（{prof.cardinality.get(r_metric)} 项指标）构成多准则评价，"
                        "小多图雷达共用标尺避免逐图归一后失真",
                        4.3, {"data": df, "category": r_metric,
                              "series": r_series, "value": num[0]}))
        out.append(_hit(prof, "radar_delta",
                        f"以 {r_series}={base} 为基准画差值雷达，直接读出各方案的优劣方向",
                        4.0, {"data": df, "category": r_metric,
                              "series": r_series, "value": num[0], "baseline": base}))
        # 重复观测必须在「方案 × 指标 × 其他分类维度」全部固定后仍存在；
        # 否则不同场景/指标簇的取值会被误当作同一分布的重复样本。
        others = [c for c in prof.categorical if c not in (r_series, r_metric)]
        repeats = df.groupby([r_series, r_metric] + others, observed=True).size()
        if len(repeats) and int(repeats.max()) > 1:
            out.append(_hit(prof, "radar_band",
                            f"每个 ({r_series}, {r_metric}) 单元有重复观测，"
                            "中位数雷达配 25--75% 分位带，直接展示评价不确定性",
                            4.2, {"data": df, "category": r_metric,
                                  "series": r_series, "value": num[0]}))
        gcol, gkind = _radar_group_column(df, prof, r_metric, r_series)
        if gcol and gkind == "condition":
            out.append(_hit(prof, "radar_array",
                            f"{gcol} 给出第二层分组，场景×方案的二维雷达阵列可看优势是否稳定",
                            4.1, {"data": df, "category": r_metric,
                                  "series": r_series, "value": num[0],
                                  "condition": gcol}))
        elif gcol and gkind == "cluster":
            biggest = int(df.groupby(gcol, observed=True)[r_metric].nunique().max())
            if biggest >= 3:
                out.append(_hit(prof, "radar_matrix",
                                f"按 {gcol} 把 {prof.cardinality.get(r_metric)} 项指标拆成准则簇，"
                                "每簇一幅小雷达，避免多边形互相缠绕",
                                4.1, {"data": df, "category": r_metric,
                                      "series": r_series, "value": num[0],
                                      "cluster": gcol}))

    # --- 两个数值：关系 ---
    if len(num) >= 2:
        x0, y0 = num[0], num[1]
        out.append(_hit(prof, "scatter_fit",
                        f"两个数值列 {x0}/{y0}，散点 + 拟合线是相关关系的基本图",
                        5.2, {"data": df, "x": x0, "y": y0}))
        out.append(_hit(prof, "joint_scatter",
                        "散点图应配边际分布，否则无法判断相关是否由分布差异造成",
                        4.4, {"data": df, "x": x0, "y": y0}))
        out.append(_hit(prof, "corr_heatmap",
                        f"{len(num)} 个数值列的相关矩阵，可快速定位共线性",
                        3.6, {"data": df, "cols": num}))
        # 帕累托前沿：低基数列每个取值恰好一行（一方案一行两个目标）。
        # 判据刻意收窄——重复观测的数据画散点更合适，不该被误判成方案表。
        for c0 in cat:
            card = prof.cardinality.get(c0, 0)
            if not (2 <= card <= 30):
                continue
            counts = df.groupby(c0, observed=True).size()
            if len(counts) == card and int(counts.max()) == 1 and card >= 3:
                out.append(_hit(prof, "pareto_front",
                                f"{c0} 每行一个候选方案、{x0}/{y0} 是两个目标，"
                                "帕累托前沿能区分非支配方案与被支配方案",
                                4.1, {"data": df, "x": x0, "y": y0, "label": c0}))
                break
    if len(num) >= 3:
        out.append(_hit(prof, "pair_matrix",
                        f"{len(num)} 个数值列，成对关系矩阵可一次看全所有两两组合",
                        4.4, {"data": df, "cols": num[:6]}))
        out.append(_hit(prof, "parallel_coords",
                        f"多指标 {num[:4]} 的整体权衡结构，平行坐标适合看取舍",
                        3.4, {"data": df, "cols": num[:5]}))

    # --- 正负值 ---
    neg_cols = [c for c in num if prof.has_negative.get(c)]
    if neg_cols and len(neg_cols) == 1:
        c0 = neg_cols[0]
        out.append(_hit(prof, "signed_bars",
                        f"{c0} 同时含正负值，正负柱状图能直接表达增益与损失方向",
                        4.8, {"labels": list(df[cat[0]]) if cat else list(df.index),
                              "values": list(df[c0])}))

    # --- 网格型数据 ---
    # 只有 (lon, lat, value) 恰好构成完整网格时才推曲面图：三个普通数值列
    # 不是曲面，直接喂给 surface_3d 会得到 matplotlib 的底层报错；把散点
    # 说成高度场也是伪造结构。
    if prof.lon and prof.lat:
        vcol = next((c for c in num if c not in (prof.lon, prof.lat)), None)
        if vcol is not None:
            grid = _grid_matrix(df, prof.lon, prof.lat, vcol)
            if grid is not None:
                X, Y, Z = grid
                out.append(_hit(prof, "surface_3d",
                                f"{prof.lon}/{prof.lat} 构成完整网格，"
                                f"曲面可表达 {vcol} 的高度场",
                                3.8, {"X": X, "Y": Y, "Z": Z}))

    # --- 网络 / 流 ---
    lower = {str(c).lower(): c for c in df.columns}
    if "source" in lower and "target" in lower:
        out.append(_hit(prof, "flow_diagram",
                        "存在 source/target 列，是流/桑基结构的直接信号",
                        5.5, {"flows": df, "source": lower["source"],
                              "target": lower["target"]}))
    if {"id", "source", "target"} <= set(lower):
        out.append(_hit(prof, "network_graph",
                        "id/source/target 三列齐全，可直接构建节点-边网络",
                        5.0, {"nodes": df, "edges": df, "node_id": lower["id"],
                              "source": lower["source"], "target": lower["target"]}))

    # --- 混淆矩阵 ---
    # 反馈闭环（2026-12-01）抓到 16 次崩溃：把基数=1 的元数据列
    # （STATION / STATION_NAME）当成真值-预测列，传给只接受数值的 to_array
    # 会抛 ValueError。真值/预测必须是同一取值空间的**多类别标签**，
    # 且 confusion_matrix 函数要求数值，故这里加三道判据。
    cm_pairs = [
        (a, b) for a in cat for b in cat
        if a != b
        and 2 <= prof.cardinality.get(a, 0) <= 6
        and 2 <= prof.cardinality.get(b, 0) <= 6
        and set(df[a].dropna().unique()) == set(df[b].dropna().unique())
        and pd.api.types.is_numeric_dtype(df[a])
        and pd.api.types.is_numeric_dtype(df[b])
    ]
    if cm_pairs:
        a, b = cm_pairs[0]
        out.append(_hit(prof, "confusion_matrix",
                        f"两个低基数数值类别列 {a}/{b} 取值空间一致，构成真值-预测对照",
                        4.8, {"y_true": df[a], "y_pred": df[b]}))

    # --- 层级结构 ---
    if "parent" in lower and len(df):
        out.append(_hit(prof, "sunburst",
                        "存在 parent 列，暗示层级结构，旭日图可表达嵌套占比",
                        4.4, {"labels": df[cat[0]] if cat else df.index,
                              "parents": df[lower["parent"]]}))

    return out


def _rule_prior_config() -> Optional[Dict[str, Any]]:
    """读取路径 1 产出的论文频率先验配置。

    ``MCM_RULE_PRIOR=0/off/none`` 可显式关闭；指向文件路径则改用该文件。
    配置不存在时返回 None，行为与引入本机制之前完全一致。
    """
    import json
    from .. import resources as _res
    env = os.environ.get("MCM_RULE_PRIOR")
    if env and env.strip().lower() in ("0", "off", "none", "false"):
        return None
    path = env if env and os.path.exists(env) else _res.resource_path("rule_prior.json")
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            cfg = json.load(fh)
        if float(cfg.get("prior_weight", 0)) <= 0 or float(cfg.get("tie_eps", 0)) <= 0:
            return None
        if not isinstance(cfg.get("chart_weights"), dict):
            return None
        return cfg
    except (OSError, ValueError, TypeError):
        return None


def _apply_rule_prior(recs: List[Recommendation], cfg: Optional[Dict[str, Any]],
                      intent: Optional[str] = None) -> List[Recommendation]:
    """近似同分区间内施加论文频率弱先验，理由带前缀，可反驳。

    ``mismatch_only`` 配置下，Top1 已在意图偏好表内时完全不介入——
    论文频率只用于挽救规则没命中意图的 case，不覆盖正确的语义决策。
    """
    if not cfg or len(recs) < 2:
        return recs
    if cfg.get("mismatch_only") and intent and intent in INTENTS \
            and recs[0].name in INTENTS[intent]:
        return recs
    lam = float(cfg["prior_weight"])
    eps = float(cfg["tie_eps"])
    weights = cfg["chart_weights"]
    top = recs[0].score
    scored: List[Tuple[float, int, Recommendation]] = []
    for i, r in enumerate(recs):
        adj = r.score + (lam * float(weights.get(r.name, 0.0))
                         if top - r.score <= eps else 0.0)
        scored.append((adj, i, r))
    scored.sort(key=lambda x: (-x[0], x[2].name))
    return [replace(r, reason=f"[论文频率先验 +{a - r.score:.2f}] {r.reason}")
            if a > r.score + 1e-9 else r for a, _i, r in scored]


def recommend(data: Any, intent: Optional[str] = None, top: int = 5,
              include_workflows: bool = True, backend: str = "rules",
              model_path: Optional[str] = None) -> List[Recommendation]:
    """根据数据画像与分析意图推荐图型。

    Parameters
    ----------
    data : DataFrame / dict / ndarray
    intent : str, optional
        分析意图，见 :data:`INTENTS`。``None`` 表示不偏向任何意图。
    top : int
        返回条数。
    include_workflows : bool
        是否考虑流程图 / 思维导图等非数据图型。
    backend : {"rules", "ml"}
        ``"rules"``（默认）是规则引擎；``"ml"`` 用蒸馏分类器把预测图型
        提到首位，其余候选与理由仍来自规则，因此可解释性不变。
        ML 模型路径由 ``model_path`` 或环境变量 ``MCM_RECOMMENDER_MODEL`` 给出。
    model_path : str, optional
        joblib 模型路径。找不到时抛 FileNotFoundError，不静默回退。

    Returns
    -------
    list[Recommendation]
    """
    df = utils.frame(data)
    prof = profile_frame(df)
    recs = _rule_recommendations(prof, df)

    # 样本量不够的图型直接不推荐：用户拿到一条"点了就报错"的推荐没有价值
    n_rows = len(df)
    recs = [r for r in recs if n_rows >= MIN_ROWS_REQUIRED.get(r.name, 0)]

    if intent:
        key = intent.lower()
        if key not in INTENTS:
            raise ValueError("未知意图 %r；可用意图：%s"
                             % (intent, "、".join(sorted(INTENTS))))
        preferred = [x for x in INTENTS[key] if isinstance(x, str)]
        boost = {name: 2.0 for name in preferred}
    else:
        boost = {}

    for r in recs:
        r.score += boost.get(r.name, 0.0)

    # 反馈闭环（2026-12-01）：grid 意图下经纬度数据的 scatter_map 基础分 6.0
    # 压过 grid_field 5.0，但用户要的是网格场。显式 grid 意图时让 grid_field
    # 升到首位；scatter_map 仍在候选里，可自行选用。
    if intent == "grid":
        for r in recs:
            if r.name == "grid_field":
                r.score = max(r.score, 6.5)
                r.reason = "[grid 意图加权] " + r.reason

    # 没有「方案 × 指标」结构时雷达族不成立，改用平行坐标承载多准则权衡；
    # 否则时序数据会在 multicriteria 意图下落到 seasonal_decomposition。
    if intent == "multicriteria" and recs and \
            not any(r.name.startswith("radar") for r in recs):
        top_score = max(r.score for r in recs)
        for r in recs:
            if r.name == "parallel_coords":
                r.score = top_score + 0.1
                r.reason = "[multicriteria 意图加权] " + r.reason

    # 显式 tradeoff 意图：有 pareto_front 候选时抬到首位。数据不构成
    # 「一方案一行两目标」时不硬塞（不造假的权衡前沿）。
    if intent == "tradeoff" and any(r.name == "pareto_front" for r in recs):
        top_score = max(r.score for r in recs)
        for r in recs:
            if r.name == "pareto_front":
                r.score = top_score + 0.1
                r.reason = "[tradeoff 意图加权] " + r.reason

    if include_workflows:
        # 反馈闭环（2026-12-01）发现 21 条 flow/hierarchy 意图失配：
        # 这两个图型非数据驱动，原先分数只有 3.0/2.5，打不过任何数据图，
        # 显式意图形同虚设。改为：显式指定意图时给足分数并提供可运行骨架。
        # 参数来自当前表的字段，用户可直接 call() 得到初稿再改内容。
        if intent == "flow":
            stages = [{"name": "Data", "items": list(df.columns[:4])},
                      {"name": "Method", "items": ["Step 1", "Step 2"]},
                      {"name": "Result", "items": ["Finding"]}]
            recs.append(_hit(prof, "workflow_diagram",
                             "流程类意图：用阶段流程图串联分析步骤（骨架按当前字段生成）",
                             8.0, {"stages": stages, "title": "Analysis workflow"},
                             module="workflows"))
        if intent == "hierarchy":
            # 骨架只取 2 分支 × 2 叶：类别/取值过多时脑图节点必然重叠，
            # 用户拿到初稿后再手工增删，比给一张压字的图有用。
            # 长文本标签（人名、矿名）会让节点注释重叠，实测 12 字符仍压 33%，
            # 截到 6 字符才稳定低于审查阈值；用户拿到初稿再换成完整表述。
            branches = {c: [str(v)[:6] for v in df[c].dropna().unique()[:2]]
                        for c in prof.categorical[:2]} or {"Topic": ["Branch"]}
            recs.append(_hit(prof, "mindmap",
                             "层级类意图：用思维导图组织主题与分支（骨架按当前类别列生成）",
                             8.0, {"center": "Topic", "branches": branches},
                             module="workflows"))

    recs.sort(key=lambda r: (-r.score, r.name))

    # 路径 1：论文频率先验只裁决近似同分；显式 ML 后端仍保留最终决定权
    recs = _apply_rule_prior(recs, _rule_prior_config(), (intent or "").lower() or None)

    if backend == "ml":
        from .. import resources as _res
        path = (model_path or os.environ.get("MCM_RECOMMENDER_MODEL")
                or _res.resource_path("recommender_model.joblib"))
        if not path or not os.path.exists(path):
            raise FileNotFoundError(
                "backend='ml' 找不到模型。可传 model_path=...、设环境变量 "
                "MCM_RECOMMENDER_MODEL，或安装含模型的完整包"
                "（见 tools/train_recommender.py）")
        try:
            import joblib
        except ImportError as exc:
            raise ImportError("ML 后端需要 joblib：pip install scikit-learn") from exc
        bundle = joblib.load(path)
        feats = pd.DataFrame([frame_features(df, (intent or "").lower())])
        feats = feats.reindex(columns=bundle["features"], fill_value=0.0)
        predicted = str(bundle["model"].predict(feats)[0])
        hit = next((r for r in recs if r.name == predicted), None)
        if hit is not None:
            recs.remove(hit)
            recs.insert(0, replace(
                hit, reason=f"[ML 蒸馏预测 {predicted}] {hit.reason}"))

    return recs[:top]


def chart_plan(data: Any, intent: str, main: Optional[str] = None,
               max_charts: int = 4) -> List[Recommendation]:
    """给出「主图 + 辅助图」的成图方案。

    与 :func:`recommend` 的区别：这里强制要求一组**互补**的图
    （不重复表达同一件事），用于论文中一组配图的排布。

    Parameters
    ----------
    intent : str
        分析意图，见 :data:`INTENTS`。
    main : str, optional
        指定主图函数名；不给则取最高分者。
    max_charts : int
        最多返回几张。
    """
    ranked = recommend(data, intent=intent, top=15)
    if not ranked:
        return []
    if main:
        head = next((r for r in ranked if r.name == main), None)
        if head is None:
            raise ValueError("%r 不在推荐结果里；可用图型：%s"
                             % (main, "、".join(r.name for r in ranked)))
    else:
        head = ranked[0]

    plan = [head]
    # 辅助图：从后续推荐里按"图型家族"去重，保证视角互补
    family = {
        "grouped_bar": "composition", "ranking_bar": "ranking",
        "pareto": "ranking", "treemap": "composition", "sunburst": "composition",
        "box_compare": "distribution", "violin_compare": "distribution",
        "box_annotated": "inference", "raincloud": "distribution",
        "radar_facets": "radar", "radar_delta": "radar", "radar_array": "radar",
        "radar_matrix": "radar", "radar_band": "radar", "radar_compare": "radar",
        "swarm": "distribution", "ridge": "distribution",
        "hist_kde": "distribution", "kde_dist": "distribution",
        "qq_plot": "distribution", "scatter_fit": "relationship",
        "joint_scatter": "relationship", "corr_heatmap": "relationship",
        "pair_matrix": "relationship", "parallel_coords": "relationship",
        "line_band": "trend", "stacked_area": "trend",
        "sensitivity_sweep": "trend", "acf_pacf": "trend",
        "facet_panel": "trend", "scatter_map": "geography",
        "choropleth_map": "geography", "wordcloud": "text",
        "seasonal_decomposition": "trend", "changepoint_line": "trend",
        "stage_heatmap": "space_time", "evolution_snapshots": "space_time",
        "fan_chart": "interval", "ensemble_spread": "interval",
        "forest_ci": "effect", "tornado": "sensitivity",
        "pareto_front": "tradeoff", "exceedance_curve": "risk",
        "grid_field": "geography", "flow_diagram": "flow",
        "network_graph": "flow", "funnel": "flow",
        "signed_bars": "sign", "dual_metric_bars": "dual",
        "method_consistency_panel": "consistency",
        "rank_disagreement": "consistency", "confusion_matrix": "prediction",
        "surface_3d": "grid", "workflow_diagram": "process",
        "mindmap": "process",
    }
    used = {family.get(head.name, head.name)}
    for r in ranked[1:]:
        fam = family.get(r.name, r.name)
        if fam in used:
            continue
        used.add(fam)
        plan.append(r)
        if len(plan) >= max_charts:
            break
    return plan
