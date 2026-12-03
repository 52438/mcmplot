# -*- coding: utf-8 -*-
"""路径 1：用论文图型频率做先验，调优规则版推荐器的同分裁决。

设计立场
--------
论文图型频率来自 24 篇 O 奖论文里 **4 篇有文本层** 的 43 条图题，
样本不足以充当"总体分布"。因此这里**不**拿它重写规则分数，
只把它当作 **近似同分区间内的弱裁决器**：

    score' = score + lambda * paper_weight    （仅当 top_score - score <= eps）

这样：
* 分差明显的决策 100% 保留规则版原判；
* 只有当前靠"字母序"随机决胜的 case 才用论文频率裁决；
* lambda / eps 必须由**留出数据集**验证，不涨就不写配置。

评测指标
--------
* alignment：Top1 图型的论文频率权重均值（越高越贴近论文常见图型）
* intent_match：Top1 是否落在该意图的偏好图型表（独立于论文频率的质量指标）
* n_changed：被先验改判的 case 数

按**数据文件**切分训练/测试（同一文件的 13 个意图不跨集），
参数只在训练集上选，报告测试集结果。任何一项退化都不写配置。

用法：
    python tools/tune_rules.py \
        --data <plot_bank datasets/data> \
        --frequency output/mined/chart_frequency.json \
        --out templates/rule_prior.json \
        --report output/mined/rule_tuning.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from mcmplot.charts.recommend import INTENTS, Recommendation, recommend

__all__ = ["PAPER_PRIOR_MAP", "load_paper_weights", "retie", "tune"]

# 论文图题关键词类别 → mcmplot 图型名。显式列出，可逐条反驳。
PAPER_PRIOR_MAP: Dict[str, Tuple[str, ...]] = {
    "map": ("scatter_map", "grid_field"),
    "line_trend": ("line_band", "stacked_area", "sensitivity_sweep",
                   "facet_panel", "acf_pacf"),
    "cluster_pca": ("pair_matrix", "parallel_coords", "corr_heatmap",
                    "joint_scatter"),
    "distribution": ("hist_kde", "kde_dist", "qq_plot", "box_compare",
                     "violin_compare", "ridge", "swarm"),
    "bar_count": ("grouped_bar", "ranking_bar", "pareto",
                  "dual_metric_bars", "signed_bars"),
    "mindmap_flow": ("mindmap", "workflow_diagram", "flow_diagram"),
    "radar": ("radar_compare",),
    "network": ("network_graph", "flow_diagram"),
    "composition": ("stacked_bar", "treemap", "sunburst", "funnel"),
    "scatter": ("scatter_fit", "joint_scatter", "pair_matrix"),
    "heatmap": ("corr_heatmap", "heatmap_matrix", "confusion_matrix"),
    "wordcloud": ("wordcloud",),
}


def load_paper_weights(freq_path: str) -> Tuple[Dict[str, float], Dict[str, int]]:
    """把论文词频压成 chart → [0,1] 权重；同名图型多类别取 max，不累加。"""
    with open(freq_path, encoding="utf-8") as fh:
        freq = json.load(fh)
    counts: Dict[str, int] = freq.get("primary_counts", {}) or {}
    max_count = max(counts.values(), default=0)
    if max_count <= 0:
        return {}, counts
    chart_w: Dict[str, float] = {}
    for category, charts in PAPER_PRIOR_MAP.items():
        c = int(counts.get(category, 0))
        if c <= 0:
            continue
        w = math.log1p(c) / math.log1p(max_count)
        for name in charts:
            chart_w[name] = max(chart_w.get(name, 0.0), w)
    return chart_w, counts


def retie(recs: Sequence[Recommendation], weights: Dict[str, float],
          lam: float, eps: float, intent: Optional[str] = None,
          mismatch_only: bool = False) -> List[Recommendation]:
    """只在近似同分区间内施加论文先验，返回新排序（不改原对象）。

    ``mismatch_only=True`` 时，若 Top1 已落在该意图的偏好图型表内则完全不介入。
    这样论文频率只能挽救"规则没命中意图"的 case，不会把意图内的正确推荐
    换成论文里更常见但语义不符的图型（实测 pareto→scatter_map 就是这种伤害）。
    """
    if len(recs) < 2 or lam <= 0 or eps <= 0 or not weights:
        return list(recs)
    if mismatch_only and intent and intent in INTENTS and recs[0].name in INTENTS[intent]:
        return list(recs)
    top = recs[0].score
    scored: List[Tuple[float, int, Recommendation]] = []
    for i, r in enumerate(recs):
        adj = r.score + (lam * weights.get(r.name, 0.0)
                         if top - r.score <= eps else 0.0)
        scored.append((adj, i, r))
    scored.sort(key=lambda x: (-x[0], x[2].name))
    out: List[Recommendation] = []
    for adj, _i, r in scored:
        if adj > r.score + 1e-9:
            out.append(replace_note(r, f"[论文频率先验 +{adj - r.score:.2f}] "))
        else:
            out.append(r)
    return out


def replace_note(r: Recommendation, prefix: str) -> Recommendation:
    """给理由加前缀，保持可解释性（不触碰 args / score）。"""
    from dataclasses import replace
    return replace(r, reason=prefix + r.reason)


# ---------------------------------------------------------------- 数据
def _read_csv_robust(path: str) -> Optional[pd.DataFrame]:
    for enc in ("utf-8-sig", "gbk", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=enc, nrows=2000)
            if df.shape[0] >= 3 and df.shape[1] >= 2:
                return df
        except Exception:
            continue
    return None


def load_cases(data_dir: str) -> List[Tuple[str, pd.DataFrame]]:
    out = []
    for path in sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)):
        df = _read_csv_robust(path)
        if df is not None:
            out.append((os.path.basename(path), df))
    return out


def _rank(recs: Sequence[Recommendation], weights: Dict[str, float],
          lam: float, eps: float, intent: str,
          mismatch_only: bool) -> List[Recommendation]:
    return retie(recs, weights, lam, eps, intent, mismatch_only)


def evaluate(cases: Sequence[Tuple[str, pd.DataFrame]], weights: Dict[str, float],
             lam: float, eps: float, mismatch_only: bool = False) -> Dict[str, Any]:
    align_sum = 0.0
    match = 0
    changed = 0
    n = 0
    change_rows: List[Dict[str, str]] = []
    for dataset, df in cases:
        for intent in sorted(INTENTS):
            base = recommend(df, intent, top=5)
            if len(base) < 2:
                continue
            tuned = _rank(base, weights, lam, eps, intent, mismatch_only)
            n += 1
            align_sum += weights.get(tuned[0].name, 0.0)
            match += int(tuned[0].name in INTENTS[intent])
            if tuned[0].name != base[0].name:
                changed += 1
                change_rows.append({"dataset": dataset, "intent": intent,
                                    "before": base[0].name, "after": tuned[0].name,
                                    "gap": round(base[0].score - base[1].score, 2),
                                    "w_before": round(weights.get(base[0].name, 0.0), 3),
                                    "w_after": round(weights.get(tuned[0].name, 0.0), 3)})
    return {
        "n": n,
        "alignment": round(align_sum / max(n, 1), 4),
        "intent_match": round(match / max(n, 1), 4),
        "n_changed": changed,
        "changes": change_rows,
    }


def tune(data_dir: str, freq_path: str, seed: int = 42) -> Dict[str, Any]:
    """按文件切分训练/测试，在训练集上选 (lambda, eps)，报告测试集。"""
    cases = load_cases(data_dir)
    if len(cases) < 4:
        raise RuntimeError(f"可用数据文件不足 4 个：{len(cases)}")
    rng = np.random.default_rng(seed)
    order = np.array([c[0] for c in cases])
    idx = rng.permutation(len(cases))
    n_test = max(1, round(len(cases) * 0.3))
    test_names = set(order[idx[:n_test]])
    train = [c for c in cases if c[0] not in test_names]
    test = [c for c in cases if c[0] in test_names]

    weights, counts = load_paper_weights(freq_path)
    if not weights:
        raise RuntimeError("论文词频为空，无法构造先验")

    baseline_train = evaluate(train, weights, 0.0, 0.0)
    baseline_test = evaluate(test, weights, 0.0, 0.0)
    grid = [(lam, eps, mo)
            for mo in (True, False)
            for lam in (0.1, 0.2, 0.3, 0.5, 0.8)
            for eps in (0.2, 0.5, 0.8)]

    candidates: List[Dict[str, Any]] = []
    for lam, eps, mo in grid:
        tr = evaluate(train, weights, lam, eps, mo)
        candidates.append({"lam": lam, "eps": eps, "mismatch_only": mo, "train": tr,
                           "d_align": round(tr["alignment"] - baseline_train["alignment"], 4),
                           "d_match": round(tr["intent_match"] - baseline_train["intent_match"], 4)})

    # 选择：训练集 alignment 提升最大，且 intent_match 不退化，且确有改判
    eligible = [c for c in candidates
                if c["d_align"] > 0 and c["d_match"] >= -1e-9 and c["train"]["n_changed"] > 0]
    if not eligible:
        best = None
        chosen = {"lam": 0.0, "eps": 0.0, "mismatch_only": True}
    else:
        # 优先安全配置（mismatch_only），再比 alignment 增益，最后取更小的 lambda
        best = max(eligible, key=lambda c: (c["mismatch_only"], c["d_align"],
                                            c["d_match"], -c["lam"]))
        chosen = {"lam": best["lam"], "eps": best["eps"],
                  "mismatch_only": best["mismatch_only"]}

    tuned_test = evaluate(test, weights, chosen["lam"], chosen["eps"],
                          chosen["mismatch_only"])
    d_align_test = round(tuned_test["alignment"] - baseline_test["alignment"], 4)
    d_match_test = round(tuned_test["intent_match"] - baseline_test["intent_match"], 4)

    # 落盘门槛：留出集 alignment 上升、intent_match 不退化、确有改判
    accept = (d_align_test > 0 and d_match_test >= -1e-9
              and tuned_test["n_changed"] > 0)

    return {
        "files": len(cases),
        "train_files": len(train), "test_files": len(test),
        "test_file_names": sorted(test_names),
        "paper_counts": counts,
        "chart_weights": {k: round(v, 4) for k, v in sorted(weights.items())},
        "baseline_train": baseline_train,
        "baseline_test": baseline_test,
        "best_train": best,
        "chosen": chosen,
        "tuned_test": tuned_test,
        "delta_test": {"alignment": d_align_test, "intent_match": d_match_test},
        "accept": accept,
        "verdict": ("采用论文频率先验（留出集验证通过）" if accept else
                    "未通过留出集验证：保留规则版原排序，不写配置"),
        "caveat": ("论文图型频率仅来自 4/24 篇有文本层的论文、43 条图题，"
                   "只能作同分弱裁决，不可外推为总体分布。"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="用论文图型频率调优规则版同分裁决")
    ap.add_argument("--data", required=True, help="真实 CSV 数据目录")
    ap.add_argument("--frequency", default="output/mined/chart_frequency.json")
    ap.add_argument("--out", default="templates/rule_prior.json")
    ap.add_argument("--report", default="output/mined/rule_tuning.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="即使验证不通过也写配置（不推荐）")
    args = ap.parse_args()

    rep = tune(args.data, args.frequency, args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.report)) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2)

    write = rep["accept"] or args.force
    if write:
        cfg = {
            "version": 1,
            "prior_weight": rep["chosen"]["lam"],
            "tie_eps": rep["chosen"]["eps"],
            "mismatch_only": rep["chosen"]["mismatch_only"],
            "chart_weights": rep["chart_weights"],
            "source": "output/mined/chart_frequency.json",
            "verdict": rep["verdict"],
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, ensure_ascii=False, indent=2)
        print("配置已写入", os.path.abspath(args.out))
    else:
        # 验证失败时删除旧配置，避免残留配置继续影响推荐
        if os.path.exists(args.out):
            os.remove(args.out)
            print("验证未通过，已移除旧配置", args.out)

    print(f"文件 {rep['files']}（训练 {rep['train_files']} / 测试 {rep['test_files']}）")
    print(f"基线  test: alignment={rep['baseline_test']['alignment']:.4f} "
          f"intent_match={rep['baseline_test']['intent_match']:.4f}")
    print(f"调优  test: alignment={rep['tuned_test']['alignment']:.4f} "
          f"intent_match={rep['tuned_test']['intent_match']:.4f} "
          f"改判 {rep['tuned_test']['n_changed']}")
    print("结论:", rep["verdict"])
    print("report ->", os.path.abspath(args.report))


if __name__ == "__main__":
    main()
