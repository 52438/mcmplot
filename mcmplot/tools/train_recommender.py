# -*- coding: utf-8 -*-
"""路径 B：训练轻量图型推荐分类器，并与规则版对标。

设计立场（避免循环论证）
------------------------
标签不是"造数据时挑的图型"，而是**规则版推荐器在留出数据上的 top-1 输出**。
因此这是**规则蒸馏**：模型学的是规则引擎的决策边界，不是新的审美知识。
价值在于：对模糊特征更鲁棒、推理更快；上限由规则版本身决定。

若分类器准确率不能明显高于"每意图取众数图型"的基线，就应当留在规则版，
不要为了用模型而用模型。报告会如实给出这个结论。

用法：
    python tools/train_recommender.py \
        --data <plot_bank datasets/data> \
        --out output/mined/recommender_model.joblib \
        --report output/mined/recommender_benchmark.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

from mcmplot.charts.recommend import (INTENT_LIST, frame_features, recommend)

warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------- 样本
def load_real(data_dir: str) -> List[pd.DataFrame]:
    out: List[pd.DataFrame] = []
    for path in sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)):
        try:
            df = pd.read_csv(path, sep=None, engine="python",
                             encoding="utf-8-sig", nrows=2000)
            if df.shape[0] >= 3 and df.shape[1] >= 2:
                out.append(df)
        except Exception:
            continue
    return out


def synthetic(seed: int, rng: np.random.Generator) -> List[pd.DataFrame]:
    """结构受控的合成表：覆盖画像空间的各种角落。"""
    n_tables = 25
    out: List[pd.DataFrame] = []
    for _ in range(n_tables):
        n_rows = int(rng.choice([5, 12, 30, 80, 200]))
        n_num = int(rng.choice([1, 2, 3, 5, 8]))
        n_cat = int(rng.choice([0, 1, 2, 4]))
        d: Dict[str, Any] = {}
        if rng.random() < 0.3:
            d["Unnamed: 0"] = np.arange(n_rows)
        for i in range(n_num):
            v = rng.normal(size=n_rows) * rng.uniform(0.5, 50)
            if rng.random() < 0.3:
                v -= np.abs(v).mean() * 1.5     # 造负值
            d[f"num{i}"] = v
        for i in range(n_cat):
            card = int(rng.choice([2, 5, 15, 50]))
            d[f"cat{i}"] = rng.choice([f"g{j}" for j in range(min(card, n_rows))], n_rows)
        if rng.random() < 0.35:
            d["date"] = pd.date_range("2020-01-01", periods=n_rows, freq="MS")
        if rng.random() < 0.25:
            d["latd"] = rng.uniform(25, 50, n_rows)
            d["longd"] = rng.uniform(-125, -65, n_rows)
        out.append(pd.DataFrame(d))
    return out


def build_dataset(data_dir: str, seed: int = 42) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, int]]:
    rng = np.random.default_rng(seed)
    tables = load_real(data_dir) + synthetic(seed, rng)
    rows: List[Dict[str, float]] = []
    labels: List[str] = []
    provenance: Dict[str, int] = {}
    for t in tables:
        for intent in INTENT_LIST:
            recs = recommend(t, intent, top=1)
            if not recs:
                continue
            rows.append(frame_features(t, intent))
            labels.append(recs[0].name)
            provenance[recs[0].name] = provenance.get(recs[0].name, 0) + 1
    return pd.DataFrame(rows), np.array(labels), provenance


# ---------------------------------------------------------------- 训练
def evaluate(y_true: np.ndarray, y_pred: np.ndarray,
             intents: np.ndarray) -> Dict[str, Any]:
    per_intent: Dict[str, Dict[str, float]] = {}
    for intent in INTENT_LIST:
        mask = intents == intent
        if mask.sum() == 0:
            continue
        per_intent[intent] = {
            "n": int(mask.sum()),
            "accuracy": round(float(accuracy_score(y_true[mask], y_pred[mask])), 3),
        }
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 3),
        "per_intent": per_intent,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="训练并评测规则蒸馏版图型推荐器")
    ap.add_argument("--data", required=True, help="真实 CSV 数据目录")
    ap.add_argument("--out", default="output/mined/recommender_model.joblib")
    ap.add_argument("--report", default="output/mined/recommender_benchmark.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-class", type=int, default=5,
                    help="样本数不足的图型不参与训练（也无法分层切分）")
    args = ap.parse_args()

    X, y, prov = build_dataset(args.data, args.seed)
    counts = pd.Series(y).value_counts()
    dropped = counts[counts < args.min_class].to_dict()
    keep = counts[counts >= args.min_class].index
    mask = np.isin(y, keep)
    X, y = X.loc[mask].reset_index(drop=True), y[mask]

    intents = X[[f"intent={k}" for k in INTENT_LIST]].idxmax(axis=1).str.replace(
        "intent=", "", regex=False).to_numpy()

    Xtr, Xte, ytr, yte, itr, ite = train_test_split(
        X, y, intents, test_size=0.25, random_state=args.seed, stratify=y)

    models: Dict[str, Any] = {
        "decision_tree": DecisionTreeClassifier(max_depth=7, min_samples_leaf=3,
                                                random_state=args.seed),
        "random_forest": RandomForestClassifier(n_estimators=120, max_depth=10,
                                                min_samples_leaf=2,
                                                random_state=args.seed, n_jobs=-1),
    }
    results: Dict[str, Any] = {}
    fitted: Dict[str, Any] = {}
    for name, model in models.items():
        model.fit(Xtr, ytr)
        fitted[name] = model
        results[name] = evaluate(yte, model.predict(Xte), ite)

    # 基线：按意图取训练集中最常见的图型（不用数据特征）
    baseline_pred = np.array([
        pd.Series(ytr[itr == k]).mode().iat[0] if (itr == k).any() else ytr[0]
        for k in ite
    ])
    results["baseline_intent_mode"] = evaluate(yte, baseline_pred, ite)

    best = max(("decision_tree", "random_forest"),
               key=lambda k: results[k]["accuracy"])
    base_acc = results["baseline_intent_mode"]["accuracy"]
    best_acc = results[best]["accuracy"]
    verdict = ("可用作规则版的快速代理" if best_acc - base_acc >= 0.10
               else "未显著优于基线：保留规则版，不为用模型而用模型")

    report: Dict[str, Any] = {
        "samples": len(X), "train": len(Xtr), "test": len(Xte),
        "n_features": X.shape[1], "label_distribution": prov,
        "dropped_rare_classes": dropped,
        "results": results, "best_model": best,
        "baseline_accuracy": base_acc, "best_accuracy": best_acc,
        "verdict": verdict,
        "caveat": "标签由规则蒸馏而来，模型上限受规则版约束；不代表学到了新的制图审美。",
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    if best == "decision_tree":
        report["tree_text"] = export_text(fitted[best],
                                          feature_names=list(X.columns),
                                          max_depth=4)[:5000]

    import joblib
    joblib.dump({"model": fitted[best], "features": list(X.columns),
                 "labels": sorted(set(y))}, args.out)

    print(f"样本 {len(X)}（训练 {len(Xtr)} / 测试 {len(Xte)}），特征 {X.shape[1]}")
    for k, v in results.items():
        print(f"  {k:24} accuracy={v['accuracy']:.3f}")
    print("结论:", verdict)
    print("model ->", os.path.abspath(args.out))
    print("report ->", os.path.abspath(args.report))


if __name__ == "__main__":
    main()
