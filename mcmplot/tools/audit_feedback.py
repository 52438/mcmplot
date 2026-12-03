# -*- coding: utf-8 -*-
"""路径 2：体检反馈闭环 —— 用真实失败案例驱动推荐器修正。

与路径 1（规则蒸馏）的区别
--------------------------
蒸馏标签来自规则版自己，学不到新知识；这里的负样本来自
``figure_audit.audit_figure`` 对**实际渲染结果**的检查，
以及"推荐图型是否落在该分析意图偏好表"的语义检查。
两者都是规则版不知道的信息，因此能真正指出该改哪条规则。

输出的负样本分三类
------------------
* ``render``     —— 审查器报 error/warn（压字、出界、空白、小字号）
* ``call``       —— ``Recommendation.call()`` 抛异常（参数契约不成立）
* ``intent_gap`` —— Top1 图型不在该意图的偏好表内（语义失配）

每类都带 dataset / intent / chart / 分差，可直接定位到
``_rule_recommendations`` 的某一条规则或某个图型函数参数。

用法：
    python tools/audit_feedback.py \
        --data <plot_bank datasets/data> \
        --out output/mined/audit_feedback.json \
        --top 2
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mcmplot.charts.recommend import INTENTS, Recommendation, recommend
from mcmplot.tools.figure_audit import audit_figure

__all__ = ["collect", "group_findings"]


def _read_csv_robust(path: str) -> Optional[pd.DataFrame]:
    for enc in ("utf-8-sig", "gbk", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=enc, nrows=2000)
            if df.shape[0] >= 3 and df.shape[1] >= 2:
                return df
        except Exception:
            continue
    return None


def _load_cases(data_dir: str) -> List[Tuple[str, pd.DataFrame]]:
    out = []
    for path in sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)):
        df = _read_csv_robust(path)
        if df is not None:
            out.append((os.path.basename(path), df))
    return out


def collect(data_dir: str, top: int = 2,
            intents: Optional[List[str]] = None) -> Dict[str, Any]:
    """跑推荐 → 出图 → 审查，返回负样本与汇总。"""
    cases = _load_cases(data_dir)
    intent_list = intents or sorted(INTENTS)
    negatives: List[Dict[str, Any]] = []
    n_calls = 0
    n_audit = 0

    for dataset, df in cases:
        for intent in intent_list:
            # 取足够多的候选以判断"数据能否支持该意图"：
            # 若候选里根本没有意图图型，那是数据与意图不匹配（预期行为），
            # 不是推荐器缺陷，不应混进负样本里误导修复方向。
            all_recs = recommend(df, intent, top=max(top, 15))
            recs = all_recs[:top]
            if not recs:
                continue
            head = recs[0]
            gap = round(head.score - recs[1].score, 2) if len(recs) > 1 else None

            if head.name not in INTENTS[intent]:
                covered = any(r.name in INTENTS[intent] for r in all_recs)
                negatives.append({
                    "kind": "intent_gap" if covered else "data_intent_mismatch",
                    "dataset": dataset, "intent": intent,
                    "chart": head.name, "gap": gap,
                    "preferred": list(INTENTS[intent]),
                    "detail": ("候选中有意图图型但未排到 Top1（真缺陷）" if covered else
                               "数据缺少该意图所需的列，候选里无意图图型（预期行为）"),
                })

            for rank, r in enumerate(recs, 1):
                n_calls += 1
                base = {"dataset": dataset, "intent": intent, "chart": r.name,
                        "rank": rank, "gap": gap}
                try:
                    fig, _ax = r.call()
                except Exception as exc:
                    negatives.append({**base, "kind": "call",
                                      "detail": f"{type(exc).__name__}: {exc}"[:240]})
                    plt.close("all")
                    continue
                try:
                    rep = audit_figure(fig, name=f"{dataset}|{intent}|{r.name}")
                    n_audit += 1
                    for f in rep.errors + rep.warnings:
                        negatives.append({**base, "kind": "render",
                                          "check": f.check, "level": f.level,
                                          "detail": f.message[:240]})
                finally:
                    plt.close(fig)

    return {
        "files": len(cases),
        "intents": len(intent_list),
        "n_calls": n_calls,
        "n_audited": n_audit,
        "negatives": negatives,
        "by_kind": dict(Counter(x["kind"] for x in negatives)),
        "by_chart": group_findings(negatives, "chart"),
        "by_check": group_findings(negatives, "check"),
    }


def group_findings(negatives: List[Dict[str, Any]],
                   key: str) -> Dict[str, int]:
    c = Counter(str(x.get(key, "-")) for x in negatives)
    return dict(c.most_common())


def main() -> None:
    ap = argparse.ArgumentParser(description="体检反馈：收集推荐器的真实失败案例")
    ap.add_argument("--data", required=True, help="真实 CSV 数据目录")
    ap.add_argument("--out", default="output/mined/audit_feedback.json")
    ap.add_argument("--top", type=int, default=2, help="每个 case 取前几条推荐出图")
    ap.add_argument("--intents", default=None, help="逗号分隔的意图，默认全部")
    args = ap.parse_args()

    intents = [x.strip() for x in args.intents.split(",") if x.strip()] \
        if args.intents else None
    rep = collect(args.data, args.top, intents)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2)

    print(f"文件 {rep['files']} × 意图 {rep['intents']}："
          f"调用 {rep['n_calls']} 次，审计 {rep['n_audited']} 张")
    print("负样本:", rep["by_kind"])
    print("按图型:", dict(list(rep["by_chart"].items())[:12]))
    print("按检查项:", rep["by_check"])
    print("report ->", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
