# -*- coding: utf-8 -*-
"""从 O 奖论文提取图题，统计图型词频（路径 A 的补充）。

重要边界
--------
样本里多数 PDF 是扫描件，**没有文本层**，无法读图题。本工具会如实统计
覆盖率，只基于有文本层的论文出结论，绝不把 4 篇的分布说成 24 篇的分布。
图题关键词只能反映作者"怎么称呼这张图"，不能等价于图中实际画了什么。

用法：
    python tools/chart_frequency.py --papers ../_research_mcm/papers \
        --out output/mined/chart_frequency.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

import pymupdf

# 关键词 → 图型。顺序即优先级：一个图题命中多类时取最靠前的作为主类。
KEYWORDS: List[Tuple[str, Tuple[str, ...]]] = [
    ("mindmap_flow", ("mind map", "mindmap", "workflow", "flow chart",
                      "flowchart", "process diagram", "framework", "roadmap")),
    ("network", ("network graph", "network diagram", "knowledge graph", "sankey",
                 "structural equation model")),
    ("wordcloud", ("word cloud", "wordcloud")),
    ("radar", ("radar chart", "radar plot", "spider chart")),
    ("box_violin", ("box plot", "boxplot", "violin", "box-and-whisker")),
    ("heatmap", ("heat map", "heatmap", "correlation matrix", "confusion matrix")),
    ("cluster_pca", ("clustering", "cluster analysis", "pca", "principal component",
                     "elbow plot", "silhouette", "k-means")),
    ("scatter", ("scatter", "correlation plot", "relationship between")),
    ("map", ("map of", "spatial distribution", "geographic", "geographical",
             "world map", "country map", "forest map", "global distribution",
             "worldwide", "global risk")),
    ("composition", ("pie chart", "pie plot", "proportion", "percentage",
                     "composition", "stacked bar")),
    ("bar_count", ("bar chart", "bar plot", "bar graph", "histogram", "top 10",
                   "ranking", "number of", "counts of", "frequency")),
    ("line_trend", ("trend", "time series", "over time", "yearly", "monthly",
                    "change in", "variation of", "timeline", "survival curve",
                    "sensitivity analysis", "placebo test")),
    ("distribution", ("distribution of", "characteristics distribution",
                      "types of", "outlier data")),
]

_CAPTION = re.compile(
    r"^\s*(?:figure|fig\.?)\s*[-—]?\s*(\d+)\s*[:\-–.]?\s*(.*)$", re.I)


def _dehyphen(text: str) -> str:
    """PDF 换行断词：把 \"partici-\\npants\" 拼回去。"""
    return re.sub(r"-\s*\n\s*", "", text)


def classify(caption: str) -> Tuple[Optional[str], List[str]]:
    low = caption.lower()
    hits = [name for name, kws in KEYWORDS if any(k in low for k in kws)]
    return (hits[0] if hits else None), hits


def extract_captions(pdf_path: str) -> Tuple[int, List[Dict[str, object]]]:
    """返回 (字符数, 图题列表)。字符数 < 1000 视为无文本层。"""
    doc = pymupdf.open(pdf_path)
    try:
        txt = _dehyphen("\n".join(p.get_text() for p in doc))
    finally:
        doc.close()
    caps: List[Dict[str, object]] = []
    for line in txt.splitlines():
        m = _CAPTION.match(line)
        if not m:
            continue
        title = " ".join(m.group(2).split())
        if len(title) < 3:            # 只有 "Figure 4, 5, 11" 这类正文提及
            continue
        primary, all_hits = classify(title)
        caps.append({"number": int(m.group(1)), "title": title[:300],
                     "primary": primary, "hits": all_hits})
    return len(txt), caps


def run(papers_dir: str) -> Dict[str, object]:
    pdfs = sorted(glob.glob(os.path.join(papers_dir, "**", "*.pdf"), recursive=True))
    with_text: List[Dict[str, object]] = []
    without_text: List[str] = []
    for p in pdfs:
        n_chars, caps = extract_captions(p)
        rec = {"paper": os.path.basename(p), "chars": n_chars,
               "captions": caps}
        if n_chars >= 1000:
            with_text.append(rec)
        else:
            without_text.append(os.path.basename(p))

    primary = Counter(c["primary"] for r in with_text for c in r["captions"]
                      if c["primary"])
    any_hit = Counter(h for r in with_text for c in r["captions"] for h in c["hits"])
    n_caps = sum(len(r["captions"]) for r in with_text)
    return {
        "papers_total": len(pdfs),
        "papers_with_text_layer": len(with_text),
        "papers_without_text_layer": len(without_text),
        "no_text_layer_examples": without_text[:8],
        "captions_extracted": n_caps,
        "primary_counts": dict(primary.most_common()),
        "all_keyword_counts": dict(any_hit.most_common()),
        "unclassified": n_caps - sum(primary.values()),
        "per_paper": with_text,
        "limitations": [
            f"仅 {len(with_text)}/{len(pdfs)} 篇 PDF 有文本层；其余为扫描件，图题不可读。",
            "图题关键词反映作者命名习惯，不等价于图中实际图形；结论只作候选证据。",
            "样本题型高度集中（2025F 网络安全），不可外推到全部 MCM 题。",
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="O 奖论文图型词频统计")
    ap.add_argument("--papers", default="../_research_mcm/papers",
                    help="论文 PDF 目录")
    ap.add_argument("--out", default="output/mined/chart_frequency.json")
    args = ap.parse_args()

    rep = run(args.papers)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2)

    print(f"样本 {rep['papers_total']} 篇，有文本层 {rep['papers_with_text_layer']} 篇，"
          f"提取图题 {rep['captions_extracted']} 条")
    print("主类分布：")
    for k, v in rep["primary_counts"].items():
        print(f"  {k:16} {v:3}")
    print(f"  未分类            {rep['unclassified']:3}")
    for s in rep["limitations"]:
        print("注意:", s)
    print("report ->", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
