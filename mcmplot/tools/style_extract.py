# -*- coding: utf-8 -*-
"""style_extract.py —— 从论文 PDF 挖掘配色/字号/图幅统计（路径 A）。

设计要点
--------
* **不做主观审美判断**，只统计 PDF 绘图指令里真实使用的颜色与字号；
  所有结论都能追溯到具体论文、具体页。
* 颜色来自矢量绘图指令（``page.get_drawings()`` 的 stroke/fill），
  因此比整页栅格直方图更接近「图表配色」而非正文黑字。
* 字号来自文本 span 的 ``size``，分别统计正文与图内小字（图注/刻度）。
* 图幅比例来自嵌入图片的 rect（位图插图），矢量图则跳过。

用法
----
    python tools/style_extract.py papers/*.pdf --out output/mined/style_report.json \
        --template templates/mined_from_papers.json --top 10

依赖：pymupdf（可选组 tools）。不修改源 PDF。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter
from typing import Any, Dict, List, Tuple

import pymupdf

__all__ = ["extract_pdf", "aggregate", "to_template", "main"]

# 近中性色（黑/白/灰）不计入「图表配色」统计
_NEAR_NEUTRAL = 0.055


def _is_chromatic(r: float, g: float, b: float) -> bool:
    mx, mn = max(r, g, b), min(r, g, b)
    return (mx - mn) > _NEAR_NEUTRAL and 0.08 < mx < 0.99


def _quantize(hex_rgb: str, bits: int = 4) -> str:
    """把颜色量化到每通道 ``bits`` 位，作为聚类键。

    直接用精确 hex 统计会让"复现度"被各篇论文微调的近白底色占满
    （#E8F2F8 / #E7F3F9 之类），真正通用的图表色反而因只占小面积
    而被淹没。量化后 #1F77B4 与 #1F77B5 会归到同一桶。
    """
    step = 256 >> bits
    out = []
    for i in (1, 3, 5):
        v = int(hex_rgb[i:i + 2], 16)
        out.append((v // step) * step + step // 2)
    return "#%02X%02X%02X" % tuple(min(255, max(0, c)) for c in out)


def _sat_light(hex_rgb: str) -> Tuple[float, float]:
    """→ (饱和度, 明度)"""
    r = int(hex_rgb[1:3], 16) / 255.0
    g = int(hex_rgb[3:5], 16) / 255.0
    b = int(hex_rgb[5:7], 16) / 255.0
    mx, mn = max(r, g, b), min(r, g, b)
    light = (mx + mn) / 2.0
    sat = 0.0 if mx == mn else (mx - mn) / (2.0 - mx - mn) if light > 0.5 \
        else (mx - mn) / (mx + mn)
    return sat, light


def _hex(rgb: Tuple[float, float, float]) -> str:
    return "#%02X%02X%02X" % tuple(max(0, min(255, round(c * 255))) for c in rgb)


def extract_pdf(path: str, max_pages: int = 0) -> Dict[str, Any]:
    """提取单篇 PDF 的配色/字号/图幅统计。

    返回 dict：``paper``, ``pages``, ``colors`` [(hex, count)],
    ``vector_colors`` [(hex, count)]（仅矢量绘图指令，最接近"图表配色"）,
    ``font_sizes`` [(size, count)], ``figure_ratios`` [float],
    ``page_size`` [w, h]。
    """
    doc = pymupdf.open(path)
    pages = range(len(doc)) if max_pages <= 0 else range(min(max_pages, len(doc)))
    colors: Counter = Counter()
    vector: Counter = Counter()
    sizes: Counter = Counter()
    ratios: List[float] = []
    for pno in pages:
        page = doc[pno]
        # 矢量绘图颜色
        for d in page.get_drawings():
            for key in ("color", "fill"):
                c = d.get(key)
                if c and len(c) == 3 and _is_chromatic(*c):
                    hx = _hex(c)
                    colors[hx] += 1
                    vector[hx] += 1
        # 文本字号（保留 0.5pt 精度）
        for block in page.get_text("dict").get("blocks", []):
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    s = round(float(span.get("size", 0)) * 2) / 2
                    if 4 <= s <= 30:
                        sizes[s] += len(span.get("text", "").strip())
        # 位图插图：宽高比 + 从插图像素统计非中性色（位图论文的配色来源）
        for img in page.get_images(full=True):
            for rect in page.get_image_rects(img[0]):
                if rect.width > 20 and rect.height > 20:
                    ratios.append(round(rect.width / rect.height, 3))
                    try:
                        info = doc.extract_image(img[0])
                        from io import BytesIO
                        from PIL import Image
                        im = Image.open(BytesIO(info["image"])).convert("RGB")
                        im.thumbnail((220, 220))
                        px = list(im.getdata())
                        for r, g, b in px:
                            if _is_chromatic(r / 255, g / 255, b / 255):
                                colors[_hex((r / 255, g / 255, b / 255))] += 1
                    except Exception:
                        pass
    ps = doc[0].rect if len(doc) else pymupdf.Rect(0, 0, 0, 0)
    return {
        "paper": os.path.basename(path),
        "pages": len(doc),
        "colors": colors.most_common(),
        "vector_colors": vector.most_common(),
        "font_sizes": sizes.most_common(),
        "figure_ratios": ratios,
        "page_size": [round(ps.width, 1), round(ps.height, 1)],
    }


def _cluster(counts: Counter, paper_buckets: Dict[str, set], top: int,
             min_papers: int = 1) -> List[Dict[str, Any]]:
    """按量化桶聚类颜色，返回跨论文复现度降序的列表。

    ``paper_buckets``：量化桶 → 使用过该桶的论文集合（每篇论文只记一次）。
    """
    buckets: Dict[str, Dict[str, Any]] = {}
    for hx, n in counts.items():
        key = _quantize(hx)
        b = buckets.setdefault(key, {"pixels": 0, "papers": 0, "members": Counter()})
        b["pixels"] += n
        b["members"][hx] += n
    for key, b in buckets.items():
        b["papers"] = len(paper_buckets.get(key, ()))
    ranked = sorted(buckets.values(),
                    key=lambda b: (-b["papers"], -b["pixels"]))
    out = []
    for b in ranked:
        if len(out) >= top:
            break
        if b["papers"] < min_papers:
            continue
        rep = b["members"].most_common(1)[0][0]
        sat, light = _sat_light(rep)
        out.append({
            "hex": rep,
            "papers": b["papers"],
            "pixels": b["pixels"],
            "saturation": round(sat, 3),
            "lightness": round(light, 3),
        })
    return out


def aggregate(reports: List[Dict[str, Any]], top: int = 10) -> Dict[str, Any]:
    """跨论文汇总。

    颜色按**量化桶跨论文复现数**排序（不是精确 hex 像素计数）：
    精确 hex 会让各篇论文微调的近白底色霸榜，真正通用的图表色
    反而因只占小面积被淹没。矢量绘图色（``vector_colors``）单独统计，
    因为它最接近"作者画图时主动选的配色"。

    同时给出饱和度/明度，便于筛掉过浅过淡的填充色。
    """
    all_c: Counter = Counter()
    all_v: Counter = Counter()
    s: Counter = Counter()
    ratios: List[float] = []
    per_paper = []
    pb_all: Dict[str, set] = {}
    pb_vec: Dict[str, set] = {}
    for r in reports:
        pc_all = {hx for hx, _ in r.get("colors", [])}
        pc_vec = {hx for hx, _ in r.get("vector_colors", [])}
        paper = r["paper"]
        per_paper.append({"paper": paper, "pages": r["pages"],
                          "top_colors": [x[0] for x in r["colors"][:top]]})
        for hx, n in r["colors"]:
            all_c[hx] += n
        for hx, n in r.get("vector_colors", []):
            all_v[hx] += n
        for hx in pc_all:
            pb_all.setdefault(_quantize(hx), set()).add(paper)
        for hx in pc_vec:
            pb_vec.setdefault(_quantize(hx), set()).add(paper)
        for sz, n in r["font_sizes"]:
            s[sz] += n
        ratios.extend(r["figure_ratios"])
    ratios.sort()
    n = len(ratios)
    return {
        "papers": len(reports),
        "total_pages": sum(r["pages"] for r in reports),
        "top_colors": _cluster(all_c, pb_all, top),
        "top_vector_colors": _cluster(all_v, pb_vec, top),
        "font_sizes": [{"size": sz, "chars": cnt} for sz, cnt in s.most_common(12)],
        "figure_ratio": {
            "count": n,
            "q1": ratios[n // 4] if n else None,
            "median": ratios[n // 2] if n else None,
            "q3": ratios[3 * n // 4] if n else None,
        },
        "per_paper": per_paper,
    }


def to_template(summary: Dict[str, Any], name: str = "mined",
                min_papers: int = 0, min_saturation: float = 0.25,
                max_lightness: float = 0.88,
                prefer_vector: bool = True) -> Dict[str, Any]:
    """把统计结果转成 StyleConfig 可加载的 dict（不覆盖人工预设）。

    筛选规则（可复核）：
    * 优先用矢量绘图色（作者主动选的图表配色）；不够则退回全局色；
    * 至少出现在 ``min_papers`` 篇论文里（默认 = 全部论文数的一半，
      即"多数论文都用过"才算通用色）；
    * 饱和度 ≥ ``min_saturation``（排除位图插图里的近白填充）；
    * 明度 ≤ ``max_lightness``（排除过淡的色）。
    """
    from mcmplot.config import from_name

    cfg = from_name("mcm")
    papers = summary.get("papers", 0)
    need = max(min_papers, (papers + 1) // 2)
    pool = summary.get("top_vector_colors") or []
    if not prefer_vector or not pool:
        pool = pool + summary.get("top_colors", [])
    colors = []
    for c in pool:
        if c.get("papers", 0) < need:
            continue
        if c.get("saturation", 0) < min_saturation:
            continue
        if c.get("lightness", 0) > max_lightness:
            continue
        colors.append(c["hex"])
    if colors:
        cfg.categorical = colors
    cfg.name = name
    d = cfg.to_dict()
    d["_provenance"] = {
        "source": "style_extract.py / O-award papers",
        "papers": papers,
        "pages": summary.get("total_pages"),
        "filter": {"min_papers": need, "min_saturation": min_saturation,
                   "max_lightness": max_lightness,
                   "prefer_vector": prefer_vector},
    }
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description="Mine chart style statistics from PDF papers")
    ap.add_argument("pdfs", nargs="*", help="PDF paths or glob patterns")
    ap.add_argument("--out", default="output/mined/style_report.json", help="statistics JSON")
    ap.add_argument("--template", default=None, help="optional StyleConfig JSON template path")
    ap.add_argument("--top", type=int, default=10, help="number of top colors")
    ap.add_argument("--max-pages", type=int, default=0, help="0 = all pages")
    ap.add_argument("--from-report", default=None,
                    help="reuse an existing report JSON (skip PDF scanning)")
    ap.add_argument("--min-papers", type=int, default=0,
                    help="template filter: min number of papers using the color")
    ap.add_argument("--min-saturation", type=float, default=0.25)
    ap.add_argument("--max-lightness", type=float, default=0.88)
    args = ap.parse_args()

    if args.from_report:
        with open(args.from_report, "r", encoding="utf-8") as fh:
            summary = json.load(fh)
        print("reused report:", args.from_report)
    else:
        paths = []
        for pattern in args.pdfs:
            paths.extend(glob.glob(pattern))
        paths = sorted(set(paths))
        if not paths:
            raise SystemExit("no PDF matched")
        reports = []
        for p in paths:
            try:
                reports.append(extract_pdf(p, args.max_pages))
                print("scanned", os.path.basename(p))
            except Exception as e:  # 单篇失败不影响整体
                print("skip", os.path.basename(p), str(e)[:80])
        summary = aggregate(reports, args.top)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        print("report ->", os.path.abspath(args.out))

    if args.template:
        tpl = to_template(summary, min_papers=args.min_papers,
                          min_saturation=args.min_saturation,
                          max_lightness=args.max_lightness)
        os.makedirs(os.path.dirname(os.path.abspath(args.template)) or ".", exist_ok=True)
        with open(args.template, "w", encoding="utf-8") as fh:
            json.dump(tpl, fh, ensure_ascii=False, indent=2)
        print("template ->", os.path.abspath(args.template))
        print("categorical:", tpl["categorical"])


if __name__ == "__main__":
    main()
