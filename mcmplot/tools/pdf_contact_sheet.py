# -*- coding: utf-8 -*-
"""pdf_contact_sheet.py —— 把论文/报告 PDF 逐页渲染成缩略图总览。

用途：快速定位 O 奖论文里的图表页、核对论文插图的版式与配色。
从 `_research_mcm/contact.py` 的一次性脚本整理而来，现支持命令行参数，
可复用于任意 PDF，产物写入指定输出目录，不修改源 PDF。

用法
----
    python tools/pdf_contact_sheet.py paper.pdf --outdir output/scan
    python tools/pdf_contact_sheet.py a.pdf b.pdf --outdir output/scan \
        --scale 0.8 --cols 4 --rows 3 --prefix scan

依赖：pymupdf、pillow（均为本机已有环境）。
"""
from __future__ import annotations

import argparse
import glob
import os
from typing import List

import pymupdf
from PIL import Image, ImageDraw


def render(pdf_path: str, outdir: str, scale: float = 0.6,
           cols: int = 4, rows: int = 3, tile_w: int = 300,
           tile_h: int = 400, prefix: str | None = None) -> List[str]:
    """把单份 PDF 渲染成多张联系表 PNG，返回写出的路径列表。"""
    doc = pymupdf.open(pdf_path)
    stem = prefix or os.path.splitext(os.path.basename(pdf_path))[0]
    thumbs = []
    for i, page in enumerate(doc):
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        thumbs.append((i + 1, img))
    per = cols * rows
    written = []
    for batch in range((len(thumbs) + per - 1) // per):
        sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), "white")
        draw = ImageDraw.Draw(sheet)
        for j, (pageno, img) in enumerate(thumbs[batch * per:(batch + 1) * per]):
            r, c = divmod(j, cols)
            img.thumbnail((tile_w - 10, tile_h - 25))
            sheet.paste(img, (c * tile_w + 5, r * tile_h + 20))
            draw.text((c * tile_w + 5, r * tile_h + 3), "p%d" % pageno, fill="red")
        os.makedirs(outdir, exist_ok=True)
        out = os.path.join(outdir, "%s_sheet%d.png" % (stem, batch + 1))
        sheet.save(out)
        written.append(os.path.abspath(out))
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Render PDF pages into contact sheets")
    ap.add_argument("pdfs", nargs="+", help="PDF paths or glob patterns")
    ap.add_argument("--outdir", default="output/scan", help="output directory")
    ap.add_argument("--scale", type=float, default=0.6, help="render scale, default 0.6")
    ap.add_argument("--cols", type=int, default=4, help="columns per sheet")
    ap.add_argument("--rows", type=int, default=3, help="rows per sheet")
    ap.add_argument("--tile-w", type=int, default=300, help="tile width in px")
    ap.add_argument("--tile-h", type=int, default=400, help="tile height in px")
    ap.add_argument("--prefix", default=None, help="override output filename prefix")
    args = ap.parse_args()
    paths = []
    for pattern in args.pdfs:
        for pdf in sorted(glob.glob(pattern)):
            paths.extend(render(pdf, args.outdir, args.scale, args.cols, args.rows,
                                args.tile_w, args.tile_h, args.prefix))
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
