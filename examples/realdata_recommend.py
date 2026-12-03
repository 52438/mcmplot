# -*- coding: utf-8 -*-
"""用 plot_bank 里的真实数据集跑推荐器，并把推荐图型真正画出来。

运行：
    export PYTHONPATH=<mcmplot 项目根>
    python examples/realdata_recommend.py

数据集根目录默认取 plot_bank 的 python_tutorial/datasets/data，
可用环境变量 MCM_REALDATA 覆盖。数据只读，不复制、不清洗。
"""
from __future__ import annotations

import os
from typing import Dict, List, Tuple


from mcmplot import charts, io, style
from mcmplot.charts.recommend import profile_frame, recommend

DEFAULT_DATA = (
    "C:/Users/21001/WorkBuddy/2026-11-09-17-44-09/"
    "plot_bank/vendor/python_tutorial/datasets/data"
)
ROOT = os.environ.get("MCM_REALDATA", DEFAULT_DATA)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "output", "realdata")

# (数据文件, 分析意图, 取前几条推荐出图)
CASES: List[Tuple[str, str, int]] = [
    ("california_cities.csv", "geography", 2),
    ("mpg_ggplot2.csv", "compare", 3),
    ("AirPassengers.csv", "trend", 2),
    ("mpg_ggplot2.csv", "distribution", 2),
    ("mpg_ggplot2.csv", "relationship", 3),
    ("california_cities.csv", "ranking", 2),
]


def main() -> None:
    style.use("mcm")
    if not os.path.isdir(ROOT):
        print("[skip] 真实数据集目录不存在，跳过：%s\n"
              "       可用环境变量 MCM_REALDATA 指向其他数据集目录。" % ROOT)
        return
    os.makedirs(OUT, exist_ok=True)
    # 清掉上一轮残留：同一意图的推荐图型可能随规则变化，旧文件名会变成孤儿
    import glob
    for pat in ("*.png", "*.pdf"):
        for path in glob.glob(os.path.join(OUT, pat)):
            try:
                os.remove(path)
            except OSError:
                pass
    failures: List[Dict[str, str]] = []
    total = 0

    for filename, intent, top in CASES:
        path = os.path.join(ROOT, filename)
        if not os.path.exists(path):
            print(f"[skip] {filename}: 数据不存在 ({path})")
            continue
        df = io.read_any(path)
        prof = profile_frame(df)
        recs = recommend(df, intent, top=8)

        print(f"\n=== {filename} / {intent} | shape={df.shape} ===")
        print(f"  画像: numeric={len(prof.numeric)} categorical={len(prof.categorical)} "
              f"datetime={len(prof.datetime)} lon/lat={prof.lon}/{prof.lat} "
              f"index_like={prof.index_like}")
        for i, r in enumerate(recs[:top], 1):
            print(f"  {i}. {r.name:22} {r.score:5.2f}  {r.reason}")

        for i, r in enumerate(recs[:top], 1):
            total += 1
            stem = f"{os.path.splitext(filename)[0]}_{intent}_{i:02d}_{r.name}"
            try:
                fig, ax = r.call()
                paths = style.save(fig, stem, OUT)
                print(f"     -> {os.path.basename(paths[-1])}")
            except Exception as exc:  # 推荐不可执行也是有用信息
                failures.append({"dataset": filename, "intent": intent,
                                 "chart": r.name, "error": f"{type(exc).__name__}: {exc}"})
                print(f"     [FAIL] {r.name}: {type(exc).__name__}: {exc}")
                plt.close("all")

    print(f"\n共调用 {total} 条推荐，失败 {len(failures)} 条")
    for f in failures:
        print("  ", f)
    print(f"figures -> {OUT}")


if __name__ == "__main__":
    main()
