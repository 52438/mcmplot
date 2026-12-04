# -*- coding: utf-8 -*-
"""校验 README / SKILL 里的数字声明与源码、产物是否一致。

用途：文档里写着「39 个图型」「61 张图」「0.897」这类数字，
改代码后很容易忘记同步。本脚本从源码与 output/ 重新数一遍，
不一致就非零退出，可直接接进 CI。

用法：
    python tools/check_docs.py
    mcmplot docs          # 安装后
"""
from __future__ import annotations

import glob
import inspect
import json
import os
import re
import sys
from typing import Dict, List, Tuple

def _find_root() -> str:
    """从当前文件向上找含 pyproject.toml 的目录。

    源码树里本文件在 tools/，安装后在 mcmplot/tools/，层数不同，
    不能写死 dirname 次数。
    """
    d = os.path.abspath(os.path.dirname(__file__))
    for _ in range(6):
        if os.path.exists(os.path.join(d, "pyproject.toml")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    raise RuntimeError("找不到项目根（缺 pyproject.toml）")


ROOT = _find_root()
DOCS = [
    os.path.join(ROOT, "README.md"),
    os.path.join(ROOT, "..", ".workbuddy", "skills", "mcmplot", "SKILL.md"),
]
# SKILL.md 位于 workspace 的 .workbuddy/ 下（仓库之外），单独 checkout 本仓库时
# 不存在——CI 就是这种情况。缺席只跳过该份文档的一致性检查，不算不一致；
# README.md 在仓库内，缺失必须报错。
DOCS_OPTIONAL = {DOCS[1]}

# 单一事实源：改图型/加示例时只改这里，再由 check() 反向校验文档是否同步。
# 注：recommend/ 的张数由推荐器 plan 决定（每个意图最多 max_charts 张），
# 规则一改这个数就会变——两个示例脚本在写图前会清空自己的目录，
# 所以这里记的是"当前规则下的稳定产出"，规则改动后需同步更新。
EXPECTED_CHARTS = 65
EXPECTED_PNGS = {"quickstart": 18, "extra": 14, "integration": 6,
                 "recommend": 11, "realdata": 14, "clustering_demo": 4,
                 "dynamic_uncertainty": 9, "radar_box": 4,
                 "radar_variants": 3, "spatial": 3, "validation": 4,
                 "tradeoff": 3, "great_lakes": 3}
EXPECTED_PNG_TOTAL = sum(EXPECTED_PNGS.values())


def count_charts() -> int:
    modules = ["distribution", "comparison", "timeseries", "matrix",
               "spatial", "network", "extra", "diagnostics", "validation", "clustering",
               "dynamic", "uncertainty", "tradeoff"]
    total = 0
    for name in modules:
        mod = __import__(f"mcmplot.charts.{name}", fromlist=["x"])
        total += len([x for x, o in vars(mod).items()
                      if inspect.isfunction(o) and not x.startswith("_")
                      and o.__module__ == mod.__name__])
    return total


def count_workflows() -> int:
    """工作流函数的条数（直接数导出函数，不再写死数字）。"""
    mod = __import__("mcmplot.workflows", fromlist=["x"])
    return len([x for x, o in vars(mod).items()
                if inspect.isfunction(o) and not x.startswith("_")
                and o.__module__.startswith("mcmplot.workflows")])


def count_pngs() -> Dict[str, int]:
    """只统计文档承诺的十三组示例图。

    output/ 下另有 latex_pipeline / mined 等辅助产物目录，
    它们不随示例脚本一键重建，不能计入"示例图"总数，否则口径会漂。
    """
    out = {}
    for d in ("quickstart", "extra", "integration", "recommend", "realdata",
              "clustering_demo", "dynamic_uncertainty", "radar_box",
              "radar_variants", "spatial", "validation", "tradeoff",
              "great_lakes"):
        out[d] = len(glob.glob(os.path.join(ROOT, "output", d, "*.png")))
    return out


def read_json(rel: str) -> dict:
    path = os.path.join(ROOT, "output", "mined", rel)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def check() -> List[str]:
    problems: List[str] = []
    charts = count_charts()
    if charts != EXPECTED_CHARTS:
        problems.append(f"图型函数实际 {charts}，清单期望 {EXPECTED_CHARTS}")

    pngs = count_pngs()
    for k, v in EXPECTED_PNGS.items():
        if pngs.get(k) != v:
            problems.append(f"output/{k} 实际 {pngs.get(k)} PNG，清单期望 {v}")
    total = sum(pngs.values())
    if total != EXPECTED_PNG_TOTAL:
        problems.append(f"示例 PNG 总数实际 {total}，清单期望 {EXPECTED_PNG_TOTAL}")

    bench = read_json("recommender_benchmark.json")
    if bench["samples"] != 467 or bench["n_features"] != 31:
        problems.append("ML 样本/特征数与文档（467/31）不一致")
    if abs(bench["results"]["decision_tree"]["accuracy"] - 0.897) > 0.001:
        problems.append("决策树准确率与文档（0.897）不一致")
    if abs(bench["baseline_accuracy"] - 0.479) > 0.001:
        problems.append("基线准确率与文档（0.479）不一致")

    freq = read_json("chart_frequency.json")
    if (freq["papers_with_text_layer"], freq["papers_total"]) != (4, 24):
        problems.append("论文文本层覆盖率与文档（4/24）不一致")

    # 文档里提到的 API 必须真的可导入
    import mcmplot.cli as cli
    for cmd in cli._COMMANDS:
        if cmd not in open(os.path.join(ROOT, "README.md"), encoding="utf-8").read():
            problems.append(f"CLI 子命令 {cmd} 未在 README 中说明")

    for path in DOCS:
        if not os.path.exists(path):
            if path in DOCS_OPTIONAL:
                continue      # 仓库外的文档缺席不视为不一致
            problems.append(f"文档缺失: {path}")
            continue
        txt = open(path, encoding="utf-8").read()
        # 已迁移的工具实现仍被写成顶层模块时给出提示
        if "mcmplot.tools" not in txt and "mcmplot/tools" not in txt:
            problems.append(f"{os.path.basename(path)} 未说明包内工具位置")
        # 文档里的"当前图型数"必须与源码一致，防止只改代码不改文档
        if not re.search(rf"{charts}\s*(个[^\n，。]{{0,12}})?图型", txt):
            problems.append(f"{os.path.basename(path)} 未声明当前图型数 {charts}")

    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    if not re.search(rf"{total}\s*张", readme):
        problems.append(f"README 未声明示例图总数 {total}")

    return problems


def main() -> None:
    problems = check()
    if problems:
        for p in problems:
            print("[FAIL]", p)
        raise SystemExit(1)
    import mcmplot.cli as cli
    bench = read_json("recommender_benchmark.json")
    freq = read_json("chart_frequency.json")
    print(f"文档数字与源码/产物一致：{count_charts()} 图型 + {count_workflows()} 工作流，"
          f"{sum(count_pngs().values())} 张 PNG，"
          f"ML {bench['results']['decision_tree']['accuracy']}/"
          f"{bench['baseline_accuracy']}，论文 "
          f"{freq['papers_with_text_layer']}/{freq['papers_total']} 文本层，"
          f"CLI {len(cli._COMMANDS)} 子命令")


if __name__ == "__main__":
    main()

