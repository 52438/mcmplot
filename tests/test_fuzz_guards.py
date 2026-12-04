# -*- coding: utf-8 -*-
"""guard 验收口径的契约测试（#026）。

工具 `mcmplot/tools/fuzz_charts.py` 负责压测，本文件负责**把口径钉死**，
避免以后有人改判定逻辑时无声退化：

R1 类型   受控拒绝只认 ValueError，输入错误不得抛 KeyError。
R2 前置   guard 必须在建 figure 之前抛出。
R3 可执行 消息含动作词，能指明缺什么、怎么改。
R4 自洽   阈值与实测值不矛盾，不暴露无效派生值与 numpy repr。
R5 不过严 清洗掉无效行后能画的数据不得被直接拒绝。
R6 中文   库层异常消息统一中文。

另加两条覆盖面断言：65 个图型 + 3 个工作流图必须全部进入压测集，
以及合法输入必须能画出来（base 行）。
"""
from __future__ import annotations

import ast
import os
import pathlib
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcmplot import charts, style, workflows  # noqa: E402
from mcmplot.tools import fuzz_charts as fz  # noqa: E402

CN_RE = re.compile(r"[\u4e00-\u9fff]")
CHART_MODULES = ["distribution", "comparison", "timeseries", "matrix",
                 "spatial", "network", "extra", "diagnostics", "validation",
                 "clustering", "dynamic", "uncertainty", "tradeoff"]
# 库层异常消息必须中文；工具层（tools/）允许英文
LIB_FILES = (["mcmplot/charts/%s.py" % m for m in CHART_MODULES]
             + ["mcmplot/workflows/pipeline.py", "mcmplot/utils.py",
                "mcmplot/style.py", "mcmplot/latex.py", "mcmplot/map_compliance.py"])

_COVERED = None


def _covered_names():
    """压测集覆盖到的图型名（冒烟录制 + 6 个补测 + 3 个静态用例）。"""
    global _COVERED
    if _COVERED is None:
        names = {n for n, _, _ in fz.collect_calls()}
        names |= {n for n, _, _ in fz._missing_cases()}
        names |= {n for n, _, _ in fz._static_cases()}
        _COVERED = names
    return _COVERED


def _raised_messages(path):
    """用 AST 取文件里所有 raise 的消息文本，避免正则漏掉跨行写法。"""
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Raise) or node.exc is None:
            continue
        call = node.exc
        if not isinstance(call, ast.Call) or not call.args:
            continue
        arg = call.args[0]
        if isinstance(arg, ast.Name):
            # 消息是变量（如 map_compliance 里拼好的 msg），静态不可判定；
            # 由"库层不得 raise RuntimeError"那条断言兜底。
            continue
        try:
            text = ast.unparse(arg)
        except Exception:
            continue
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            text = arg.value
        out.append((node.lineno, text))
    return out


# ------------------------------------------------------------------ R1 类型
def test_guard_classification_is_type_based():
    """R1：只有 ValueError 算受控拒绝，其余异常类型一律算崩溃。"""
    assert fz.classify_exception(ValueError("x")) == "guard"
    for exc in (TypeError("x"), KeyError("x"), IndexError("x"),
                ZeroDivisionError("x"), RuntimeError("x")):
        assert fz.classify_exception(exc) == "crash", exc
    # 旧版靠消息关键词猜：消息里带"至少"的 TypeError 必须算崩溃
    assert fz.classify_exception(TypeError("至少需要 1 个")) == "crash"


def test_library_raises_no_keyerror():
    """R1：用户输入路径不得抛 KeyError（KeyError 会带引号且语义不对）。"""
    for path in LIB_FILES:
        for lineno, text in _raised_messages(path):
            assert "KeyError" not in text, "%s:%d 仍有 KeyError" % (path, lineno)
        src = (ROOT / path).read_text(encoding="utf-8")
        assert "raise KeyError" not in src, "%s 仍有 raise KeyError" % path
        assert "raise RuntimeError" not in src, \
            "%s 仍有 raise RuntimeError（受控拒绝一律用 ValueError）" % path


def test_input_errors_are_value_error():
    """R1：缺列、未知意图、找不到基准 series 都是 ValueError。"""
    from mcmplot.charts.recommend import recommend
    from mcmplot.utils import require_columns

    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    try:
        require_columns(df, ["a", "zzz"])
        raise AssertionError("缺列应当报错")
    except ValueError as exc:
        assert "缺少列" in str(exc), str(exc)
        assert "zzz" in str(exc), "消息要指出缺哪列"
    try:
        recommend(df, intent="no_such_intent")
        raise AssertionError("未知意图应当报错")
    except ValueError as exc:
        assert "意图" in str(exc), str(exc)


# ------------------------------------------------------------------ R2 前置
def test_guards_precede_figure_creation():
    """R2：guard 必须在建 figure 之前抛出，不留半成品图。"""
    style.use("mcm")
    before = set(plt.get_fignums())
    try:
        workflows.framework([])
    except ValueError as exc:
        assert "层" in str(exc), str(exc)
    else:
        raise AssertionError("空层应当被拒绝")
    try:
        charts.add_north_arrow(None)
    except ValueError as exc:
        assert "坐标轴" in str(exc), str(exc)
    else:
        raise AssertionError("ax=None 应当被拒绝")
    try:
        charts.add_scale_bar(None)
    except ValueError:
        pass
    else:
        raise AssertionError("ax=None 应当被拒绝")
    leaked = set(plt.get_fignums()) - before
    assert not leaked, "guard 之后不应留下新建的 figure：%s" % sorted(leaked)


# ------------------------------------------------------------------ R3/R4/R6
def test_guard_message_checks():
    """R3/R4/R6：消息检查器能正反两面判定。"""
    # 合规
    assert fz.check_guard_message("qq_plot 至少需要 3 个有限值；当前只有 2 个") == []
    assert fz.check_guard_message("radar_band 至少需要 3 个 category 和 1 个 series") == []
    # R6 英文
    assert "R6_cn" in fz.check_guard_message("needs at least 3 finite values")
    # R3 无动作词
    assert "R3_msg" in fz.check_guard_message("数值不够")
    # R4 阈值与实测值矛盾（当前 60 却报"至少 3"）
    assert "R4_self" in fz.check_guard_message(
        "qq_plot 至少需要 3 个有限值且不能全为常数；当前 60 个")
    # R4 给出了失败原因就不算矛盾
    assert "R4_self" not in fz.check_guard_message(
        "qq_plot 需要至少 2 个不同的值；当前 60 个值全部相同")
    # R4 暴露无效派生值
    assert "R4_self" in fz.check_guard_message(
        "seasonal_decomposition 需要 n >= 2*period；当前 n=1, period=0")
    # R4 泄漏 numpy repr
    assert "R4_self" in fz.check_guard_message(
        "ROC 曲线只接受二分类标签，实际有 1 类：[np.int64(0)]")


def test_library_error_messages_are_chinese():
    """R6：库层（图表/工作流/工具入口）的异常消息必须含中文。"""
    bad = []
    for path in LIB_FILES:
        for lineno, text in _raised_messages(path):
            if not CN_RE.search(text):
                bad.append("%s:%d %s" % (path, lineno, text[:60]))
    assert not bad, "库层仍有纯英文消息：\n  " + "\n  ".join(bad)


def test_representative_guards_pass_criteria():
    """抽查：典型退化输入的 guard 消息要过口径。"""
    style.use("mcm")
    rng = np.random.default_rng(7)
    cases = [
        (lambda: charts.qq_plot(np.ones(40)), "相同"),
        (lambda: charts.seasonal_decomposition(
            pd.DataFrame({"t": [1], "v": [2.0]}), "t", "v"), "周期"),
        (lambda: charts.radar_facets(
            pd.DataFrame({"c": ["a"], "s": ["x"], "v": [1.0]}), "c", "s", "v"), "category"),
        (lambda: charts.acf_pacf(np.ones(2)), "有限值"),
    ]
    for fn, keyword in cases:
        try:
            fn()
            raise AssertionError("退化输入应当被拒绝")
        except ValueError as exc:
            msg = str(exc)
            assert keyword in msg, "消息要说明缺什么：%s" % msg
            assert not fz.check_guard_message(msg), (msg, fz.check_guard_message(msg))


# ------------------------------------------------------------------ R5 不过严
def test_sanitize_removes_invalid_rows():
    """R5 的对照组：清洗后仍有可绘制数据。"""
    df = pd.DataFrame({"x": [1.0, np.nan, 3.0], "y": [2.0, 3.0, np.inf]})
    out = fz.sanitize_value(df)
    assert len(out) == 1, out
    arr = fz.sanitize_value(np.array([1.0, np.nan, 3.0]))
    assert arr.size == 2, arr


def test_guard_does_not_reject_cleanable_input():
    """R5：清洗后仍能画的数据不许被直接拒绝。"""
    style.use("mcm")
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan], "y": [2.0, 4.0, 5.0, 6.0]})
    clean = df.dropna()
    fig, ax = charts.scatter_fit(clean, "x", "y")
    plt.close(fig)
    # 原始含 NaN 的数据里仍有 3 行可画——库应该清洗后继续，而不是整表拒绝
    row = fz.run_one("scatter_fit", (df, "x", "y"), {}, probe_strict=True)
    assert row["status"] == "ok", row
    assert "R5_strict" not in row.get("violations", []), row


# ------------------------------------------------------------------ 覆盖面
def test_every_chart_type_enters_the_fuzz_set():
    """65 图型 + 3 工作流图必须全部被压测覆盖。"""
    import importlib
    import inspect
    expected = set()
    for name in CHART_MODULES:
        mod = importlib.import_module("mcmplot.charts.%s" % name)
        for x, o in vars(mod).items():
            if inspect.isfunction(o) and not x.startswith("_") and o.__module__ == mod.__name__:
                expected.add(x)
    for x, o in vars(workflows).items():
        if inspect.isfunction(o) and not x.startswith("_") and o.__module__.startswith("mcmplot.workflows"):
            expected.add(x)
    covered = _covered_names()
    missing = sorted(expected - covered)
    assert not missing, "这些图型没进压测集：%s" % missing
    assert len(expected) == 68, "图型+工作流应为 68 个，实际 %d" % len(expected)


def test_fuzz_report_gate_is_pass():
    """若报告已生成，闸门必须是 PASS（可接 CI）。"""
    path = ROOT / "output" / "fuzz" / "fuzz_report.json"
    if not path.exists():
        print("(skip) 尚未生成 fuzz 报告：先跑 python tools/fuzz_charts.py")
        return
    import json
    summary = json.loads(path.read_text(encoding="utf-8"))["summary"]
    assert summary.get("crash", 0) == 0, summary
    assert summary.get("blank", 0) == 0, summary
    assert summary.get("guard_bad", 0) == 0, summary
    assert summary.get("base_bad", 0) == 0, summary
    assert summary.get("gate") == "PASS", summary


# ------------------------------------------------------------------ 推荐可调用性
def _check_datasets():
    """几组"容易让推荐器推错图型"的数据。"""
    rng = np.random.default_rng(3)
    lons = np.linspace(100, 120, 6)
    lats = np.linspace(30, 40, 5)
    grid = pd.DataFrame({"lon": np.repeat(lons, len(lats)),
                         "lat": np.tile(lats, len(lons)),
                         "v": rng.normal(size=30)})
    return {
        "geo_3行": pd.DataFrame({"lon": [100, 110, 120], "lat": [30, 35, 40],
                                 "v": [1.0, 2.0, 3.0]}),
        "完整网格": grid,
        "指标表_每组1行": pd.DataFrame({"plan": ["A", "B", "C"],
                                        "k1": [1.0, 2.0, 3.0],
                                        "k2": [3.0, 1.0, 2.0]}),
        "分类_每组2行": pd.DataFrame({"cat": list("abcd") * 2,
                                      "val": rng.normal(size=8)}),
    }


def test_recommended_charts_are_callable():
    """推荐器给出的每一条推荐，在当前数据上都必须能画出来。

    口径的延伸：guard 只在退化输入上触发，推荐器就不该把"点开就报错"的
    图型推给用户（实测 3 行表被推 stage_heatmap、每组 1 行的表被推
    violin_compare、三个普通数值列被推 surface_3d）。
    """
    style.use("mcm")
    failures = []
    total = 0
    for name, df in _check_datasets().items():
        for intent in ("geography", "trend", "compare", "distribution",
                       "clustering", "comparison", "grid"):
            try:
                recs = charts.recommend(df, intent, top=4)
            except ValueError:
                continue      # 未知意图（compare/comparison 只有一个有效）
            for r in recs:
                total += 1
                try:
                    fig, _ = r.call()
                    plt.close(fig)
                except Exception as exc:
                    failures.append("%s / %s / %s：%s: %s"
                                    % (name, intent, r.name, type(exc).__name__, exc))
    assert total > 0, "没有可检查的推荐"
    assert not failures, "推荐了却画不出来：\n  " + "\n  ".join(failures[:20])


def test_min_rows_gate_and_grid_gate():
    """样本量门槛与网格门槛：不该出现的图型不要出现在推荐里。"""
    from mcmplot.charts.recommend import MIN_ROWS_REQUIRED

    # 3 行的表不该再被推 stage_heatmap（需要至少 4 个有效样本）
    df3 = pd.DataFrame({"lon": [100, 110, 120], "lat": [30, 35, 40],
                        "v": [1.0, 2.0, 3.0]})
    names = [r.name for r in charts.recommend(df3, "geography", top=8)]
    assert "stage_heatmap" not in names, names

    # 每组只有 1 行的表不该被推 violin_compare（每组至少 2 个观测）
    df1 = pd.DataFrame({"plan": ["A", "B", "C"], "k1": [1.0, 2.0, 3.0]})
    names = [r.name for r in charts.recommend(df1, "compare", top=8)]
    assert "violin_compare" not in names, names

    # surface_3d 只在数据构成完整网格时才推
    rng = np.random.default_rng(11)
    scattered = pd.DataFrame({"lon": rng.uniform(100, 120, 30),
                              "lat": rng.uniform(30, 40, 30),
                              "v": rng.normal(size=30)})
    names = [r.name for r in charts.recommend(scattered, "grid", top=8)]
    assert "surface_3d" not in names, names

    assert MIN_ROWS_REQUIRED["stage_heatmap"] == 4
    assert MIN_ROWS_REQUIRED["seasonal_decomposition"] == 8


def test_surface_3d_requires_2d_height_field():
    """R1：surface_3d 的 Z 必须是二维高度场，不许泄漏 matplotlib 的底层报错。"""
    style.use("mcm")
    try:
        charts.surface_3d([0, 1, 2], [0, 1, 2], [1.0, 2.0, 3.0])
        raise AssertionError("一维 Z 应当被拒绝")
    except ValueError as exc:
        assert "二维高度场" in str(exc), str(exc)
    # 合法调用：X/Y 为 1D 坐标、Z 为二维高度场
    fig, _ = charts.surface_3d([0, 1], [0, 1], [[0, 1], [1, 0]])
    plt.close(fig)


if __name__ == "__main__":
    import traceback
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("[ OK ] %s" % name)
            except Exception:
                failed += 1
                print("[FAIL] %s" % name)
                traceback.print_exc()
    print("%d failed" % failed)
    raise SystemExit(1 if failed else 0)
