# -*- coding: utf-8 -*-
"""fuzz_charts.py —— 65 个图型的脏数据/边界变异压测 + guard 验收口径。

做法不手工维护第二套调用表：临时把 `charts` / `workflows` 的函数替换成
记录器，跑一遍 `tests/test_smoke.py::test_all_charts_return_axes`，拿到
59 个图型的真实调用参数；再补 6 个冒烟没覆盖的图型（calibration /
choropleth / pareto_front / residual_panel / roc / wordcloud）。

然后对每个调用做变异：30% NaN、5% inf、单类别、单行、重复索引、
超长标签、常数列、放大到 5000 行、空表。记录：

* 未捕获异常（崩溃）；
* 画出来但 audit_figure 判 blank（退化空图）；
* 受控拒绝（guard）：图型入口主动抛 ValueError。

guard 验收口径（#026 定，工具、契约测试、文档共用同一套判定）：

R1 类型   受控拒绝只认 ValueError。其它任何异常类型都是崩溃，与消息内容无关。
          （旧版靠消息关键词猜，会把 TypeError 误判成 guard。）
R2 前置   guard 必须在建 figure 之前抛出，不能留下半成品图（句柄泄漏）。
R3 可执行 消息要能指明缺什么、怎么改：中文 + 动作词（至少/必须/需要/缺少…）。
R4 自洽   阈值与实测值不能自相矛盾；不能暴露无效派生值（period=0）；
          不能泄漏 numpy repr（np.int64(0)）。
R5 不过严 清洗掉无效行后仍能画的数据，不允许被直接拒绝。
R6 中文   guard 消息统一中文（库面向中文竞赛论文）。

输出 output/fuzz/fuzz_report.json + fuzz_report.md，末尾给出 PASS/FAIL 闸门。
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcmplot import charts, style, workflows  # noqa: E402
from mcmplot.tools.figure_audit import audit_figure  # noqa: E402

OUT = ROOT / "output" / "fuzz"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(2026)

# ------------------------------------------------------------------ 口径判定
CN_RE = re.compile(r"[\u4e00-\u9fff]")
ACTION_WORDS = ("至少", "必须", "需要", "缺少", "请", "不能", "应", "可用",
                "只接受", "没有")
# 消息给出失败原因时用这些词说明"到底哪儿不满足"
EXPLAIN_TOKENS = ("全部相同", "都相同", "值全相同", "唯一值", "恒为",
                  "全部等于", "全为同一")
NEED_NUM_RE = re.compile(r"至少[^0-9]{0,4}(\d+)")
HAVE_NUM_RE = re.compile(r"当前[^0-9]{0,12}(\d+)")

RULES = ("R1_type", "R2_pre", "R3_msg", "R4_self", "R5_strict", "R6_cn")


def classify_exception(exc: BaseException) -> str:
    """R1：受控拒绝只认 ValueError。"""
    return "guard" if isinstance(exc, ValueError) else "crash"


def check_guard_message(msg: str) -> List[str]:
    """R3/R4/R6：消息质量。返回违反的规则码列表。"""
    bad: List[str] = []
    if not CN_RE.search(msg):
        bad.append("R6_cn")
    if not any(w in msg for w in ACTION_WORDS):
        bad.append("R3_msg")
    need = NEED_NUM_RE.search(msg)
    have = HAVE_NUM_RE.search(msg)
    if need and have and int(have.group(1)) >= int(need.group(1)):
        if not any(t in msg for t in EXPLAIN_TOKENS):
            bad.append("R4_self")
    if re.search(r"period\s*=\s*0\b", msg):
        bad.append("R4_self")
    if "np." in msg:
        bad.append("R4_self")
    return bad


def sanitize_value(v: Any) -> Any:
    """R5 对照组：丢掉所有含无效值的行，模拟"清洗后再画"。"""
    if isinstance(v, pd.DataFrame):
        out = v.copy()
        for c in out.columns:
            if pd.api.types.is_numeric_dtype(out[c]):
                out[c] = pd.to_numeric(out[c], errors="coerce")
                out[c] = out[c].replace([np.inf, -np.inf], np.nan)
        return out.dropna().reset_index(drop=True)
    if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number):
        b = v.astype(float, copy=True)
        b[~np.isfinite(b)] = np.nan
        return b[np.isfinite(b)]
    return v


def sanitize_args(args, kwargs):
    return ([sanitize_value(a) for a in args],
            {k: sanitize_value(v) for k, v in kwargs.items()})


# ---------------------------------------------------------------- 变异器
def _numeric_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def mutate_df(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    out = df.copy(deep=True)
    num = _numeric_cols(out)
    obj = [c for c in out.columns if pd.api.types.is_object_dtype(out[c])
           or isinstance(out[c].dtype, pd.CategoricalDtype)]
    if kind == "nan30":
        for c in num:
            out[c] = out[c].astype(float)
            m = RNG.random(len(out)) < 0.30
            out.loc[m, c] = np.nan
    elif kind == "inf5":
        for c in num:
            out[c] = out[c].astype(float)
            m = RNG.random(len(out)) < 0.05
            out.loc[m, c] = np.inf
    elif kind == "single_cat":
        for c in obj:
            vals = out[c].dropna()
            if len(vals):
                out[c] = vals.iloc[0]
    elif kind == "one_row":
        out = out.iloc[:1].copy()
    elif kind == "dup_index":
        out = pd.concat([out, out], axis=0)
    elif kind == "long_label":
        for c in obj:
            out[c] = out[c].astype(str) + "—一个非常长的类别名称用来压刻度"
    elif kind == "constant":
        for c in num:
            # 保留单调递增的 x/时间列：把它们压成常数等于把"横轴"删了，
            # 不是脏数据而是退化输入；其余数值列压成 1 观察零方差行为。
            if out[c].nunique(dropna=True) > 1 and out[c].is_monotonic_increasing:
                continue
            out[c] = 1.0
    elif kind == "big":
        n = max(1, math.ceil(5000 / max(len(out), 1)))
        out = pd.concat([out] * n, ignore_index=True).head(5000)
    elif kind == "empty":
        out = out.iloc[0:0].copy()
    else:
        raise ValueError(kind)
    return out


def _mutate_array(a: np.ndarray, kind: str) -> np.ndarray:
    if kind == "empty":
        return a[:0]
    if kind == "one_row":
        return a[:1]
    if kind == "constant":
        return np.ones_like(a)
    b = a.astype(float, copy=True)
    if kind == "nan30":
        mask = RNG.random(b.shape) < 0.30
        b[mask] = np.nan
    elif kind == "inf5":
        mask = RNG.random(b.shape) < 0.05
        b[mask] = np.inf
    return b


def mutate_args(args, kwargs, kind):
    new_args = []
    for a in args:
        if isinstance(a, pd.DataFrame):
            new_args.append(mutate_df(a, kind))
        elif isinstance(a, np.ndarray) and np.issubdtype(a.dtype, np.number):
            new_args.append(_mutate_array(a, kind))
        else:
            new_args.append(copy.deepcopy(a))
    new_kw = {}
    for k, v in kwargs.items():
        if isinstance(v, pd.DataFrame):
            new_kw[k] = mutate_df(v, kind)
        elif isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number):
            new_kw[k] = _mutate_array(v, kind)
        else:
            new_kw[k] = copy.deepcopy(v)
    return new_args, new_kw


# ---------------------------------------------------------------- 执行单个用例
def _call(name: str, args, kwargs):
    fn = getattr(charts, name) if hasattr(charts, name) else getattr(workflows, name)
    return fn(*args, **kwargs)


def _audit_fig(fig) -> List[str]:
    rep = audit_figure(fig, min_font=8.0)
    return [f.check for f in rep.findings if f.check in ("blank", "render")]


def run_one(name: str, args, kwargs, *, probe_strict: bool = True) -> Dict[str, Any]:
    """跑一次调用，返回带口径判定结果的行。"""
    before = set(plt.get_fignums())
    row: Dict[str, Any] = {"chart": name}
    try:
        out = _call(name, args, kwargs)
        fig = out[0]
        issues = _audit_fig(fig)
        plt.close(fig)
        row["status"] = "blank" if issues else "ok"
        row["detail"] = issues
    except Exception as exc:
        status = classify_exception(exc)
        msg = "%s: %s" % (type(exc).__name__, str(exc)[:200])
        row["status"] = status
        row["exc_type"] = type(exc).__name__
        row["detail"] = msg
        row["trace"] = traceback.format_exc().splitlines()[-4:]
        if status == "guard":
            bad = check_guard_message(str(exc))
            after = set(plt.get_fignums())
            leaked = sorted(after - before)
            if leaked:
                bad.append("R2_pre")
                plt.close(leaked)
            row["violations"] = bad
            if probe_strict:
                sa, sk = sanitize_args(args, kwargs)
                try:
                    _call(name, sa, sk)
                except Exception as exc2:
                    if not isinstance(exc2, ValueError):
                        row["retry"] = "crash: %s: %s" % (type(exc2).__name__, str(exc2)[:120])
                else:
                    row["violations"] = bad + ["R5_strict"]
                    row["retry"] = "cleaned_input_plots"
    return row


# ---------------------------------------------------------------- 调用采集
def _missing_cases() -> List[Tuple[str, Any, pd.DataFrame]]:
    cal = pd.DataFrame({
        "y": [0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0],
        "p": [0.1, 0.9, 0.2, 0.75, 0.8, 0.3, 0.65, 0.85, 0.25, 0.7, 0.55, 0.4],
    })
    cho = pd.DataFrame({
        "country": ["China", "United States", "Brazil", "India", "France",
                    "Australia", "Japan", "South Africa"],
        "value": [9.2, 6.1, 4.8, 3.0, 2.5, 1.2, 8.0, np.nan],
    })
    par = pd.DataFrame({
        "cost": [1, 2, 3, 4, 5, 6, 7, 8],
        "score": [0.2, 0.6, 0.9, 0.85, 0.95, 0.82, 0.7, 0.55],
    })
    res = pd.DataFrame({
        "actual": RNG.normal(10, 4, 40),
        "pred": RNG.normal(10, 3, 40),
    })
    roc = pd.DataFrame({
        "y": [0, 0, 0, 0, 1, 1, 1, 1, 0, 1] * 3,
        "score": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 0.15, 0.75] * 3,
    })
    wc = pd.DataFrame({
        "word": ["hydrology", "model", "data", "runoff", "calibration",
                 "validation", "uncertainty", "remote", "sensing", "basin",
                 "climate", "soil", "water", "gauge", "flood", "drought"],
        "weight": [12, 10, 9, 8, 7, 6, 5, 4, 4, 3, 3, 2, 2, 1, 1, 1],
    })
    return [
        ("calibration_curve", ("y", "p"), cal),
        ("choropleth_map", ("country", "value"), cho),
        ("pareto_front", ("cost", "score"), par),
        ("residual_panel", ("actual", "pred"), res),
        ("roc_curve", ("y", "score"), roc),
        ("wordcloud", ("word", "weight"), wc),
    ]


def collect_calls() -> List[Tuple[str, Tuple[Any, ...], Dict[str, Any]]]:
    """用记录器跑冒烟测试，拿到 59 个图型的真实调用参数。"""
    import tests.test_smoke as smoke

    names = {n for n in dir(charts)
             if not n.startswith("_") and callable(getattr(charts, n))
             and getattr(getattr(charts, n), "__module__", "").startswith("mcmplot.charts")}
    names |= {"workflow_diagram", "mindmap"}
    originals = {n: getattr(charts, n) for n in names if hasattr(charts, n)}
    worigin = {n: getattr(workflows, n) for n in ("workflow_diagram", "mindmap")}
    recs: List[Tuple[str, Tuple[Any, ...], Dict[str, Any]]] = []

    def make_rec(name):
        def rec(*args, **kwargs):
            recs.append((name, copy.deepcopy(args), copy.deepcopy(kwargs)))
            f, a = plt.subplots()
            return f, a
        return rec

    for n in originals:
        setattr(charts, n, make_rec(n))
    for n in worigin:
        setattr(workflows, n, make_rec(n))
    try:
        smoke.test_all_charts_return_axes()
    finally:
        for n, fn in originals.items():
            setattr(charts, n, fn)
        for n, fn in worigin.items():
            setattr(workflows, n, fn)
        plt.close("all")

    # 同名图型可能有多个变体（如 stacked_bar normalize）；每个名字只留第一条
    seen, out = set(), []
    for name, args, kwargs in recs:
        if name not in seen:
            seen.add(name)
            out.append((name, args, kwargs))
    return out


def _missing_call(name: str, cols: Tuple[str, str], df: pd.DataFrame):
    """把 6 个冒烟未覆盖图型的 DataFrame 入参还原成真实调用。"""
    if name == "calibration_curve":
        return (df, cols[0], cols[1]), {}
    if name == "choropleth_map":
        return (df, cols[0], cols[1]), {"level": "countries", "focus": True}
    if name == "pareto_front":
        return (df, cols[0], cols[1]), {}
    if name == "residual_panel":
        return (df, cols[0], cols[1]), {}
    if name == "roc_curve":
        return (df, cols[0], cols[1]), {}
    if name == "wordcloud":
        return (df, cols[0]), {"weight": cols[1]}
    raise KeyError(name)


def _static_cases() -> List[Tuple[str, Any, Any]]:
    """不进 DataFrame 变异链的图型：分层框架图与两个轴装饰器。

    旧版压测只覆盖 ``charts`` 的表格入口与两个 workflow，``framework``、
    ``add_north_arrow``、``add_scale_bar`` 从未被跑到——其中两个装饰器
    传 ``ax=None`` 会抛 AttributeError（崩溃而非受控拒绝）。
    这里给每个补一条合法输入 + 一条退化输入。
    """
    def _decor_base(fn):
        def call():
            fig, ax = plt.subplots()
            try:
                # 装饰器真实用法是叠在底图上，先画点内容再叠加，
                # 否则空坐标轴会被审查器判成 blank（误报）。
                ax.plot([0, 1], [0, 1], color="#222222", lw=1.0)
                fn(ax)
            except Exception:
                plt.close(fig)
                raise
            return fig, ax
        return call

    def _decor_bare(fn):
        def call():
            return fn(None)
        return call

    layers = [
        {"name": "Data", "tag": "L1", "items": ["Collect", "Clean"]},
        {"name": "Model", "tag": "L2", "items": ["Fit", "Validate"]},
    ]
    return [
        ("framework",
         lambda: workflows.framework(layers,
                                     feedback={"from": 2, "to": 1,
                                               "label": "Re-calibration"}),
         lambda: workflows.framework([])),
        ("add_north_arrow", _decor_base(charts.add_north_arrow),
         _decor_bare(charts.add_north_arrow)),
        ("add_scale_bar", _decor_base(charts.add_scale_bar),
         _decor_bare(charts.add_scale_bar)),
    ]


def main() -> None:
    style.use("mcm")
    calls = collect_calls()
    print("[collect] %d unique chart calls from smoke" % len(calls))
    missing = _missing_cases()
    statics = _static_cases()
    all_names = sorted({n for n, _, _ in calls}
                       | {n for n, _, _ in missing}
                       | {n for n, _, _ in statics})
    print("[collect] %d unique chart types" % len(all_names))

    kinds = ["nan30", "inf5", "single_cat", "one_row", "dup_index",
             "long_label", "constant", "big", "empty"]
    rows: List[Dict[str, Any]] = []

    # base 行：合法输入必须能画出来（不许被 guard 挡住）
    for n, args, kwargs in calls:
        r = run_one(n, args, kwargs, probe_strict=False)
        r["mutation"] = "base"
        rows.append(r)
    for n, cols, df in missing:
        a2, k2 = _missing_call(n, cols, df)
        r = run_one(n, a2, k2, probe_strict=False)
        r["mutation"] = "base"
        rows.append(r)

    for n, args, kwargs in calls:
        for kind in kinds:
            if not any(isinstance(a, (pd.DataFrame, np.ndarray)) for a in args) and \
               not any(isinstance(v, (pd.DataFrame, np.ndarray)) for v in kwargs.values()):
                continue
            a2, k2 = mutate_args(args, kwargs, kind)
            r = run_one(n, a2, k2)
            r["mutation"] = kind
            rows.append(r)
    for n, cols, df in missing:
        for kind in ("nan30", "inf5", "single_cat", "one_row", "empty"):
            md = mutate_df(df, kind)
            a2, k2 = _missing_call(n, cols, md)
            r = run_one(n, a2, k2)
            r["mutation"] = kind
            rows.append(r)

    # 静态用例：合法输入 + 退化输入各一条
    for n, base_call, bad_call in statics:
        try:
            out = base_call()
            fig = out[0]
            issues = _audit_fig(fig)
            plt.close(fig)
            rows.append({"chart": n, "mutation": "base",
                         "status": "blank" if issues else "ok", "detail": issues})
        except Exception as exc:
            status = classify_exception(exc)
            rows.append({"chart": n, "mutation": "base", "status": status,
                         "exc_type": type(exc).__name__,
                         "detail": "%s: %s" % (type(exc).__name__, str(exc)[:200])})
        try:
            out = bad_call()
            fig = out[0]
            issues = _audit_fig(fig)
            plt.close(fig)
            rows.append({"chart": n, "mutation": "degenerate",
                         "status": "blank" if issues else "ok", "detail": issues})
        except Exception as exc:
            status = classify_exception(exc)
            row = {"chart": n, "mutation": "degenerate", "status": status,
                   "exc_type": type(exc).__name__,
                   "detail": "%s: %s" % (type(exc).__name__, str(exc)[:200])}
            if status == "guard":
                bad = check_guard_message(str(exc))
                if bad:
                    row["violations"] = bad
            rows.append(row)

    summary: Dict[str, int] = {}
    for r in rows:
        summary[r["status"]] = summary.get(r["status"], 0) + 1
    bad_guards = [r for r in rows if r["status"] == "guard" and r.get("violations")]
    summary["guard_bad"] = len(bad_guards)
    base_bad = [r for r in rows if r["mutation"] == "base" and r["status"] != "ok"]
    summary["base_bad"] = len(base_bad)

    crashes = [r for r in rows if r["status"] == "crash"]
    blanks = [r for r in rows if r["status"] == "blank"]
    guards = [r for r in rows if r["status"] == "guard"]
    print("[summary]", summary)
    print("[crashes] %d; [blank] %d; [guard] %d; [guard_bad] %d; [base_bad] %d"
          % (len(crashes), len(blanks), len(guards), len(bad_guards), len(base_bad)))
    for r in crashes[:30]:
        print("CRASH", r["chart"], r["mutation"], r["detail"])
    for r in blanks[:20]:
        print("BLANK", r["chart"], r["mutation"])
    for r in bad_guards[:30]:
        print("GUARD_BAD", r["chart"], r["mutation"], r.get("violations"), r["detail"])

    gate_ok = (not crashes and not blanks and not bad_guards and not base_bad)
    summary["gate"] = "PASS" if gate_ok else "FAIL"

    (OUT / "fuzz_report.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1),
        encoding="utf-8")

    lines = ["# 65 图型脏数据压测 + guard 验收口径", "",
             "- 图型：%d；用例：%d" % (len(all_names), len(rows)),
             "- 汇总：%s" % summary, "",
             "- 闸门：%s（要求 crash=0 / blank=0 / guard_bad=0 / base_bad=0）"
             % summary["gate"], "",
             "## 验收口径", ""]
    lines += [
        "- R1 类型：受控拒绝只认 ValueError，其它异常类型一律算崩溃；",
        "- R2 前置：guard 必须在建 figure 之前抛出，不留半成品图；",
        "- R3 可执行：消息为中文且含动作词，能指明缺什么、怎么改；",
        "- R4 自洽：阈值与实测值不矛盾，不暴露无效派生值与 numpy repr；",
        "- R5 不过严：清洗掉无效行后能画的数据不得被直接拒绝；",
        "- R6 中文：guard 消息统一中文。", "",
        "## 崩溃", ""]
    if crashes:
        for r in crashes:
            lines.append("- `%s` × `%s`：%s" % (r["chart"], r["mutation"], r["detail"]))
    else:
        lines.append("- 无")
    lines += ["", "## 退化空图", ""]
    if blanks:
        for r in blanks:
            lines.append("- `%s` × `%s`" % (r["chart"], r["mutation"]))
    else:
        lines.append("- 无")
    lines += ["", "## 不合格的受控拒绝（违反口径）", ""]
    if bad_guards:
        for r in bad_guards:
            lines.append("- `%s` × `%s`：%s —— %s"
                         % (r["chart"], r["mutation"],
                            "、".join(r.get("violations", [])), r["detail"]))
    else:
        lines.append("- 无")
    lines += ["", "## 合法输入画不出来（base 失败）", ""]
    if base_bad:
        for r in base_bad:
            lines.append("- `%s`：%s" % (r["chart"], r["detail"]))
    else:
        lines.append("- 无")
    lines += ["", "## 受控拒绝明细（合格部分）", ""]
    for r in guards:
        lines.append("- `%s` × `%s`：%s" % (r["chart"], r["mutation"], r["detail"]))
    (OUT / "fuzz_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[write]", OUT / "fuzz_report.json")
    print("[gate]", summary["gate"])
    if not gate_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
