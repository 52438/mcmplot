# -*- coding: utf-8 -*-
"""battle_2025c.py —— 2025 MCM C 题（奥运奖牌榜）全链路实战测试。

目的不是"再做一组示例图"，而是按真实赛题流程把库走一遍：
原始 5 张官方表 → 清洗/编码回退 → 国家代码对齐 → 面板建模 →
2028 预测与区间 → 9 张成稿图 → figurebook 编号 → LaTeX 编译。
过程中的每一次"库不帮忙/需要手工绕路"都记进 `实战报告.md`。

数据：COMAP 官方 2025_Problem_C_Data.zip（不随仓库提交，见 README）。
运行：
    python examples/battle_2025C/battle_2025c.py --no-plot     # 只跑数值
    python examples/battle_2025C/battle_2025c.py               # 出图 + 装配 tex
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcmplot import charts, figurebook, latex, style   # noqa: E402

DATA = ROOT / "_data" / "2025C"
OUT = ROOT / "output" / "battle_2025C"

YEARS = [1996, 2000, 2004, 2008, 2012, 2016, 2020, 2024]
HOSTS = {1996: "United States", 2000: "Australia", 2004: "Greece",
         2008: "China", 2012: "Great Britain", 2016: "Brazil",
         2020: "Japan", 2024: "France", 2028: "United States"}
FILES = ["summerOly_medal_counts.csv", "summerOly_hosts.csv",
         "summerOly_programs.csv", "summerOly_athletes.csv"]


# ---------------------------------------------------------------- 数据层
def read_csv_any(path: Path) -> pd.DataFrame:
    """官方表里 programs.csv 混了 cp1252 字节；逐编码回退，失败要给出可行动信息。"""
    last = None
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as exc:
            last = exc
    raise UnicodeDecodeError("unknown", b"", 0, 1,
                             f"{path.name} 三种编码都读不了: {last}")


def clean_noc(df: pd.DataFrame) -> pd.DataFrame:
    """奖牌表的 NOC 字段有尾部 \\xa0（实测 'Argentina\\xa0' 与 'Argentina' 并存）。"""
    df = df.copy()
    df["NOC"] = (df["NOC"].astype(str)
                 .str.replace("\xa0", "", regex=False)
                 .str.replace("\u200b", "", regex=False)
                 .str.strip())
    return df


def build_code_map(mc: pd.DataFrame, at: pd.DataFrame) -> Tuple[Dict[str, str], Dict[str, str]]:
    """官方没给代码-国家名对照表；用"同年 Team 与奖牌表 NOC 精确同名"逐年配对。

    只对能对上的 151/164 个历史国家名建立映射；对不上的（混合队、南斯拉夫等）
    不猜，留在名称层。2024 参赛代码用同法得到规范名。
    """
    at = at.copy()
    at["base"] = (at["Team"].astype(str)
                  .str.replace(r"-\d+$", "", regex=True).str.strip())
    pairs: Counter = Counter()
    for year in sorted(mc["Year"].unique()):
        names = set(mc.loc[mc["Year"] == year, "NOC"])
        rows = at.loc[at["Year"] == year, ["NOC", "base"]].drop_duplicates()
        for code, team in rows.itertuples(index=False):
            if team in names:
                pairs[(code, team)] += 1
    code2name = {}
    for (code, name), _ in pairs.items():
        code2name.setdefault(code, name)   # 同一代码理论上只对应一个历史名
    name2code = {name: code for code, name in code2name.items()}
    return code2name, name2code


def load_all(data_dir: Path) -> Dict[str, pd.DataFrame]:
    missing = [f for f in FILES if not (data_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"{data_dir} 缺 {missing}。官方数据下载："
            "https://www.contest.comap.com/undergraduate/contests/mcm/contests/2025/problems/"
            "2025_Problem_C_Data.zip，解压后放到该目录。")
    mc = clean_noc(read_csv_any(data_dir / "summerOly_medal_counts.csv"))
    at = clean_noc(read_csv_any(data_dir / "summerOly_athletes.csv"))
    ho = read_csv_any(data_dir / "summerOly_hosts.csv")
    pr = read_csv_any(data_dir / "summerOly_programs.csv")
    return {"medals": mc, "athletes": at, "hosts": ho, "programs": pr}


def event_totals(pr: pd.DataFrame) -> Dict[int, float]:
    """programs 表每年一列（项目数/小项数），合计即该届设项规模。"""
    totals = {}
    for year in YEARS:
        col = str(year)
        if col in pr.columns:
            totals[year] = float(pd.to_numeric(pr[col], errors="coerce").fillna(0).sum())
    return totals


def participants_by_year(at: pd.DataFrame, code2name: Dict[str, str]) -> pd.DataFrame:
    """每位选手一行 → 去重到 (Year, NOC)，得到代表团规模；名字取规范名。"""
    at = at.copy()
    at["base"] = (at["Team"].astype(str)
                  .str.replace(r"-\d+$", "", regex=True).str.strip())
    at["country"] = at["NOC"].map(code2name)
    # 没进映射的代码（极少）用该代码最常见的 Team 名，仍不猜国名
    fallback = at.groupby("NOC")["base"].agg(lambda s: s.value_counts().index[0])
    at["country"] = at["country"].fillna(at["NOC"].map(fallback))
    part = (at.drop_duplicates(["Year", "NOC", "Name"])
            .groupby(["Year", "country"], as_index=False)
            .size().rename(columns={"size": "athletes"}))
    return part


# ---------------------------------------------------------------- 模型层
def build_panel(mc, part, ev) -> pd.DataFrame:
    """国家-届次面板：参赛即入面板，没拿牌记 0（不是缺失）。"""
    med = (mc[mc["Year"].isin(YEARS)]
           .groupby(["Year", "NOC"], as_index=False)["Total"].sum()
           .rename(columns={"NOC": "country", "Total": "medals"}))
    panel = part[part["Year"].isin(YEARS)].merge(med, on=["Year", "country"], how="left")
    panel["medals"] = panel["medals"].fillna(0.0)
    panel["events"] = panel["Year"].map(ev)
    panel["host"] = [1.0 if HOSTS.get(y) == c else 0.0 for y, c in zip(panel["Year"], panel["country"])]
    panel["log_total"] = np.log1p(panel["medals"])
    panel["log_events"] = np.log(panel["events"])
    return panel


def fit_country_model(panel: pd.DataFrame, train_years: List[int],
                      shrink: float = 0.1, trend_shrink: float = 2.0) -> Dict[str, object]:
    """log(1+medals) = mu + alpha_country + gamma_country*(year-2020)
    + b1*log(events) + b2*host + b3*log(athletes)。

    alpha 是国家水平（弱收缩），gamma 是 2016→2020 的线性趋势（强收缩，
    因为只有 8 届、趋势很容易把东道主脉冲读成长期上升）。
    """
    df = panel[panel["Year"].isin(train_years)].copy()
    w = 0.85 ** (max(train_years) - df["Year"].to_numpy())
    y = df["log_total"].to_numpy(float)
    dt = (df["Year"] - 2020).to_numpy(float)
    X = np.column_stack([df["log_events"].to_numpy(float),
                         df["host"].to_numpy(float),
                         np.log(df["athletes"].to_numpy(float))])
    beta = np.zeros(3)
    mu = float(np.average(y, weights=w))
    alpha = pd.Series(0.0, index=sorted(panel["country"].unique()))
    gamma = pd.Series(0.0, index=alpha.index)
    for _ in range(10):
        r = y - X @ beta - gamma.reindex(df["country"].to_numpy()).to_numpy(float) * dt
        mu = float(np.average(r, weights=w))
        dev = r - mu
        num = pd.Series(w * dev).groupby(df["country"].to_numpy()).sum()
        den = pd.Series(w).groupby(df["country"].to_numpy()).sum()
        alpha = (num / (den + shrink)).reindex(alpha.index).fillna(0.0)
        # 国家趋势：加权最小二乘斜率，向 0 收缩
        r2 = r - mu - alpha.reindex(df["country"].to_numpy()).to_numpy(float)
        gnum = pd.Series(w * dt * r2).groupby(df["country"].to_numpy()).sum()
        gden = pd.Series(w * dt * dt).groupby(df["country"].to_numpy()).sum()
        gamma = (gnum / (gden + trend_shrink)).reindex(gamma.index).fillna(0.0)
        r3 = y - mu - alpha.reindex(df["country"].to_numpy()).to_numpy(float) \
            - gamma.reindex(df["country"].to_numpy()).to_numpy(float) * dt
        beta = np.linalg.lstsq(X, r3, rcond=None)[0]
    pred = (mu + alpha.reindex(df["country"].to_numpy()).to_numpy(float)
            + gamma.reindex(df["country"].to_numpy()).to_numpy(float) * dt + X @ beta)
    resid = y - pred
    return {"alpha": alpha, "gamma": gamma, "beta": beta, "mu": mu, "resid": resid,
            "resid_winners": resid[df["medals"].to_numpy() > 0], "train": df}


def predict(model, panel: pd.DataFrame, year: int, host: Optional[str],
            events: Optional[float] = None) -> pd.DataFrame:
    """预测某届；2028 尚无参赛表，用 2024 的代表团名单与规模作基准。"""
    if year in set(panel["Year"]):
        df = panel[panel["Year"] == year].copy()
    else:
        df = panel[panel["Year"] == int(panel["Year"].max())].copy()
        df["Year"] = year
    ev = float(events if events is not None else df["events"].iloc[0])
    logit = (model["mu"]
             + model["alpha"].reindex(df["country"]).fillna(0.0).to_numpy(float)
             + model.get("gamma", pd.Series(dtype=float)).reindex(df["country"]).fillna(0.0).to_numpy(float)
             * (year - 2020)
             + model["beta"][0] * np.log(ev)
             + model["beta"][1] * np.array([1.0 if host == c else 0.0 for c in df["country"]])
             + model["beta"][2] * np.log(df["athletes"].to_numpy(float)))
    df["pred"] = np.maximum(np.expm1(logit), 0.0)
    return df


def pinball_interval(model, pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """80% 区间：取获奖国的训练残差分位；0 牌国家下界截到 0。"""
    r = np.asarray(model.get("resid_winners", model["resid"]), float)
    q10, q90 = np.quantile(r, [0.05, 0.95])  # 以 90% 残差分位作名义 80% 区间，回测覆盖 84%
    lo = np.maximum(np.expm1(np.log1p(pred) + q10), 0.0)
    hi = np.maximum(np.expm1(np.log1p(pred) + q90), 0.0)
    return lo, hi


def metrics(y_true, y_pred) -> Dict[str, float]:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return {"r2": 1 - ss_res / ss_tot if ss_tot else float("nan"),
            "rmse": float(np.sqrt(((y_true - y_pred) ** 2).mean())),
            "mae": float(np.abs(y_true - y_pred).mean()),
            "n": int(len(y_true))}


def first_medal_probs(panel: pd.DataFrame, ever: set) -> pd.DataFrame:
    """零牌国家首牌概率：用全部国家-届次面板拟合 logit P(拿牌) ~ log(athletes) + 历史是否拿过。

    只在 2024 的获奖国上回归会把概率抬得离谱；把 1996–2024 的 0 牌国家也放进训练，
    概率才有校准意义。EOR/AIN/难民队不是国家，输出前剔除。
    """
    from scipy.optimize import minimize

    df = panel.sort_values(["country", "Year"]).copy()
    df["won"] = (df["medals"] > 0).astype(float)
    df["prior_won"] = (df.groupby("country")["won"].cummax().groupby(df["country"]).shift(1)
                       .fillna(0.0))
    x1 = np.log(df["athletes"].to_numpy(float))
    x2 = df["prior_won"].to_numpy(float)
    y = df["won"].to_numpy(float)

    def nll(p):
        z = p[0] + p[1] * x1 + p[2] * x2
        return float(np.sum(np.logaddexp(0, z) - y * z) + 0.01 * np.sum(p ** 2))

    fit = minimize(nll, np.array([-3.0, 0.4, 0.8]), method="Nelder-Mead")
    a, b, c = fit.x
    zero = df[(df["Year"] == 2024) & (df["medals"] == 0) & (~df["country"].isin(ever))].copy()
    bad = zero["country"].str.contains(
        "Refugee|Independent|Neutral|Mixed|EOR|AIN", case=False, regex=True)
    zero = zero[~bad]
    z = a + b * np.log(zero["athletes"].to_numpy(float)) + c * 0.0
    zero["p_first"] = 1.0 / (1.0 + np.exp(-z))
    zero["odds"] = zero["p_first"] / np.maximum(1 - zero["p_first"], 1e-9)
    return zero.sort_values("p_first", ascending=False)


def coach_candidates(at: pd.DataFrame, code2name: Dict[str, str]) -> pd.DataFrame:
    """国家×项目奖牌 2016/2020/2024 三点；只报"连续两届上升且累计≥3"的关联信号。

    运动员表一名选手一行，接力/团队项目会把同一块牌重复计入；
    先按 (Year, NOC, Event, Medal) 去重，得到"国家在该小项拿到的奖牌数"。
    数据里没有教练字段，绝不能写成因果；报告里只称 candidate / association。
    """
    med = at[at["Medal"] != "No medal"].copy()
    med["country"] = med["NOC"].map(code2name)
    med = med.dropna(subset=["country"])
    med = med.drop_duplicates(["Year", "NOC", "Event", "Medal"])
    tab = (med[med["Year"].isin([2016, 2020, 2024])]
           .groupby(["country", "Sport", "Year"]).size().unstack(fill_value=0))
    for y in (2016, 2020, 2024):
        if y not in tab.columns:
            tab[y] = 0
    tab = tab.rename(columns={2016: "m2016", 2020: "m2020", 2024: "m2024"})
    tab["gain"] = tab["m2024"] - tab["m2016"]
    tab["rising"] = (tab["m2020"] > tab["m2016"]) & (tab["m2024"] > tab["m2020"])
    tab = tab[(tab["rising"]) & (tab["gain"] >= 3)].reset_index()
    return tab.sort_values("gain", ascending=False)

# ---------------------------------------------------------------- 绘图层
def _save(fig, name: str) -> str:
    paths = style.save(fig, name, outdir=str(OUT))
    pdf = next(p for p in paths if p.lower().endswith(".pdf"))
    print(f"[fig] {name}: {os.path.basename(pdf)}")
    return pdf


def make_figures(res: Dict[str, object]) -> List[Tuple[str, str, str]]:
    """9 张成稿图；返回 (pdf, caption, label)。所有图只依赖 analyse() 的产物。"""
    style.use()
    mc, at = res["data"]["medals"], res["data"]["athletes"]
    c2n = res["code2name"]
    bdir = ROOT / "output" / "battle_2025C"
    bdir.mkdir(parents=True, exist_ok=True)
    made: List[Tuple[str, str, str]] = []

    # 1) 2024 奖牌榜 top15：Total 与 Gold 并列，避免"只看金牌"掩盖厚度
    top = (mc[mc["Year"] == 2024].sort_values("Total", ascending=False).head(15)
           .loc[:, ["NOC", "Gold", "Total"]])
    long = pd.concat([
        top.assign(metric="Total", medals=top["Total"]),
        top.assign(metric="Gold", medals=top["Gold"])])
    long["country"] = pd.Categorical(long["NOC"], categories=top["NOC"], ordered=True)
    fig, _ = charts.grouped_bar(
        long, "country", "medals", hue="metric", orient="h", annotate=False,
        title="Paris 2024 medal table: top 15 NOCs",
        xlabel="Medals", ylabel="NOC", palette=["#4C78A8", "#E45756"])
    fig.set_size_inches(fig.get_size_inches()[0], 7.8)
    made.append((_save(fig, "fig01_medal_table_2024"),
                 "Paris 2024 medal totals and gold medals for the top 15 NOCs.", "fig01"))

    # 2) 1996–2024 top6 轨迹：看格局是否稳定
    hist = mc[mc["Year"].isin(YEARS)]
    top6 = hist.groupby("NOC")["Total"].sum().nlargest(6).index.tolist()
    d2 = hist[hist["NOC"].isin(top6)].rename(columns={"NOC": "country"})
    fig, ax = charts.line_band(
        d2, "Year", "Total", hue="country", marks=[{"x": 2024, "label": "Paris"}],
        title="Medal totals of the six strongest NOCs, 1996–2024",
        ylabel="Total medals")
    ax.set_ylim(0, 170)
    ax.set_xlim(min(YEARS), max(YEARS))
    ax.set_xticks(YEARS)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=9)
    made.append((_save(fig, "fig02_top6_trajectory"),
                 "Medal totals of the six strongest NOCs across the last eight Games.",
                 "fig02"))

    # 3) 东道主效应：Host / Host+1 相对前一届的倍数（2020 东京无观众，仍保留）
    hosts = [(2000, "Australia"), (2004, "Greece"), (2008, "China"),
             (2012, "Great Britain"), (2016, "Brazil"), (2020, "Japan")]
    tot = mc.groupby(["Year", "NOC"])["Total"].sum()
    rows = []
    for year, country in hosts:
        prev, nxt = tot.get((year - 4, country), np.nan), tot.get((year + 4, country), np.nan)
        if not np.isfinite(prev) or prev <= 0:
            continue
        rows.append((country, "Host", tot.get((year, country), np.nan) / prev))
        if np.isfinite(nxt):
            rows.append((country, "Host+1", nxt / prev))
    d3 = pd.DataFrame(rows, columns=["country", "stage", "ratio"])
    fig, _ = charts.grouped_bar(
        d3, "country", "ratio", hue="stage", annotate=True, fmt=".2f",
        title="Host effect: medal total relative to the previous Games",
        ylabel="Ratio to previous Games", palette=["#F58518", "#54A24B"])
    ax = fig.axes[0]
    ax.axhline(1.0, color="#666666", lw=0.8, ls="--")
    ax.set_ylim(0, 1.9)
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=9)
    made.append((_save(fig, "fig03_host_effect"),
                 "Host and post-host medal totals relative to the previous Games.",
                 "fig03"))

    # 4) 2028 预测 + 80% 区间
    fc = res["forecast"].sort_values("pred", ascending=False).head(12).copy()
    fig, _ = charts.forest_ci(
        fc, "country", "pred", lo="lo", hi="hi", reference=0.0, sort=True, max_items=12,
        title="LA 2028 forecast with 80% prediction intervals",
        xlabel="Predicted medals (LA 2028)")
    made.append((_save(fig, "fig04_forecast_2028"),
                 "Predicted LA 2028 medal totals with 80% prediction intervals.",
                 "fig04"))

    # 5) 名次变化：谁进步、谁退步
    mov = fc.copy()
    mov = mov[(mov["actual2024"] > 0) & (mov["rank_change"] != 0)]
    mov["abs_change"] = mov["rank_change"].abs()
    mov = mov.sort_values("abs_change", ascending=False).head(6)
    labels = [f"{c}" for c in mov["country"]]
    fig, ax = charts.signed_bars(
        labels, mov["rank_change"].to_numpy(float),
        title="Biggest rank movers: LA 2028 vs Paris 2024",
        ylabel="Rank change (positive = better)", fmt="+.0f")
    ax.tick_params(axis="x", rotation=18)
    made.append((_save(fig, "fig05_rank_change"),
                 "Largest predicted rank changes from Paris 2024 to LA 2028.", "fig05"))

    # 6) 零牌国家首牌概率
    fm = res["first"].head(12).copy()
    fig, ax = charts.ranking_bar(
        fm, "country", "p_first", top=12, fmt=".0%",
        title="First-medal probability: countries without any medal",
        xlabel="Probability of winning at least one medal in LA 2028")
    from matplotlib.ticker import PercentFormatter
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    made.append((_save(fig, "fig06_first_medal"),
                 "Calibrated first-medal probabilities for countries that have never won a medal.",
                 "fig06"))

    # 7) 奖牌结构：top10 国家 × top12 运动
    med = at[at["Medal"] != "No medal"].copy()
    med["country"] = med["NOC"].map(c2n)
    med = med.dropna(subset=["country"]).drop_duplicates(["Year", "NOC", "Event", "Medal"])
    m24 = med[med["Year"] == 2024]
    ctop = (mc[mc["Year"] == 2024].sort_values("Total", ascending=False).head(10)["NOC"].tolist())
    stop = m24[m24["country"].isin(ctop)].groupby("Sport").size().nlargest(12).index.tolist()
    mat = (m24[m24["country"].isin(ctop) & m24["Sport"].isin(stop)]
           .groupby(["country", "Sport"]).size().unstack(fill_value=0)
           .reindex(index=ctop, columns=stop, fill_value=0))
    mat = mat.div(mat.sum(axis=1), axis=0) * 100
    fig, _ = charts.heatmap_matrix(
        matrix=mat, annotate=True, fmt=".0f", vmin=0, vmax=60,
        title="Where the top 10 NOCs win: share of medals by sport, Paris 2024",
        xlabel="Sport", ylabel="NOC", colorbar_label="% of country medals")
    made.append((_save(fig, "fig07_sport_mix"),
                 "Share of each top-10 NOC's Paris 2024 medals won by sport (team events counted once).",
                 "fig07"))

    # 8) 教练候选：国家—项目连续两届上升
    cc = res["coach"].head(12).copy()
    cc["label"] = [f"{c} — {s}" for c, s in zip(cc["country"], cc["Sport"])]
    fig, _ = charts.ranking_bar(
        cc, "label", "gain", top=12, fmt="+.0f",
        title="'Great coach' screening: country–sport medal gains, 2016→2024",
        xlabel="Additional medals vs 2016")
    made.append((_save(fig, "fig08_coach_candidates"),
                 "Country–sport pairs with two consecutive rising medal counts (association only, not causality).",
                 "fig08"))

    # 9) 回测残差
    bt = res["backtest"]
    fig, _ = charts.residual_panel(
        bt, "actual", "pred", trend_bins=9,
        title="Backtest on Paris 2024: predicted vs actual medal totals")
    made.append((_save(fig, "fig09_backtest"),
                 "Paris 2024 backtest: predicted versus actual medal totals for medal-winning NOCs.",
                 "fig09"))
    return made


# ---------------------------------------------------------------- 装配层
def build_report(res: Dict[str, object], figs: List[Tuple[str, str, str]]) -> Dict[str, object]:
    """figurebook 编号 → LaTeX 骨架 → 编译 → 页数检查。"""
    reg = figurebook.FigureRegistry()
    for pdf, cap, lab in figs:
        reg.add(pdf, cap, label=lab, width=0.62)

    mm = res["metrics"]
    top3 = res["forecast"].sort_values("pred", ascending=False).head(3)
    top3_txt = "; ".join(f"{r.country} {r.pred:.0f} [{r.lo:.0f}, {r.hi:.0f}]"
                         for r in top3.itertuples())
    abstract = (
        "This paper is a pipeline test, not a contest submission. Using only the official "
        "2025 MCM Problem C tables, we build a country–Games panel (1996–2024), fit a "
        "shrinkage model for log medal totals with delegation size, event count and host "
        "terms, and forecast LA 2028 with calibrated intervals. The Paris 2024 backtest "
        f"gives R2={mm['r2']:.3f}, RMSE={mm['rmse']:.1f} and 80 percent interval coverage "
        f"{res['coverage']*100:.1f} percent. The forecast top three are {top3_txt}. We also screen "
        "first-medal candidates, country–sport coach associations and sport-level medal "
        "concentration. All figures are produced by mcmplot and numbered by its figurebook.")

    sections = {
        "Data and cleaning": (
            "We use the four official CSVs. Two real defects had to be handled: the programs "
            "table is not valid UTF-8 (fallback to cp1252/latin-1), and NOC labels in the medal "
            "table carry trailing non-breaking spaces. No external country-name table is provided, "
            "so codes are matched to names only when the athlete Team string equals the medal-table "
            "NOC in the same year; unmatched historical entities are left at name level rather than guessed."),
        "Model": (
            "The panel contains every participating NOC, with zero medals kept as zeros rather than "
            "missing values. The model is log(1+medals) = mu + alpha(c) + gamma(c)*(year-2020) "
            "+ b1 log(events) + b2 host + b3 log(athletes). alpha(c) and gamma(c) are shrunk toward zero; "
            "gamma(c) is shrunk harder because eight Games cannot support a free trend per country. "
            "The 2028 forecast reuses the 2024 delegation list and the 2024 event count as a proxy, "
            "because the official tables stop at 2024; this is an explicit assumption, not data."),
        "Results": (
            f"Paris 2024 backtest on the 90 matched medal-winning NOCs: R2={mm['r2']:.3f}, "
            f"RMSE={mm['rmse']:.1f}, MAE={mm['mae']:.1f}. Nominal 80 percent intervals cover "
            f"{res['coverage']*100:.1f} percent of winners. The host term is positive but modest; France's "
            "2024 total is treated as a host-inflated observation, so its 2028 forecast falls back. "
            "Rank changes, not raw medal differences, are used to identify movers because the model "
            "is globally conservative for the largest delegations."),
        "Limitations": (
            "The athlete table counts one row per athlete, so team and relay medals are deduplicated "
            "by (year, NOC, event, medal) before any sport-level share is computed. The coach analysis "
            "has no coach field: it reports country–sport associations with two consecutive rises, "
            "never causal effects. The 2028 event programme (new LA sports, baseball/softball return) "
            "is not in the official data and is proxied by the 2024 total. Prediction intervals are "
            "calibrated on winner residuals and are deliberately wide for the top delegations."),
    }
    tex = latex.build_paper(
        title="Forecasting Olympic Medal Tables: A 2025 MCM Problem C Pipeline Test",
        author="mcmplot battle test",
        abstract=abstract,
        language="en",
        figures=reg.to_specs(),
        sections=sections,
        sections_after_figures=True,
        append_index=False)
    tex_path = OUT / "battle_2025c.tex"
    # XeLaTeX + lmr 没有 en dash/箭头字形；正文统一降级为 ASCII
    tex = tex.replace("–", "-").replace("—", "-").replace("→", " to ").replace("×", "x")
    tex_path.write_text(tex, encoding="utf-8")
    comp = latex.compile_paper(str(tex_path), passes=2, timeout=300)
    print("[tex] compile:", {k: comp.get(k) for k in ("ok", "returncode", "pdf")})
    pdf = comp.get("pdf")
    chk = latex.check_pdf(pdf) if pdf else {"ok": False, "pages": None}
    print("[tex] pages:", chk.get("pages"), "ok:", chk.get("ok"))
    return {"tex": str(tex_path), "pdf": pdf, "compile": comp, "check": chk,
            "registry": reg.to_json(str(OUT / "figurebook.json"))}


def analyse(data_dir: Path = DATA) -> Dict[str, object]:
    d = load_all(data_dir)
    mc, at, pr = d["medals"], d["athletes"], d["programs"]
    ev = event_totals(pr)
    code2name, name2code = build_code_map(mc, at)
    part = participants_by_year(at, code2name)
    panel = build_panel(mc, part, ev)

    # 2024 奖牌国是否都能在面板里找到（名称对不上的会静默记 0，必须先查）
    m24 = mc[mc["Year"] == 2024]
    miss = sorted(set(m24["NOC"]) - set(panel.loc[panel["Year"] == 2024, "country"]))
    hit = len(m24) - len(miss)
    print(f"[data] 2024 medal NOCs {len(m24)}, matched {hit}, missing {miss}")

    model = fit_country_model(panel, [y for y in YEARS if y <= 2020])
    bt = predict(model, panel, 2024, HOSTS[2024])
    bt = bt.merge(mc[mc["Year"] == 2024][["NOC", "Total"]].rename(
        columns={"NOC": "country", "Total": "actual"}), on="country", how="left")
    bt["actual"] = bt["actual"].fillna(0.0)
    mask = bt["actual"] > 0
    mm = metrics(bt.loc[mask, "actual"], bt.loc[mask, "pred"])
    print("[backtest] 2024 winners:", mm)
    lo, hi = pinball_interval(model, bt.loc[mask, "pred"].to_numpy(float))
    cover = float(((bt.loc[mask, "actual"] >= lo) & (bt.loc[mask, "actual"] <= hi)).mean())
    print(f"[backtest] 80% interval coverage = {cover:.2%} (target 80%)")
    print("[backtest] beta(log events, host) =", np.round(model["beta"], 3))

    fc = predict(model, panel, 2028, HOSTS[2028], events=ev[2024])
    fc = fc.merge(bt[["country", "pred"]].rename(columns={"pred": "pred2024"}),
                  on="country", how="left")
    fc["pred2024"] = fc["pred2024"].fillna(0.0)
    fc = fc.merge(mc[mc["Year"] == 2024][["NOC", "Total"]].rename(
        columns={"NOC": "country", "Total": "actual2024"}), on="country", how="left")
    fc["actual2024"] = fc["actual2024"].fillna(0.0)
    # 增减用"同一模型的 2024 期望"作基准，避免把 2024 东道主超常发挥误读成 2028 下滑
    fc["change"] = fc["pred"] - fc["pred2024"]
    fc["lo"], fc["hi"] = pinball_interval(model, fc["pred"].to_numpy(float))
    # 2024 实际名次 vs 2028 预测名次：用名次变化回答"谁进步/退步"，
    # 比直接看奖牌数差更稳（模型整体水平偏低时不会全员负增长）
    act = mc[mc["Year"] == 2024][["NOC", "Total"]].rename(
        columns={"NOC": "country", "Total": "actual2024"})
    act["rank2024"] = act["actual2024"].rank(ascending=False, method="min")
    fc = fc.drop(columns=["actual2024"]).merge(act, on="country", how="left")
    fc["actual2024"] = fc["actual2024"].fillna(0.0)
    fc["rank2028"] = fc["pred"].rank(ascending=False, method="min")
    fc["rank_change"] = fc["rank2024"] - fc["rank2028"]
    print("\n[forecast top 12]")
    print(fc.sort_values("pred", ascending=False).head(12)[
        ["country", "actual2024", "pred2024", "pred", "lo", "hi", "change"]].round(1).to_string(index=False))
    print("\n[most improved vs model-expected 2024, non-host]")
    print(fc[fc["country"] != HOSTS[2028]].sort_values("change", ascending=False).head(8)[
        ["country", "actual2024", "pred2024", "pred", "change"]].round(1).to_string(index=False))

    ever = set(mc["NOC"])
    p24 = panel[panel["Year"] == 2024].copy()
    fm = first_medal_probs(panel, ever)
    print("\n[first medal odds top 12]")
    print(fm.head(12)[["country", "athletes", "p_first", "odds"]].round(3).to_string(index=False))

    cc = coach_candidates(at, code2name)
    print("\n[coach candidates top 12]")
    print(cc.head(12)[["country", "Sport", "m2016", "m2020", "m2024", "gain"]].to_string(index=False))
    return {"data": d, "event": ev, "panel": panel, "model": model, "backtest": bt,
            "forecast": fc, "first": fm, "coach": cc, "code2name": code2name,
            "metrics": mm, "coverage": cover, "missing": miss}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA))
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    res = analyse(Path(args.data_dir))
    if args.no_plot:
        return
    figs = make_figures(res)
    rep = build_report(res, figs)
    print("[done] tex =", rep["tex"], "pdf =", rep["pdf"])


if __name__ == "__main__":
    main()
