#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2024 ICM Problem D —— 五大湖水系水量平衡 + 多目标控制 可运行骨架

设计目标
--------
1. 机理层：五湖（Superior / Michigan-Huron / St.Clair / Erie / Ontario）
   节点-边水量平衡网络，含 Soo Compensating Works 与 Moses-Saunders 两处控制设施。
2. 评价层：五类利益相关者满意度函数（题面点名）。
3. 控制层：Plan 2014 阈值规则（基线） vs 滚动时域优化 MPC（候选方法）。
4. 验证层：2017 回测、两坝出流敏感性、环境情景敏感性。
5. 出图层：调用 mcmplot 出矢量图（水位回测、满意度对比、敏感性扫描）。

运行
----
    python examples/great_lakes/great_lakes_model.py --demo   # 合成数据跑通全流程（无需附件）
    python examples/great_lakes/great_lakes_model.py --data <xlsx路径>   # 用官方 11 表附件替换
    python examples/great_lakes/great_lakes_model.py --demo --no-plot    # 只跑数值，不出图

产物默认写 `output/great_lakes/`（不覆盖 `examples/` 源码目录）。

数据口径
--------
官方附件 2024_Problem_D_Great_Lakes.xlsx 含 11 张表（水位/流量，月尺度）。
本骨架把它们统一转换为「净区间入流」forcing：
    net_inflow_i(t) = R_i(t) + A_i * (P_i(t) - E_i(t))     [m^3/s]
即支流/径流与湖面降水蒸发的合并项。这样机理方程只剩出流项待标定，
与建模骨架.md 第 3.1 节完全等价；论文中需显式声明此合并假设。
圣劳伦斯河表为「每月第一天」数据，对齐方式见 load_workbook() 的注释。

注意：本骨架的数值参数是**示意性标定**（量级正确，非官方率定值），
拿到真实数据后必须重新标定 rating curve 与库容曲线。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# 收编为示例后从 examples/great_lakes/ 直接运行，也要能 import 到库本体：
# 不设 PYTHONPATH 时把仓库根加入搜索路径（与其余示例脚本的处理一致）。
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# =====================================================================
# 1. 配置与网络拓扑
# =====================================================================

LAKES = ["Superior", "MichiganHuron", "StClair", "Erie", "Ontario"]
N_LAKE = len(LAKES)


@dataclass(frozen=True)
class Lake:
    """单个湖泊（或合并水体）的水文参数。"""
    name: str
    area: float          # 水面面积 A, m^2（库容曲线斜率 dS/dH）
    h_ref: float         # 名义水位 H_ref, m（相对基准，用于线性化）
    target_lo: float     # 沿岸业主适宜水位下界, m
    target_hi: float     # 沿岸业主适宜水位上界, m


@dataclass(frozen=True)
class Edge:
    """连接河段的 rating curve: Q = clip(Q0 + k*((Hi-Href_i)-(Hj-Href_j)), 0, Qmax)。"""
    name: str
    src: int             # 上游湖索引
    dst: int             # 下游湖索引
    q0: float            # 名义出流, m^3/s
    k: float             # 出流对水位差的斜率, (m^3/s)/m
    qmax: float          # 物理上限, m^3/s
    controllable: bool = False   # True = 该河段出流为控制量（Soo / Moses-Saunders）


@dataclass
class ModelConfig:
    lakes: List[Lake]
    edges: List[Edge]
    dt_sub: int = 86400          # 子步长, s（日步；月内均匀子步）
    substeps: int = 30           # 每月子步数
    mpc_horizon: int = 3         # MPC 预测时域（月）
    w_stake: Optional[Dict[str, float]] = None   # 五类群体权重，None=等权

    def __post_init__(self):
        if self.w_stake is None:
            self.w_stake = {k: 0.2 for k in STAKEHOLDERS}


# 五类利益相关者（题面点名）
STAKEHOLDERS = ["shipping", "montreal_port", "environment", "shoreline", "recreation"]


def build_network() -> ModelConfig:
    """构造五大湖网络 + 示意性率定参数。

    面积取公开量级；h_ref 为示意基准高程（**不是恒定水位**）。
    q0 取多年平均出流量级；k 取「水位差 1 m 引起出流变化」的量级。
    这些参数仅保证 demo 数值稳定、量级合理，正式建模须用真实数据回归。
    """
    lakes = [
        Lake("Superior",      8.21e10, 183.0, 182.7, 183.3),
        Lake("MichiganHuron", 1.176e11, 176.0, 175.7, 176.3),
        Lake("StClair",       1.25e9,  175.0, 174.7, 175.3),
        Lake("Erie",          2.57e10, 173.5, 173.2, 173.8),
        Lake("Ontario",       1.896e10, 75.0,  74.7,  75.4),
    ]
    edges = [
        Edge("Soo",            0, 1, 2100,  3000, 5000,  controllable=True),
        Edge("StClairRiver",   1, 2, 5200,  6000, 9000),
        Edge("DetroitRiver",   2, 3, 5400,  2000, 9000),
        Edge("NiagaraRiver",   3, 4, 5700,  8000, 11000),
        Edge("MosesSaunders",  4, 4, 7000,  4000, 12000, controllable=True),
    ]
    return ModelConfig(lakes=lakes, edges=edges)


def equilibrium_inflow(cfg: ModelConfig) -> np.ndarray:
    """名义平衡净入流：使系统在 h_ref 处 dS/dt = 0。

    dS_i/dt = inflow_i - outflow_i + net_i = 0
    => net_i = sum(out q0) - sum(in q0)，即「该湖需要从外部补给的量」。
    """
    net = np.zeros(N_LAKE)
    for e in cfg.edges:
        net[e.src] += e.q0      # 出流需外部补给
        # Moses-Saunders 的 dst=src=4 表示流出系统到大西洋，不回到任何湖
        if e.dst != e.src:
            net[e.dst] -= e.q0  # 入流抵消外部补给需求
    return net


# =====================================================================
# 2. 数据层：官方 Excel 读取 + 合成数据
# =====================================================================

def load_workbook(path: str, cfg: Optional[ModelConfig] = None) -> pd.DataFrame:
    """读取官方 11 表附件并转换为净入流 forcing。

    列名契约（可按实际附件调整）：
        水位表：Date | Level(m)
        流量表：Date | Flow(m3/s)
    对齐说明：圣劳伦斯河表为每月第一天，其余为月平均。本函数统一取
    每月 1 日作为时间戳，并在论文中说明「月尺度对齐」假设；若要做
    日尺度精细回测，需按原始时间戳重新重采样。

    返回的 DataFrame：index=月份，columns=LAKES，值=净入流 m^3/s。
    """
    cfg = cfg or build_network()
    xls = pd.ExcelFile(path)
    # 自动识别包含的湖名（表名可能带空格/大小写差异）
    sheets = {s.lower().replace(" ", ""): s for s in xls.sheet_names}
    levels, flows = {}, {}

    for key, sheet in sheets.items():
        df = pd.read_excel(xls, sheet_name=sheet)
        date_col = next((c for c in df.columns if "date" in str(c).lower()), df.columns[0])
        val_col = next((c for c in df.columns if c != date_col), df.columns[-1])
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).set_index(date_col)
        series = pd.to_numeric(df[val_col], errors="coerce").dropna()
        series.index = series.index.to_period("M")
        if any(l.lower() in key for l in ["superior", "michigan", "huron"]):
            if "michigan" in key or "huron" in key:
                levels["MichiganHuron"] = series
            elif "superior" in key:
                levels["Superior"] = series
        elif "erie" in key:
            levels["Erie"] = series
        elif "ontario" in key:
            levels["Ontario"] = series
        elif "stclair" in key:
            levels["StClair"] = series
        elif "stlawrence" in key or "cornwall" in key:
            flows["StLawrence"] = series
        elif "ottawa" in key:
            flows["Ottawa"] = series

    # 缺少的水位表用名义值补齐（仅保证可运行；真实分析须逐表核对）
    idx = None
    for s in list(levels.values()) + list(flows.values()):
        idx = s.index if idx is None else idx.union(s.index)
    if idx is None:
        raise ValueError("未在 Excel 中识别出任何水位/流量表，请检查列名契约。")
    net = equilibrium_inflow(cfg)
    forcing = pd.DataFrame({l: np.full(len(idx), max(net[i], 0.0)) for i, l in enumerate(LAKES)},
                           index=idx)
    # 用实测水位反推净入流（dS/dt + 出流），需要完整 11 表时启用
    # 此处保留接口：若有完整水位序列，可用 inverse_balance() 还原
    return forcing.sort_index()


def synthetic_forcing(start: str = "2016-01", months: int = 36,
                      seed: int = 2024) -> pd.DataFrame:
    """生成结构相同的合成净入流（demo 用）。含季节循环 + 年际波动。"""
    rng = np.random.default_rng(seed)
    cfg = build_network()
    base = equilibrium_inflow(cfg)  # 需外部补给量
    idx = pd.period_range(start=start, periods=months, freq="M")
    data = {}
    for i, lake in enumerate(LAKES):
        seasonal = 0.12 * base[i] * np.sin(2 * np.pi * (np.arange(months) - 2) / 12)
        interann = 0.08 * base[i] * rng.standard_normal(months)
        spike = np.zeros(months)
        # 2017 年（索引 12–23）植入一次高水位事件，供回测检验
        if start == "2016-01" and months >= 24:
            spike[14:18] = 0.22 * base[i]
        data[lake] = base[i] + seasonal + interann + spike
    return pd.DataFrame(data, index=idx)


# =====================================================================
# 3. 机理层：出流关系 + 水量平衡积分
# =====================================================================

def edge_flows(H: np.ndarray, cfg: ModelConfig,
               u_soo: float = 0.0, u_mos: Optional[float] = None) -> np.ndarray:
    """计算各河段出流, m^3/s。

    u_soo: Soo 闸门附加调节量（叠加在 rating curve 上）
    u_mos: Moses-Saunders 出流设定值；None 时按 rating curve 计算
    """
    q = np.zeros(len(cfg.edges))
    for j, e in enumerate(cfg.edges):
        dH = (H[e.src] - cfg.lakes[e.src].h_ref) - (H[e.dst] - cfg.lakes[e.dst].h_ref)
        val = e.q0 + e.k * dH
        if e.name == "Soo":
            val += u_soo
        if e.name == "MosesSaunders" and u_mos is not None:
            val = u_mos
        q[j] = float(np.clip(val, 0.0, e.qmax))
    return q


def simulate(forcing: pd.DataFrame, cfg: ModelConfig,
             policy: str = "plan2014",
             control_bias: Tuple[float, float] = (0.0, 0.0)
             ) -> Dict[str, pd.DataFrame]:
    """月尺度滚动积分，返回水位、出流、控制量历史。

    policy: "plan2014" | "mpc" | "openloop"
    control_bias: (u_soo 偏置, u_mos 偏置), m^3/s；用于敏感性分析，
                  直接叠加在控制决策上，模拟「闸门设定偏差」。
    积分用后向欧拉显式子步（日步），保证小水体（St.Clair）数值稳定。
    """
    months = len(forcing)
    H = np.array([l.h_ref for l in cfg.lakes], dtype=float)
    hist_H, hist_Q, hist_U = [], [], []

    for m in range(months):
        inflow = forcing.iloc[m].to_numpy(dtype=float)
        if policy == "mpc":
            u_soo, u_mos = mpc_action(m, H, cfg, forcing)
        elif policy == "plan2014":
            u_soo, u_mos = plan2014_rule(m, H, cfg)
        else:  # openloop：无主动控制，出流按自然 rating curve
            u_soo, u_mos = 0.0, None

        u_soo += control_bias[0]
        if u_mos is not None:
            u_mos += control_bias[1]

        q_sum = np.zeros(N_LAKE)
        for _ in range(cfg.substeps):
            q = edge_flows(H, cfg, u_soo, u_mos)
            dS = np.zeros(N_LAKE)
            for j, e in enumerate(cfg.edges):
                dS[e.src] -= q[j] * cfg.dt_sub
                if e.dst != e.src:
                    dS[e.dst] += q[j] * cfg.dt_sub
            dS += inflow * cfg.dt_sub  # 月净入流作为子步的瞬时流量（m^3/s）
            H = H + dS / np.array([l.area for l in cfg.lakes])
            q_sum += q

        hist_H.append(H.copy())
        hist_Q.append(q_sum / cfg.substeps)
        hist_U.append((u_soo, u_mos if u_mos is not None else cfg.edges[-1].q0))

    idx = forcing.index
    return {
        "level": pd.DataFrame(hist_H, index=idx, columns=LAKES),
        "flow": pd.DataFrame(hist_Q, index=idx, columns=[e.name for e in cfg.edges]),
        "control": pd.DataFrame(hist_U, index=idx, columns=["u_soo", "u_mos"]),
    }


# =====================================================================
# 4. 评价层：利益相关者满意度
# =====================================================================

def band(x: float, lo: float, hi: float, tol: float) -> float:
    """区间满意度：区间内=1，区间外线性衰减到 0。"""
    if lo <= x <= hi:
        return 1.0
    d = (lo - x) if x < lo else (x - hi)
    return float(max(0.0, 1.0 - d / tol))


def evaluate(hist: Dict[str, pd.DataFrame], cfg: ModelConfig) -> Dict[str, float]:
    """按整年水位/出流序列计算五类群体满意度（0–1）。"""
    lv, fl = hist["level"], hist["flow"]
    ont = lv["Ontario"].to_numpy()
    sup = lv["Superior"].to_numpy()
    mos = fl["MosesSaunders"].to_numpy()
    ref_ont = cfg.lakes[4].h_ref
    ref_sup = cfg.lakes[0].h_ref

    s = {}
    # 航运：圣劳伦斯出流充足 + 安大略水位不低于通航下限
    s["shipping"] = float(np.mean([band(mos.mean(), 6500, 9500, 3000),
                                   band(ont.mean() - ref_ont, -0.25, 0.55, 0.4)]))
    # 蒙特利尔港：出流不宜过大 + 水位稳定（低波动）
    s["montreal_port"] = float(np.mean([band(mos.mean(), 5000, 8000, 2500),
                                        band(float(np.std(mos)), 0, 900, 900)]))
    # 环保：安大略保留季节振幅（反对 Plan 2014 的近乎恒定）
    amp = float(np.ptp(ont))  # 年内极差
    s["environment"] = band(amp, 0.25, 0.7, 0.35)
    # 沿岸业主：水位居中且稳定（钟形）
    s["shoreline"] = float(np.mean(np.exp(-((ont - ref_ont) / 0.45) ** 2)))
    # 休闲船 / 水电：苏必利尔蓄水偏高且稳定
    s["recreation"] = float(np.mean([band(sup.mean() - ref_sup, 0.0, 0.5, 0.5),
                                     band(float(np.std(sup)), 0, 0.25, 0.25)]))
    total = sum(cfg.w_stake[k] * s[k] for k in STAKEHOLDERS)
    s["total"] = float(total)
    return s


# =====================================================================
# 5. 控制层：Plan 2014 基线 + MPC
# =====================================================================

def plan2014_rule(m: int, H: np.ndarray, cfg: ModelConfig) -> Tuple[float, Optional[float]]:
    """复现 Plan 2014 的简化阈值规则：按季节目标水位调 Moses-Saunders 出流。"""
    month = m % 12
    target = 75.0 + 0.28 * np.sin(2 * np.pi * (month - 3) / 12)  # 季节目标
    dev = H[4] - target
    u_mos = float(np.clip(7000 + 9000 * dev, 3000, 11000))
    return 0.0, u_mos


def _predict_step(H: np.ndarray, cfg: ModelConfig, inflow: np.ndarray,
                  u_soo: float, u_mos: float) -> np.ndarray:
    """MPC 内部的一步粗预测（单日步，用于快速滚动优化）。"""
    q = edge_flows(H, cfg, u_soo, u_mos)
    dS = np.zeros(N_LAKE)
    for j, e in enumerate(cfg.edges):
        dS[e.src] -= q[j] * cfg.dt_sub
        if e.dst != e.src:
            dS[e.dst] += q[j] * cfg.dt_sub
    dS += inflow * cfg.dt_sub
    return H + dS / np.array([l.area for l in cfg.lakes])


def mpc_action(m: int, H: np.ndarray, cfg: ModelConfig, forcing: pd.DataFrame) -> Tuple[float, float]:
    """滚动时域优化：求未来 Hp 月的两坝控制，只执行第一步。"""
    hp = cfg.mpc_horizon
    n = len(forcing)
    infs = [forcing.iloc[min(m + k, n - 1)].to_numpy(dtype=float) for k in range(hp)]
    ref_ont, ref_sup = cfg.lakes[4].h_ref, cfg.lakes[0].h_ref

    # 参数化：x ∈ [-1,1]^2Hp 表示相对「Plan 2014 反馈规则」的小幅微调
    #   u_soo = 300 * x
    #   u_mos = plan2014_rule(当前预测水位) + 600 * x
    # 以反馈规则为基线（而非开环季节曲线），避免扰动下误差累积/振荡。
    def objective(x: np.ndarray) -> float:
        h = H.copy()
        score = 0.0
        prev_u = None
        for k in range(hp):
            base_u = plan2014_rule(m + k, h, cfg)[1] or 7000.0
            u_soo = 300.0 * x[2 * k]
            u_mos = float(np.clip(base_u + 600.0 * x[2 * k + 1], 3000, 11000))
            for _ in range(cfg.substeps):
                h = _predict_step(h, cfg, infs[k], u_soo, u_mos)
            # 运行目标：水位贴近目标区间 + 控制平滑
            season = (m + k) % 12
            ont_tar = 0.28 * np.sin(2 * np.pi * (season - 3) / 12)
            score -= ((h[4] - ref_ont - ont_tar) / 0.35) ** 2
            score -= 0.3 * ((h[0] - ref_sup - 0.15) / 0.40) ** 2
            if prev_u is not None:
                score -= 0.60 * ((u_mos - prev_u) / 1000.0) ** 2
            prev_u = u_mos
        score -= 0.8 * float(np.sum(x ** 2))  # 抑制大幅微调
        return score

    # 零微调作为热启动（即 Plan 2014 规则本身）
    x0 = np.zeros(2 * hp)
    bounds = [(-1.0, 1.0)] * (2 * hp)
    res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 60, "ftol": 1e-10})
    base_u = plan2014_rule(m, H, cfg)[1] or 7000.0
    return (300.0 * float(res.x[0]),
            float(np.clip(base_u + 600.0 * float(res.x[1]), 3000, 11000)))


# =====================================================================
# 6. 验证层：2017 回测 + 敏感性
# =====================================================================

def backtest(forcing: pd.DataFrame, cfg: ModelConfig) -> Dict[str, dict]:
    """2017 回测：比较 Plan 2014 与 MPC 的满意度。"""
    base = evaluate(simulate(forcing, cfg, "plan2014"), cfg)
    mpc = evaluate(simulate(forcing, cfg, "mpc"), cfg)
    return {"plan2014": base, "mpc": mpc}


def sensitivity(forcing: pd.DataFrame, cfg: ModelConfig) -> pd.DataFrame:
    """两坝出流与降水扰动的总满意度响应（对应官方任务 3–4）。"""
    rows = []
    for factor in [0.8, 0.9, 1.0, 1.1, 1.2]:
        # 环境情景：净入流整体缩放（近似降水/径流变化）
        f_env = forcing * factor
        rows.append({"scenario": "precip", "factor": factor,
                     "score": evaluate(simulate(f_env, cfg, "mpc"), cfg)["total"]})
        # 控制敏感性：Moses-Saunders 出流设定值偏差（±10%/±20% 相对 7000）
        bias = 7000.0 * (factor - 1.0)
        rows.append({"scenario": "moses_outflow", "factor": factor,
                     "score": evaluate(simulate(forcing, cfg, "mpc",
                                                control_bias=(0.0, bias)), cfg)["total"]})
    return pd.DataFrame(rows)


# =====================================================================
# 7. 出图层：mcmplot 矢量图
# =====================================================================

def make_figures(results: dict, cfg: ModelConfig, outdir: str) -> List[str]:
    """用 mcmplot 输出论文级矢量图（PDF + 600dpi PNG）。"""
    os.makedirs(outdir, exist_ok=True)
    try:
        from mcmplot import charts, style
    except ImportError:
        print("  [warn] mcmplot 未安装，跳过出图（数值结果仍已保存）")
        return []
    style.use("mcm")
    paths = []

    # 图1：2017 回测水位对比（MPC vs Plan2014）
    lv_b, lv_m = results["hist_plan"]["level"], results["hist_mpc"]["level"]
    df = pd.DataFrame({
        "Month": list(lv_b.index.astype(str)) * 2,
        "Policy": ["Plan2014"] * len(lv_b) + ["MPC"] * len(lv_b),
        "Level": list(lv_b["Ontario"]) + list(lv_m["Ontario"]),
    })
    fig, ax = charts.line_band(df, "Month", "Level", hue="Policy",
                               title="Lake Ontario level: Plan 2014 vs MPC")
    # 不加内嵌图题：图题统一由 LaTeX 的 \caption 管理，避免双重编号
    paths += style.save(fig, "fig01_backtest", outdir=outdir)

    # 图2：五类群体满意度对比
    sc = results["backtest"]
    sdf = pd.DataFrame({
        "Stakeholder": STAKEHOLDERS,
        "Plan2014": [sc["plan2014"][k] for k in STAKEHOLDERS],
        "MPC": [sc["mpc"][k] for k in STAKEHOLDERS],
    }).melt(id_vars="Stakeholder", var_name="Policy", value_name="Score")
    fig, ax = charts.grouped_bar(sdf, "Stakeholder", "Score", hue="Policy",
                                 title="Stakeholder satisfaction", ylabel="Score (0-1)")
    # 满意度上限就是 1.0，图例默认"best"会压在最右侧柱子上（审查器 61% 重叠）。
    # 顶部留 18% 空白，图例落在空白区，标题仍在图例下方居中。
    ax.set_ylim(0, 1.18)
    if ax.get_legend() is not None:
        leg = ax.get_legend()
        leg.set_loc("upper right")
        leg.set_bbox_to_anchor(None)
        leg.set_frame_on(False)
    paths += style.save(fig, "fig02_satisfaction", outdir=outdir)

    # 图3：敏感性扫描
    sens = results["sensitivity"]
    s2 = sens.rename(columns={"factor": "Perturbation", "score": "Score", "scenario": "Metric"})
    fig, axes = charts.sensitivity_sweep(s2, "Perturbation", "Score", by="Metric",
                                         title="Sensitivity of total satisfaction")
    paths += style.save(fig, "fig03_sensitivity", outdir=outdir)
    return paths


# =====================================================================
# 8. CLI
# =====================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Great Lakes water balance & control skeleton")
    ap.add_argument("--data", help="官方 11 表 xlsx 路径；不给则用合成数据")
    ap.add_argument("--demo", action="store_true", help="显式使用合成数据")
    ap.add_argument("--no-plot", action="store_true", help="只跑数值，不出图")
    ap.add_argument("--out", default=str(ROOT / "output" / "great_lakes"),
                    help="输出目录（默认 output/great_lakes）")
    args = ap.parse_args()

    cfg = build_network()
    forcing = load_workbook(args.data, cfg) if args.data else synthetic_forcing()
    print(f"[data] {len(forcing)} months, synthetic={not bool(args.data)}")

    hist_plan = simulate(forcing, cfg, "plan2014")
    print("[sim] Plan 2014 done")
    hist_mpc = simulate(forcing, cfg, "mpc")
    print("[sim] MPC done")

    bt = backtest(forcing, cfg)
    sens = sensitivity(forcing, cfg)
    print("[eval] Plan2014 total = %.3f | MPC total = %.3f"
          % (bt["plan2014"]["total"], bt["mpc"]["total"]))
    print(sens.to_string(index=False))

    os.makedirs(args.out, exist_ok=True)
    summary = {
        "backtest": bt,
        "sensitivity": sens.to_dict(orient="records"),
        "params_note": "示意性率定参数，正式建模须用真实数据回归 rating curve",
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    forcing.to_csv(os.path.join(args.out, "forcing.csv"))
    hist_mpc["level"].to_csv(os.path.join(args.out, "level_mpc.csv"))

    if not args.no_plot:
        paths = make_figures({"hist_plan": hist_plan, "hist_mpc": hist_mpc,
                              "backtest": bt, "sensitivity": sens}, cfg, args.out)
        print(f"[plot] {len(paths)} files -> {args.out}")
    print("[done] outputs in", args.out)


if __name__ == "__main__":
    main()
