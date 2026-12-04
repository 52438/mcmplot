# -*- coding: utf-8 -*-
"""pipeline.py —— 建模流程与思维导图（O 奖论文的“结构性插图”）。

2024–2025 年 O 奖论文几乎都有 Our Work 流程图：按 Task 分层着色、
矩形/圆角框 + 箭头、右上角色块图例、全英文节点关键词。本模块把这一
版式参数化，避免每篇论文用 PPT 手工重画导致风格漂移。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import (Circle, Ellipse, FancyArrowPatch, FancyBboxPatch,
                                Patch)
from matplotlib.textpath import TextPath

from .. import style
from ..charts._base import resolve_axes

__all__ = ["workflow_diagram", "framework", "mindmap"]


def _text_frac_width(text: Any, fontsize: float, fig, ax) -> float:
    """文本宽度占坐标区宽度的比例，用于按字面定框宽。

    旧版按 ``0.012 * len(text)`` 估宽，对 ARIMA+RF 这种大写宽字符会低估，
    文字直接顶出白框；自动审查只比较文本框之间，不查"文字 vs 图元"，
    所以这类缺陷只能靠实测宽度解决。
    """
    prop = FontProperties(family=style.ensure().font, size=fontsize)
    try:
        width_in = TextPath((0, 0), str(text), prop=prop).get_extents().width / 72.0
    except Exception:
        width_in = 0.55 * fontsize * len(str(text)) / 72.0
    axes_in = fig.get_size_inches()[0] * ax.get_position().width
    return width_in / axes_in if axes_in > 0 else 0.06


def workflow_diagram(stages: Sequence[Dict[str, Any]], title: Optional[str] = None,
                     legend: bool = True, fig_kind: str = "full",
                     ax=None, palette: Optional[List[str]] = None, **kwargs):
    """分层建模流程图。

    stages：``[{'name': 'Data Processing', 'items': ['A','B'], 'color': '#CFF0E9'}, ...]``
    ``color`` 省略时按 ``cfg.pastel`` 顺序取；节点文字建议全英文。
    """
    cfg = style.ensure()
    fig, ax, created = resolve_axes(ax, fig_kind)
    cols = palette or cfg.pastel
    n = len(stages)
    top = 1.0
    row_h = 0.82 / max(n, 1)
    for i, st in enumerate(stages):
        y = top - (i + 1) * row_h
        color = st.get("color", cols[i % len(cols)])
        # 外层阶段带
        ax.add_patch(FancyBboxPatch((0.02, y + 0.02), 0.96, row_h - 0.05,
                                    boxstyle="round,pad=0.006,rounding_size=0.012",
                                    facecolor=color, edgecolor="#8A8A8A",
                                    lw=0.7, linestyle=(0, (3, 2)), zorder=1, **kwargs))
        ax.text(0.055, y + row_h * 0.5, st["name"], fontsize=cfg.base_size - 0.5,
                fontweight="bold", ha="left", va="center", color="#222222", zorder=4)
        items = list(st.get("items", []))
        if not items:
            continue
        # 节点等距排列，箭头串联
        x0, x1 = 0.28, 0.95
        dx = (x1 - x0) / len(items)
        centers = []
        fs_item = max(cfg.base_size - 2.0, 8.0)
        for j, item in enumerate(items):
            cx = x0 + (j + 0.5) * dx
            centers.append(cx)
            w = min(_text_frac_width(item, fs_item, fig, ax) + 0.030, dx * 0.94)
            w = max(w, 0.055)
            ax.add_patch(FancyBboxPatch((cx - w / 2, y + row_h * 0.28), w, row_h * 0.42,
                                        boxstyle="round,pad=0.004,rounding_size=0.008",
                                        facecolor="white", edgecolor="#6E7B8B",
                                        lw=0.6, zorder=3))
            ax.text(cx, y + row_h * 0.49, str(item), fontsize=fs_item,
                    ha="center", va="center", color="#222222", zorder=4)
        for a, b in zip(centers[:-1], centers[1:]):
            ax.add_patch(FancyArrowPatch((a + dx * 0.42, y + row_h * 0.49),
                                         (b - dx * 0.42, y + row_h * 0.49),
                                         arrowstyle="-|>", mutation_scale=8,
                                         lw=0.8, color="#6E7B8B", zorder=4))
    # 图例放在画布下沿，交给 matplotlib 计算列宽。
    # 旧版按固定步长手排在右上角：lx = 0.72 + (i//2)*0.14、文字再 +0.062，
    # 长阶段名（Data Processing / Task 2 Mechanism）会压进相邻列并冲出右缘，
    # 这正是 quickstart/01_workflow.png 右上角糊成一团的原因。
    if legend:
        handles = [Patch(facecolor=st.get("color", cols[i % len(cols)]),
                         edgecolor="#8A8A8A", lw=0.5, label=st["name"])
                   for i, st in enumerate(stages)]
        ax.legend(handles=handles, loc="upper center",
                  bbox_to_anchor=(0.5, 0.06), ncol=min(len(stages), 4),
                  frameon=False, fontsize=max(cfg.base_size - 1.0, 8.0),
                  handlelength=1.1, handleheight=0.8,
                  columnspacing=1.4, handletextpad=0.5, borderaxespad=0.0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.12)
    ax.axis("off")
    ax.set_title(title) if title else None
    return fig, ax


def framework(layers: Sequence[Dict[str, Any]], title: Optional[str] = None,
              feedback: Optional[Dict[str, Any]] = None,
              numbered: bool = True, fig_kind: str = "full",
              ax=None, palette: Optional[List[str]] = None,
              label_fontsize: Optional[float] = None, **kwargs):
    """论文 Figure 1 用的分层框架图（比 ``workflow_diagram`` 更正式）。

    ``layers``：``[{'name': 'Data', 'tag': 'L1', 'items': ['Collect', 'Clean']}, ...]``
    自上而下逐层堆叠，左栏是层标（``L1 · Data``），层内模块等宽对齐，
    模块带全局编号 ``M1..Mn``；层间有向下箭头表示推进。

    ``feedback``：``{'from': 3, 'to': 1, 'label': 'Re-calibration'}``，
    在右侧画一条虚线回路，把第 ``from`` 层的产出反馈回第 ``to`` 层——
    这是审计/验证闭环在图上的唯一可见证据，缺了它框架图只是流水线。

    与 ``workflow_diagram`` 的分工：后者是"能看懂就行"的简易版，
    不编号、不分层、无回路；投稿 Figure 1 用本函数。
    """
    cfg = style.ensure()
    n = len(layers)
    if n == 0:
        raise ValueError("framework 至少需要 1 层")
    fig, ax, created = resolve_axes(ax, fig_kind)
    cols = palette or cfg.pastel

    fs_label = label_fontsize or max(cfg.base_size - 1.0, 8.0)
    fs_item = max(cfg.base_size - 2.0, 8.0)
    fs_tag = max(cfg.base_size - 3.0, 8.0)

    # 层标宽度按实测取全局最大：各层文字长短不同，若逐层算起点，
    # 每层色带会左端参差——这正是旧版"右端参差"的同源问题。
    label_x = 0.012
    band_x1 = 0.912
    pad = 0.014
    for _ in range(6):
        widths = [_text_frac_width(_layer_label(lb, i), fs_label, fig, ax)
                  for i, lb in enumerate(layers)]
        label_w = max(widths) if widths else 0.10
        band_x0 = label_x + label_w + 0.024
        if band_x0 <= 0.34 or fs_label <= 8.0:
            break
        fs_label = max(8.0, fs_label - 0.5)

    band_w = band_x1 - band_x0
    content_x0 = band_x0 + pad
    content_x1 = band_x1 - pad

    gap = 0.032
    band_h = (0.900 - (n - 1) * gap) / n
    top = 0.962

    # 先算每层所需净宽（含编号徽标），不够就加宽画布：
    # 压字号会破 8 pt 下限，宁可让画幅变宽。
    nums = []
    counter = 0
    for lb in layers:
        seq = []
        for _it in lb.get("items", []):
            counter += 1
            seq.append(counter if numbered else None)
        nums.append(seq)
    for _ in range(3):
        need = 0.0
        for i, lb in enumerate(layers):
            items = list(lb.get("items", []))
            if not items:
                continue
            widths = [_chip_text_width(it, fs_item, fig, ax) for it in items]
            badge = _text_frac_width("M99", fs_tag, fig, ax) + 0.008 if numbered else 0.0
            per = max(widths) + badge + 0.030
            need = max(need, len(items) * per + (len(items) - 1) * 0.012)
        if need <= band_w - 2 * pad or _ > 1:
            break
        scale = min(1.75, need / max(band_w - 2 * pad, 1e-6))
        w_in, h_in = fig.get_size_inches()
        fig.set_size_inches(w_in * scale, h_in)

    arrow_x_last = None
    for i, lb in enumerate(layers):
        y_top = top - i * (band_h + gap)
        y0 = y_top - band_h
        color = lb.get("color", cols[i % len(cols)])
        ax.add_patch(FancyBboxPatch((band_x0, y0), band_w, band_h,
                                    boxstyle="round,pad=0.004,rounding_size=0.010",
                                    facecolor=color, edgecolor="#B9B9B9",
                                    lw=0.6, alpha=0.96, zorder=1, **kwargs))
        ax.text(label_x, y0 + band_h * 0.5, _layer_label(lb, i),
                fontsize=fs_label, fontweight="bold", ha="left", va="center",
                color="#2B2B2B", zorder=4)
        items = list(lb.get("items", []))
        if not items:
            continue
        widths = [_chip_text_width(it, fs_item, fig, ax) for it in items]
        badges = [_badge_width(nums[i][j], fs_tag, fig, ax) if numbered else 0.0
                  for j in range(len(items))]
        chip_w = min(max(w + b for w, b in zip(widths, badges)) + 0.046,
                     (content_x1 - content_x0 - (len(items) - 1) * 0.012) / len(items))
        step = (content_x1 - content_x0 - len(items) * chip_w) / max(len(items) - 1, 1)
        chip_h = band_h * 0.58
        y_chip = y0 + (band_h - chip_h) * 0.5
        centers = []
        for j, (item, tw) in enumerate(zip(items, widths)):
            cx = content_x0 + chip_w / 2 + j * (chip_w + step)
            centers.append(cx)
            ax.add_patch(FancyBboxPatch((cx - chip_w / 2, y_chip), chip_w, chip_h,
                                        boxstyle="round,pad=0.003,rounding_size=0.006",
                                        facecolor="white", edgecolor="#7A8797",
                                        lw=0.6, zorder=3))
            tx = cx - chip_w / 2 + 0.013
            if numbered:
                ax.text(tx, y_chip + chip_h * 0.5, "M%d" % nums[i][j],
                        fontsize=fs_tag, fontweight="bold", ha="left", va="center",
                        color=_shade(color, 0.42), zorder=5)
                # 徽标宽度按本条实测（M10 比 M99 窄，用统一估值会贴住正文）
                tx += badges[j]
            ax.text(tx, y_chip + chip_h * 0.5, str(item), fontsize=fs_item,
                    ha="left", va="center", color="#1F1F1F", zorder=5)
        for a, b in zip(centers[:-1], centers[1:]):
            ax.add_patch(FancyArrowPatch((a + chip_w / 2 + 0.003, y_chip + chip_h / 2),
                                         (b - chip_w / 2 - 0.003, y_chip + chip_h / 2),
                                         arrowstyle="-|>", mutation_scale=7,
                                         lw=0.7, color="#7A8797", zorder=4))
        if items:
            arrow_x_last = centers[-1]
        # 层间推进箭头：从本层底边落到下一层色带上沿（由上往下，别画反）
        if i < n - 1 and arrow_x_last is not None:
            ax.add_patch(FancyArrowPatch((arrow_x_last, y0 - 0.003),
                                         (arrow_x_last, y0 - gap + 0.005),
                                         arrowstyle="-|>", mutation_scale=8,
                                         lw=0.9, color="#4F5B6B", zorder=6))

    if feedback:
        i_from = int(feedback.get("from", n - 1))
        i_to = int(feedback.get("to", 0))
        if 0 <= i_to < i_from < n:
            y_from = top - i_from * (band_h + gap) - band_h * 0.5
            y_to = top - i_to * (band_h + gap) - band_h * 0.5
            xr = band_x1 + 0.030
            xs = band_x1 - 0.004
            ax.plot([xs, xr, xr, xs], [y_from, y_from, y_to, y_to],
                    ls=(0, (3.2, 2.4)), lw=0.9, color="#B0563E", zorder=6,
                    solid_capstyle="butt", dash_capstyle="butt")
            ax.add_patch(FancyArrowPatch((xr, y_to), (xs, y_to),
                                         arrowstyle="-|>", mutation_scale=8,
                                         lw=0.9, color="#B0563E", zorder=6))
            ax.text(xr + 0.016, (y_from + y_to) / 2, feedback.get("label", "Feedback"),
                    fontsize=max(cfg.base_size - 3.0, 8.0), rotation=90,
                    ha="left", va="center", color="#B0563E", zorder=6)

    ax.set_xlim(0, 1.005)
    # 纵向范围贴住实际内容：axis("off") 时 tight bbox 取的是坐标区，
    # 留 0..1 的空白会原样变成图下方的空洞（旧版下半幅留白的主因）。
    y_lo = top - n * (band_h + gap) + gap - 0.010
    ax.set_ylim(y_lo, top + 0.008)
    ax.axis("off")
    ax._mcm_no_axis_labels = True
    if title:
        ax.set_title(title)
    return fig, ax


def _layer_label(lb: Dict[str, Any], i: int) -> str:
    """左栏层标文本：``L1 · Data``；未给 tag 时用 L1/L2…"""
    tag = str(lb.get("tag") or "L%d" % (i + 1))
    return "%s · %s" % (tag, lb.get("name", ""))


def _chip_text_width(text: Any, fontsize: float, fig, ax) -> float:
    """模块文字的实测宽度（坐标区占比）。"""
    return _text_frac_width(text, fontsize, fig, ax)


def _badge_width(num: Optional[int], fontsize: float, fig, ax) -> float:
    """编号徽标宽度 + 固定间距。

    注意不能靠 ``"M1 "`` 的尾部空格留间距：TextPath 只量墨迹，
    尾部空白不计入宽度，实测会得到 "M1Collect" 这种贴死的效果。
    """
    if num is None:
        return 0.0
    return _text_frac_width("M%d" % num, fontsize, fig, ax) + 0.011


def _shade(hex_color: str, factor: float) -> str:
    """把浅色按比例压深，用作编号徽标色（浅底上仍可读）。"""
    c = str(hex_color).lstrip("#")
    if len(c) != 6:
        return "#4A4A4A"
    r, g, b = (int(c[k:k + 2], 16) for k in (0, 2, 4))
    return "#%02X%02X%02X" % (int(r * factor), int(g * factor), int(b * factor))


def mindmap(center: str, branches: Dict[str, Sequence[str]],
            title: Optional[str] = None, fig_kind: str = "square",
            ax=None, palette: Optional[List[str]] = None,
            curve: float = 0.18, **kwargs):
    """放射式思维导图，节点间用贝塞尔曲线连接。

    branches：``{'Method A': ['step1', 'step2'], 'Method B': [...]}``
    """
    cfg = style.ensure()
    fig, ax, created = resolve_axes(ax, fig_kind)
    colors = palette or cfg.palette(len(branches))
    names = list(branches.keys())

    # 三个节点尺寸（中心椭圆 / 分支圆 / 叶框）全部按**渲染后**的文字外框
    # 反推，不再写死。旧版椭圆固定 0.42×0.19、"Problem" 被切掉首字母；
    # 分支圆按字长逐支算，"Validation" 比 "Data" 大一圈；叶框宽度只用
    # TextPath 估、且 px→data 换算用的是默认 0..1 量程，框只剩真值三分之一，
    # 文字整片溢出（2026-12-02 三次实测）。
    # 坐标系直接用 **pt**：1 数据单位 = 1 磅，框宽、圆径、间距全是实测字宽
    # 加固定内边距。文字宽度用 TextPath 的 pt 值，与画布尺寸无关，所以
    # "字多宽 → 框多宽"是恒等关系，不会来回振荡；画布最后由内容撑开。
    # 旧版在 data 坐标里按 px→量程换算宽度，量程一涨宽度跟着涨（正反馈），
    # 最终 Validation 的框排到 5.2 单位、字压出圆（2026-12-02 实测）。
    _wcache: Dict[Any, float] = {}
    # 必须用**实际可用**的字体算字宽：预设里的 Times New Roman 在 Linux 上
    # 不存在，直接用 cfg.font 会让 matplotlib 回退到默认字体，字宽随之变化，
    # 框宽就跟着算错（CI 上曾报一串 findfont 警告）。
    _en_font = style.resolved_fonts(cfg)[0]

    def _w(txt, fs):
        key = (str(txt), round(float(fs), 2))
        if key not in _wcache:
            prop = FontProperties(family=_en_font, size=fs)
            try:
                _wcache[key] = TextPath((0, 0), str(txt), prop=prop).get_extents().width
            except Exception:
                _wcache[key] = 0.55 * fs * len(str(txt))
        return _wcache[key]

    fs_c = cfg.base_size - 0.5
    fs_b = cfg.base_size - 1.2
    fs_l = max(cfg.base_size - 2.5, 8.0)
    st = {"cw": _w(center, fs_c) / 0.62 + 12.0,
          "ch": fs_c * 3.00,
          "rad": max(22.0, max(max(_w(n, fs_b) / 2 + 6.5, fs_b * 1.10) for n in names)),
          "bh": fs_l * 1.62,
          "gap": 5.0}

    center_ell = Ellipse((0, 0), st["cw"], st["ch"], facecolor="#2B5C8A",
                         edgecolor="none", zorder=5, **kwargs)
    ax.add_patch(center_ell)
    center_txt = ax.text(0, 0, center, color="white", fontsize=fs_c,
                         fontweight="bold", ha="center", va="center", zorder=6)
    nb = len(names)
    groups: List[Dict[str, Any]] = []
    for i, name in enumerate(names):
        ang = 2 * np.pi * i / max(nb, 1) + np.pi / 2
        circle = Circle((0, 0), st["rad"], facecolor=colors[i],
                        edgecolor="white", lw=1.0, zorder=4)
        ax.add_patch(circle)
        btxt = ax.text(0, 0, name, color="white", fontsize=fs_b,
                       fontweight="bold", ha="center", va="center", zorder=5)
        spoke = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-",
                                connectionstyle="arc3,rad=%g" % curve,
                                color=colors[i], lw=1.4, zorder=2)
        ax.add_patch(spoke)
        items = []
        for leaf in branches[name]:
            bw = _w(str(leaf), fs_l) + 9.0
            patch = FancyBboxPatch((0, 0), bw, st["bh"],
                                   boxstyle="round,pad=0.005,rounding_size=0.015",
                                   facecolor="white", edgecolor=colors[i],
                                   lw=0.9, zorder=3)
            ax.add_patch(patch)
            txt = ax.text(0, 0, str(leaf), fontsize=fs_l,
                          ha="center", va="center", zorder=4)
            link = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-",
                                   connectionstyle="arc3,rad=%g" % (curve / 2),
                                   color=colors[i], lw=0.9, alpha=0.8, zorder=2)
            ax.add_patch(link)
            items.append({"patch": patch, "txt": txt, "link": link, "w": bw})
        groups.append({"ang": ang, "circle": circle, "text": btxt,
                       "spoke": spoke, "items": items, "bx": 0.0, "by": 0.0})

    def _place():
        """排布分支圆与叶子（坐标单位 = pt）。

        叶子角度按相邻叶框实测宽度"串珠"：由 ``(w_i+w_j)/2 + gap`` 反解
        圆心角增量，再以分支角居中；径向偏移用叶框在径向的投影
        （|cos|·半宽 + |sin|·半高）加圆半径，保证整个框落在圆外。
        旧版按 ``step*索引`` 均分角度，Top 分支的 Cleaning/Sources 互压、
        Forecast 压在 Models 圆上。
        """
        rad, bh = st["rad"], st["bh"]
        leaf_r = rad + bh / 2 + 8.0
        ring = max(52.0, leaf_r * 1.55)
        for g in groups:
            ang = g["ang"]
            bx, by = ring * np.cos(ang), ring * np.sin(ang)
            g["bx"], g["by"] = bx, by
            g["circle"].set_center((bx, by))
            g["circle"].set_radius(rad)
            g["text"].set_position((bx, by))
            g["spoke"].set_positions((0, 0), (bx, by))
            ws = [it["w"] for it in g["items"]]
            if not ws:
                continue
            deltas = [0.0]
            for a_, b_ in zip(ws[:-1], ws[1:]):
                need = (a_ + b_) / 2 + st["gap"]
                deltas.append(2 * np.arcsin(min(1.0, need / (2 * leaf_r))))
            cum = np.cumsum(deltas)
            cum -= cum.mean()
            for it, off in zip(g["items"], cum):
                a = ang + off
                proj = (abs(np.cos(a)) * it["w"] / 2
                        + abs(np.sin(a)) * bh / 2)
                rr = rad + proj + 8.0
                lx, ly = bx + rr * np.cos(a), by + rr * np.sin(a)
                it["patch"].set_width(it["w"])
                it["patch"].set_height(bh)
                it["patch"].set_x(lx - it["w"] / 2)
                it["patch"].set_y(ly - bh / 2)
                it["txt"].set_position((lx, ly))
                it["link"].set_positions((bx, by), (lx, ly))
                it["lx"], it["ly"] = lx, ly

    def _extent():
        rad, bh = st["rad"], st["bh"]
        xs, ys = [-st["cw"] / 2, st["cw"] / 2], [-st["ch"] / 2, st["ch"] / 2]
        for g in groups:
            xs += [g["bx"] - rad, g["bx"] + rad]
            ys += [g["by"] - rad, g["by"] + rad]
            for it in g["items"]:
                xs += [it["lx"] - it["w"] / 2, it["lx"] + it["w"] / 2]
                ys += [it["ly"] - bh / 2, it["ly"] + bh / 2]
        return xs, ys

    def _fit(pad=7.0):
        """量程 = 内容外包 + 留白；画布尺寸按 1pt/单位 反算，内容自然撑满。"""
        xs, ys = _extent()
        x0, x1 = min(xs) - pad, max(xs) + pad
        y0, y1 = min(ys) - pad, max(ys) + pad
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal", adjustable="box")
        pos = ax.get_position()
        fig.set_size_inches((x1 - x0) / 72.0 / max(pos.width, 1e-6),
                            (y1 - y0) / 72.0 / max(pos.height, 1e-6))

    _place()
    _fit()
    # 校验一轮：TextPath 与真实渲染偶有 1–2pt 差异，文字若仍比框宽就补宽，
    # 直到所有文字都落在框/圆内（抽查对象是渲染后的 bbox，不是估值）。
    for _ in range(3):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        pt = 72.0 / fig.dpi
        changed = False
        for g in groups:
            bb = g["text"].get_window_extent(renderer)
            half = bb.width * pt / 2
            if half + 4.0 > st["rad"]:
                # 圆要同时容下字宽与字高（对角），否则字角切边
                st["rad"] = np.hypot(half + 4.0, bb.height * pt / 2 + 1.0)
                changed = True
            for it in g["items"]:
                tw = it["txt"].get_window_extent(renderer).width * pt
                if tw + 6.0 > it["w"]:
                    it["w"] = tw + 9.0
                    changed = True
        _place()
        _fit()
        if not changed:
            break
    ax.axis("off")
    ax.set_title(title) if title else None
    return fig, ax







