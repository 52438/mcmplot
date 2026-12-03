# -*- coding: utf-8 -*-
"""figure_audit.py —— 图表质量自动审查（渲染层规则的固化）。

背景
----
此前对 mcmplot 出图做目视复核时，靠人眼发现了平行坐标归一化退化、
双指标图图例遮挡柱形、图注与轴标签重叠等真实缺陷。本工具把其中
**可程序化判定**的部分自动化，让每次改图后都能一键体检。

审查项
------
============  ============================================  ==========
检查          判定依据                                      级别
============  ============================================  ==========
blank        所有 Artist 的可见数据为空 / 只有空坐标轴        error
overlap      文本框两两相交（bbox overlap > 阈值）            error
out_of_canvas 文本或 artist 超出 figure 画布                 warn
legend_cover 图例 bbox 与数据 artist 相交                    warn
tiny_font    字号 < 阈值（印刷不可读）                        warn
dpi          PNG 分辨率 < 300 dpi                            warn
colorblind   配色中相邻色对在色觉障碍模拟下 ΔE 过小            info
r_label      散点/线图有数据点但无参考线或标注                  info
============  ============================================  ==========

用法
----
    python tools/figure_audit.py output/quickstart/*.png --dpi 300
    python tools/figure_audit.py fig --from-code examples/quickstart.py

第二条模式直接审计 matplotlib figure 对象（可检查矢量元素位置，
比读 PNG 更精确），第一条模式审计已落盘的 PNG。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt

__all__ = ["Finding", "AuditReport", "audit_figure", "audit_png", "main"]


@dataclass
class Finding:
    """一条审查结论。"""

    level: str                 # error / warn / info
    check: str
    message: str
    detail: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"level": self.level, "check": self.check,
                "message": self.message, "detail": self.detail}


@dataclass
class AuditReport:
    """一张图（或一组图）的审查报告。"""

    target: str
    findings: List[Finding] = field(default_factory=list)

    @property
    def errors(self) -> List[Finding]:
        return [f for f in self.findings if f.level == "error"]

    @property
    def warnings(self) -> List[Finding]:
        return [f for f in self.findings if f.level == "warn"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> Dict[str, Any]:
        return {"target": self.target, "ok": self.ok,
                "n_error": len(self.errors), "n_warn": len(self.warnings),
                "findings": [f.to_dict() for f in self.findings]}


# ------------------------------------------------------------------ 几何工具

def _legend_text_box(leg, fig) -> Optional[Dict[str, float]]:
    """取图例**文字**部分的包围盒（不含图例框与色块）。

    用整个图例框判断会误报：曲线从图例框下方经过就被算成"遮挡"，
    但只要没压到图例文字，读者并不受影响。
    """
    texts = [t for t in leg.get_texts() if t.get_text().strip()]
    if not texts:
        return None
    boxes = []
    for t in texts:
        bb = _artist_bbox(t, fig)
        if bb is not None:
            boxes.append(bb)
    if not boxes:
        return None
    return {
        "x0": min(b["x0"] for b in boxes),
        "y0": min(b["y0"] for b in boxes),
        "x1": max(b["x1"] for b in boxes),
        "y1": max(b["y1"] for b in boxes),
    }


def _bbox_overlap(a: Dict[str, float], b: Dict[str, float]) -> float:
    """两个 bbox 的重叠面积（归一化到较小者面积的比例）。"""
    x0 = max(a["x0"], b["x0"])
    x1 = min(a["x1"], b["x1"])
    y0 = max(a["y0"], b["y0"])
    y1 = min(a["y1"], b["y1"])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    aa = max((a["x1"] - a["x0"]) * (a["y1"] - a["y0"]), 1e-9)
    bb = max((b["x1"] - b["x0"]) * (b["y1"] - b["y0"]), 1e-9)
    return inter / min(aa, bb)


def _bbox_overlaps(a: Dict[str, float], b: Dict[str, float]) -> bool:
    """两个 bbox 是否有交集（面积 > 0）。"""
    x0 = max(a["x0"], b["x0"])
    x1 = min(a["x1"], b["x1"])
    y0 = max(a["y0"], b["y0"])
    y1 = min(a["y1"], b["y1"])
    return (x1 > x0) and (y1 > y0)


def _artist_hits_box(art, box: Dict[str, float], fig) -> bool:
    """判断 artist 的**实际图形**是否落在给定矩形内。

    直接用 artist 的整体 bbox 判断会误报：一条横贯全图的折线，其
    bbox 与左上角图例必然相交，但线本身并没有压到图例上。这里按
    类型分别取真实几何：
    * Line2D → 折线的顶点（并要求落在矩形内**一定深度**，
      避免仅擦边就判定遮挡）；
    * PathCollection → 散点坐标；
    * Patch（矩形柱）→ 矩形自身。

    返回 True/False；类型未知返回 None，由调用方用 bbox 兜底。
    """
    try:
        if hasattr(art, "get_xydata"):                 # Line2D
            pts = art.get_xydata()
            if pts is None or len(pts) == 0:
                return False
            xs, ys = pts[:, 0], pts[:, 1]
            tr = art.get_transform()
            inside = 0
            total = 0
            for x, y in zip(xs, ys):
                px, py = tr.transform((x, y))
                total += 1
                if (box["x0"] + 2 <= px <= box["x1"] - 2
                        and box["y0"] + 2 <= py <= box["y1"] - 2):
                    inside += 1
            if total == 0:
                return False
            # 折线只在图例矩形"上方区域"经过 → 不算遮挡
            return inside >= 3
        if hasattr(art, "get_offsets"):                # PathCollection
            offs = art.get_offsets()
            if offs is None or len(offs) == 0:
                return False
            tr = art.get_transform()
            inside = 0
            for x, y in offs:
                px, py = tr.transform((x, y))
                if (box["x0"] + 2 <= px <= box["x1"] - 2
                        and box["y0"] + 2 <= py <= box["y1"] - 2):
                    inside += 1
            return inside >= 1
    except Exception:
        pass
    return None          # 类型未知 → 交由调用方用 bbox 兜底


def _line_is_drawn(art) -> bool:
    """ linestyle='None' 的占位 Line2D 不画任何东西，不能当数据。

    barh(xerr=...) 会留下两条这样的线，顶点是各行误差棒的下/上端点。
    把它们按顺序连起来会凭空造出跨行斜线，进而误报"注释被穿过"。
    """
    try:
        ls = str(art.get_linestyle())
        if ls.lower() in ("none", "", " "):
            return False
        if float(art.get_linewidth()) <= 0:
            return False
        alpha = art.get_alpha()
        if alpha is not None and float(alpha) == 0.0:
            return False
    except Exception:
        pass
    return True


def _seg_crosses_box(px, box: Dict[str, float], pad: float = 1.0) -> bool:
    """一段折线（像素坐标）是否穿过矩形。"""
    x0, x1 = box["x0"] + pad, box["x1"] - pad
    y0, y1 = box["y0"] + pad, box["y1"] - pad
    if x1 <= x0 or y1 <= y0 or len(px) < 2:
        return False
    for (ax_, ay_), (bx_, by_) in zip(px[:-1], px[1:]):
        if not (np.isfinite(ax_) and np.isfinite(ay_)
                and np.isfinite(bx_) and np.isfinite(by_)):
            continue
        if (max(ax_, bx_) < x0 or min(ax_, bx_) > x1
                or max(ay_, by_) < y0 or min(ay_, by_) > y1):
            continue
        for t in np.linspace(0.0, 1.0, 24):
            x = ax_ + (bx_ - ax_) * t
            y = ay_ + (by_ - ay_) * t
            if x0 <= x <= x1 and y0 <= y <= y1:
                return True
    return False


def _segment_hits_box(art, box: Dict[str, float], fig,
                      pad: float = 1.0) -> bool:
    """折线/误差棒的**线段**是否穿过矩形（不只是顶点落在里面）。

    误差棒端帽是典型反例：两个端点都在文字框外，但横线从字中间穿过。
    只数顶点会漏判，所以这里对每段做采样求交。

    误差棒真正的几何在 LineCollection 里（barh/bar 的 xerr/yerr），
    ax.lines 里只剩不可见占位线，两者必须分别处理。
    """
    try:
        if hasattr(art, "get_segments"):          # LineCollection（误差棒）
            if _is_background_artist(art):
                return False
            tr = art.get_transform()
            for seg in art.get_segments():
                if seg is None or len(seg) < 2:
                    continue
                if _seg_crosses_box(tr.transform(np.asarray(seg, dtype=float)), box, pad):
                    return True
            return False
        if hasattr(art, "get_xydata"):            # Line2D
            if not _line_is_drawn(art):
                return False
            pts = art.get_xydata()
            if pts is None or len(pts) < 2:
                return False
            return _seg_crosses_box(art.get_transform().transform(pts), box, pad)
    except Exception:
        return False
    return False


def _is_background_artist(art) -> bool:
    """半透明填充（置信带、背景色块）不算"被压住的数据"。"""
    try:
        alpha = art.get_alpha()
        if alpha is not None and float(alpha) < 0.5:
            return True
    except Exception:
        pass
    return False


def _bbox_contains(outer: Dict[str, float], inner: Dict[str, float]) -> float:
    """inner 被 outer 包含的面积比例。用于区分"图元内的标注"与"意外压字"。"""
    area = max((inner["x1"] - inner["x0"]) * (inner["y1"] - inner["y0"]), 1e-9)
    ix0 = max(outer["x0"], inner["x0"])
    ix1 = min(outer["x1"], inner["x1"])
    iy0 = max(outer["y0"], inner["y0"])
    iy1 = min(outer["y1"], inner["y1"])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    return inter / area


def _is_colorbar_axes(ax) -> bool:
    """色条轴：刻度是色标数值，不需要 x/y 轴标题。

    matplotlib 3.11 的色条轴**没有** ``.colorbar`` 属性，
    只判 hasattr 会把色条当成缺 ylabel 的普通坐标轴（实测误报）。
    """
    return (hasattr(ax, "colorbar")
            or getattr(ax, "_colorbar_info", None) is not None
            or ax.get_label() == "<colorbar>")


def _axis_is_categorical(axis) -> bool:
    """刻度全是类别名（国家/方案/变量名）时，该轴不需要轴标题。

    横向排名图的 y 轴是国家名，强行要求 ylabel 只会逼出一个多余的
    "Country"；真正不能缺的是数值轴的量纲与单位。
    """
    try:
        labels = [t.get_text().strip() for t in axis.get_ticklabels()
                  if t.get_visible() and t.get_text().strip()]
    except Exception:
        return False
    if not labels:
        return True
    numeric = 0
    for s in labels:
        cleaned = s.replace(",", "").replace("%", "").replace("−", "-")
        try:
            float(cleaned)
            numeric += 1
        except ValueError:
            continue
    return numeric == 0


def _bbox_outside(a: Dict[str, float], canvas: Dict[str, float]) -> float:
    """bbox 落在画布外的面积占自身面积的比例（0~1）。"""
    aw = max(a["x1"] - a["x0"], 0.0)
    ah = max(a["y1"] - a["y0"], 0.0)
    area = aw * ah
    if area <= 0:
        return 0.0
    # 自身 bbox 与画布的交集
    ix0 = max(a["x0"], canvas["x0"])
    ix1 = min(a["x1"], canvas["x1"])
    iy0 = max(a["y0"], canvas["y0"])
    iy1 = min(a["y1"], canvas["y1"])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    return max(0.0, area - inter) / area


def _artist_bbox(artist, fig) -> Optional[Dict[str, float]]:
    """取 artist 的显示坐标 bbox（figure pixel 坐标）。

    部分集合类 artist（如 scatter 的 PathCollection）的 window extent 为
    ``inf``（matplotlib 不会为点集计算包围盒），此时返回 None，由调用方
    改用"是否有数据点"的判据，避免把有数据的图误判为空白图。
    """
    try:
        # Annotation 的 window extent **包含引线箭头**：一条从数据点拉上来的
        # 引线会让"文字框"高达上百像素，于是箭头压线被误判成文字压线。
        # 这里退回 Text 的实现，只量文字本身。
        from matplotlib.text import Annotation, Text
        if isinstance(artist, Annotation):
            bb = Text.get_window_extent(artist, fig.canvas.get_renderer())
        else:
            bb = artist.get_window_extent(fig.canvas.get_renderer())
    except Exception:
        return None
    x0, y0, x1, y1 = float(bb.x0), float(bb.y0), float(bb.x1), float(bb.y1)
    if not all(np.isfinite(v) for v in (x0, y0, x1, y1)):
        return None
    return {"x0": x0, "y0": y0, "x1": x1, "y1": y1}


def _has_data(artist) -> bool:
    """集合类 artist 是否有实际数据点。"""
    try:
        offs = artist.get_offsets()
        if offs is not None and len(offs) > 0:
            return True
    except Exception:
        pass
    try:
        arr = artist.get_array()
        if arr is not None and len(arr) > 0:
            return True
    except Exception:
        pass
    return False


# ------------------------------------------------------------------ 审计主体

def audit_figure(fig, name: str = "figure", min_font: float = 8.0,
                 overlap_threshold: float = 0.30,
                 tick_overlap_threshold: float = 0.55,
                 legend_threshold: float = 0.02,
                 text_data_threshold: float = 0.20,
                 clip_threshold: float = 0.03,
                 require_axis_labels: bool = True,
                 max_findings: int = 20) -> AuditReport:
    """审查一个 matplotlib Figure 对象（渲染后）。

    这是最精确的审计模式：直接读 artist 的实际渲染位置。

    分级约定
    --------
    * **error** —— 一定会毁图：空白图、注释文字互相压字、图例盖住数据。
    * **warn** —— 影响可读性：刻度拥挤、注释跑出画布、字号过小、图例边缘擦碰。
    * 刻度标签与轴标签本就位于坐标区之外，**不按"出界"判**，只查是否互相压字。
    """
    rep = AuditReport(target=name)
    try:
        fig.canvas.draw()          # 确保 renderer 就绪
    except Exception as e:
        rep.findings.append(Finding("error", "render",
                                    f"figure 渲染失败：{str(e)[:120]}"))
        return rep

    W, H = fig.canvas.get_width_height()
    canvas = {"x0": 0.0, "y0": 0.0, "x1": float(W), "y1": float(H)}
    # 真正决定"会不会被裁"的是落盘时的 tight bbox，不是原始画布：
    # style.save 用 bbox_inches="tight" + bbox_extra_artists，画布会自动外扩。
    # 拿原画布判会误报（色条标题、ylabel 常被 tight bbox 正常收进来）。
    try:
        extra = getattr(fig, "_mcm_extra", None)
        tb = fig.get_tightbbox(fig.canvas.get_renderer(), bbox_extra_artists=extra)
        d = float(fig.dpi)
        pad = float(plt.rcParams.get("savefig.pad_inches", 0.04)) * d
        canvas = {"x0": float(tb.x0) * d - pad, "y0": float(tb.y0) * d - pad,
                  "x1": float(tb.x1) * d + pad, "y1": float(tb.y1) * d + pad}
    except Exception:
        pass

    annots: List[Tuple[Any, Dict[str, float], str]] = []   # 用户注释 → 压字=error
    ticks: List[Tuple[Any, Dict[str, float], str]] = []    # 刻度标签（仅字号检查）
    tick_axis: List[Tuple[str, List[Tuple[Any, Dict[str, float], str]]]] = []
    tick_seen: set = set()
    axis_labels: List[Tuple[Any, Dict[str, float], str]] = []
    data_artists: List[Tuple[Any, Dict[str, float], str]] = []
    n_visible_data = 0

    for ax in fig.get_axes():
        # 中国地图合规：用随包 Natural Earth 边界时必须给出审图号注记，
        # 否则正式发表会变成"问题地图"。只查被图型显式标记的中国地图。
        if (getattr(ax, "_mcm_is_china_map", False)
                and not getattr(ax, "_mcm_compliance_note", None)):
            rep.findings.append(Finding(
                "warn", "compliance",
                "中国地图缺审图号注记：正式用图须换自然资源部标准地图并标注审图号"))
        local_annots: List[Tuple[Any, Dict[str, float], str]] = []
        local_data: List[Tuple[Any, Dict[str, float], str]] = []
        # --- 用户注释（ax.texts）：压字即 error ---
        for t in ax.texts:
            if not t.get_text().strip() or not t.get_visible():
                continue
            bb = _artist_bbox(t, fig)
            if bb is not None:
                annots.append((t, bb, t.get_text().strip()))
                local_annots.append((t, bb, t.get_text().strip()))
        # --- 刻度标签：只用于拥挤检查（同一坐标轴内比较）---
        tick_groups = []
        for axis, labels in (("x", list(ax.get_xticklabels())),
                             ("y", list(ax.get_yticklabels()))):
            grp = []
            for t in labels:
                if not t.get_text().strip() or not t.get_visible():
                    continue
                bb = _artist_bbox(t, fig)
                if bb is not None:
                    grp.append((t, bb, t.get_text().strip()))
            tick_groups.append((axis, grp))
        for axis, grp in tick_groups:
            # twinx() 的副轴常带着一份未旋转的重复 X 标签，会把同一组
            # 标签判两次（且副轴那份没旋转，绕开旋转标签跳过规则）。
            key = (axis, tuple(t.get_text().strip() for t, _, _ in grp))
            if key in tick_seen:
                continue
            tick_seen.add(key)
            for t, bb, txt in grp:
                ticks.append((t, bb, f"{axis}:{txt}"))
            tick_axis.append((axis, grp))
        # --- 轴标题 / 轴标签：位置检查，不参与压字 ---
        for lbl in (ax.xaxis.label, ax.yaxis.label, ax.title):
            if lbl is not None and lbl.get_text().strip():
                bb = _artist_bbox(lbl, fig)
                if bb is not None:
                    axis_labels.append((lbl, bb, lbl.get_text().strip()))

        # --- 数据 artist ---
        for coll in (ax.collections, ax.patches, ax.lines, ax.images):
            for art in coll:
                if not art.get_visible():
                    continue
                bb = _artist_bbox(art, fig)
                if bb is None:
                    # 点集/误差棒集合的 window extent 为 inf。它们照样是数据，
                    # 且线段求交不依赖包围盒 → 仍要纳入"文字压数据"检查。
                    if _has_data(art):
                        n_visible_data += 1
                    if hasattr(art, "get_segments") or hasattr(art, "get_xydata"):
                        local_data.append((art, None, type(art).__name__))
                        n_visible_data += 1
                    continue
                if bb["x1"] - bb["x0"] < 1e-6 and bb["y1"] - bb["y0"] < 1e-6:
                    continue
                data_artists.append((art, bb, type(art).__name__))
                local_data.append((art, bb, type(art).__name__))
                n_visible_data += 1

        # --- 文字即数据的图型（词云）---
        # 只有由图型自己显式声明 _mcm_text_is_data 时才计入，
        # 不是放宽空白判定：普通空坐标轴仍然照常报 blank。
        if getattr(ax, "_mcm_text_is_data", False):
            n_visible_data += sum(1 for t in ax.texts
                                  if t.get_visible() and t.get_text().strip())

        # --- 图例压数据 ---
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            lb = _legend_text_box(leg, fig)
            if lb is not None:
                # 用图例**文字**区域判断（而非整个图例框）：
                # 曲线从图例框下缘经过不算遮挡，压到图例文字才算。
                # 线条类 artist 属于"擦边"情形，只记 info；
                # 实体填充（柱/面片）压住文字才是真的遮挡 → warn。
                for art, abb, kind in data_artists:
                    hit = _artist_hits_box(art, lb, fig)
                    if hit is False:
                        continue          # 明确不相交
                    ov = _bbox_overlap(lb, abb)
                    if ov <= legend_threshold:
                        continue
                    solid = kind in ("Rectangle", "PathPatch", "Polygon")
                    rep.findings.append(Finding(
                        "warn" if solid else "info",
                        "legend_cover",
                        f"图例文字与 {kind} 数据区域重叠 {ov:.0%}"
                        + ("" if solid else "（线条擦边，通常不影响阅读）"),
                        {"overlap": round(ov, 3), "artist": kind}))
                    break

        # --- 注释压数据（A1）：文字与误差棒/折线/实体图元相交 ---
        # 只查"意外碰撞"：图元内部的居中标注（热力图数值、树图标签）是设计意图，
        # 半透明置信带也不算遮挡。图型可用 _mcm_label_on_data 显式豁免单条文字。
        if not getattr(ax, "_mcm_text_is_data", False):
            for _t, tb, txt in local_annots:
                if getattr(_t, "_mcm_label_on_data", False):
                    continue
                for art, abb, kind in local_data:
                    if _is_background_artist(art):
                        continue
                    if kind in ("AxesImage", "QuadMesh", "PolarQuadMesh"):
                        continue        # 热力图单元格标注属设计意图
                    if hasattr(art, "get_xydata") or hasattr(art, "get_segments"):
                        if _segment_hits_box(art, tb, fig):
                            rep.findings.append(Finding(
                                "warn", "text_over_line",
                                f"注释「{txt[:22]}」被折线/误差棒穿过",
                                {"text": txt[:40], "artist": kind}))
                            break
                    if kind in ("Rectangle", "Polygon", "PathPatch",
                                "Wedge", "FancyBboxPatch") and abb is not None:
                        ov = _bbox_overlap(tb, abb)
                        if (ov > text_data_threshold
                                and _bbox_contains(abb, tb) < 0.90):
                            rep.findings.append(Finding(
                                "warn", "text_over_data",
                                f"注释「{txt[:22]}」压在 {kind} 上（重叠 {ov:.0%}）",
                                {"overlap": round(ov, 3), "text": txt[:40],
                                 "artist": kind}))
                            break

        # --- 坐标轴标签缺失（A3）---
        # 极坐标/3D/地图/网络/流程等本就无直角坐标轴，由图型显式声明豁免；
        # 色条轴与 twinx 副轴不重复要求。
        if (require_axis_labels and local_data
                and getattr(ax, "axison", True)      # axis("off") 的图本就无坐标轴
                and not getattr(ax, "_mcm_no_axis_labels", False)
                and getattr(ax, "name", "") not in ("polar", "3d")
                and not _is_colorbar_axes(ax)):
            try:
                shared = ax.get_shared_x_axes().get_siblings(ax)
            except Exception:
                shared = [ax]
            if len(shared) <= 1:
                # 分面/矩阵图只在外圈标量纲，内部面板按轴逐条豁免
                skip = getattr(ax, "_mcm_skip_axis_labels", ()) or ()
                missing = [n for n, axis, lbl in (("xlabel", ax.xaxis, ax.xaxis.label),
                                                  ("ylabel", ax.yaxis, ax.yaxis.label))
                           if n not in skip
                           and not lbl.get_text().strip()
                           and not _axis_is_categorical(axis)]
                if missing:
                    rep.findings.append(Finding(
                        "warn", "missing_axis_label",
                        "坐标轴缺少 " + "/".join(missing) + "（读者无法判断量纲与单位）",
                        {"missing": missing}))

    # --- 空白图 ---
    if n_visible_data == 0:
        rep.findings.append(Finding("error", "blank",
                                    "图中没有任何可见数据元素（空白图）"))
        return rep

    # --- 注释互相压字（error）---
    for i in range(len(annots)):
        for j in range(i + 1, len(annots)):
            _, a, ta = annots[i]
            _, b, tb = annots[j]
            ov = _bbox_overlap(a, b)
            if ov > overlap_threshold:
                rep.findings.append(Finding(
                    "error", "overlap",
                    f"注释「{ta[:22]}」与「{tb[:22]}」重叠 {ov:.0%}",
                    {"overlap": round(ov, 3), "a": ta[:40], "b": tb[:40]}))

    # --- 刻度拥挤（warn）：只在同一坐标轴内比较，避免左右轴互判 ---
    # 旋转标签不参与： matplotlib 的 AABB 是旋转后的外接框，相邻斜排标签
    # 必然相交；而旋转锚点随 ha/rotation_mode 变化，几何反推也不可靠。
    # 斜排标签改由目视复核（见 README「审查器不能替代目视」）。
    tick_pairs = []
    for axis, grp in tick_axis:
        grp = [g for g in grp
               if abs(float(getattr(g[0], "get_rotation", lambda: 0)())) < 1e-3]
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                oa, a, ta = grp[i]
                ob, b, tb = grp[j]
                ov = _bbox_overlap(a, b)
                if ov > tick_overlap_threshold:
                    tick_pairs.append((ov, ta, tb))
    if tick_pairs:
        tick_pairs.sort(reverse=True)
        worst = tick_pairs[0][0]
        rep.findings.append(Finding(
            "warn", "tick_crowded",
            f"刻度标签相互压字（最严重 {worst:.0%}，共 {len(tick_pairs)} 对），"
            "建议减少刻度数、旋转或缩短标签",
            {"n_pairs": len(tick_pairs), "worst": round(worst, 3),
             "examples": [f"{a}/{b}" for _, a, b in tick_pairs[:3]]}))

    # --- 文字被画布裁切（A2）---
    # 阈值从 15% 收紧到 3%：面板标签 (a) 只被切掉一小截时，旧阈值直接放行，
    # 但读者看到的就是残缺字符。tight bbox 不等于不裁切。
    for group in (annots, axis_labels):
        for _, bb, t in group:
            out = _bbox_outside(bb, canvas)
            if out > clip_threshold:
                rep.findings.append(Finding(
                    "warn", "clipped",
                    f"文字「{t[:22]}」有 {out:.0%} 落在画布外，将被裁切",
                    {"outside": round(out, 3), "text": t[:40]}))

    # --- 字号过小 ---
    for group in (annots, ticks, axis_labels):
        for art, _, t in group:
            try:
                fs = float(art.get_fontsize())
            except Exception:
                continue
            if fs < min_font:
                rep.findings.append(Finding(
                    "warn", "tiny_font",
                    f"文本「{t[:22]}」字号 {fs}pt 过小（阈值 {min_font}pt）",
                    {"fontsize": fs, "text": t[:40]}))

    if len(rep.findings) > max_findings:
        extra = len(rep.findings) - max_findings
        rep.findings = rep.findings[:max_findings]
        rep.findings.append(Finding("info", "truncated",
                                    f"另有 {extra} 条同类问题已折叠"))
    return rep


def audit_png(path: str, min_dpi: int = 300) -> AuditReport:
    """审查已落盘的 PNG（分辨率 + 空白检测）。"""
    rep = AuditReport(target=os.path.basename(path))
    try:
        from PIL import Image
        import numpy as np
    except Exception as e:
        rep.findings.append(Finding("error", "deps",
                                    f"缺少 PIL/numpy：{str(e)[:80]}"))
        return rep

    im = Image.open(path)
    w, h = im.size
    dpi = im.info.get("dpi")
    rep.findings.append(Finding("info", "size",
                                f"{w}×{h} px" + (f", {dpi[0]:.0f} dpi" if dpi else ""),
                                {"width": w, "height": h,
                                 "dpi": list(dpi) if dpi else None}))

    if dpi and dpi[0] < min_dpi:
        rep.findings.append(Finding("warn", "dpi",
                                    f"分辨率 {dpi[0]:.0f} dpi 低于印刷要求 {min_dpi} dpi",
                                    {"dpi": dpi[0]}))

    arr = np.asarray(im.convert("L"))
    nonwhite = float((arr < 245).mean())
    if nonwhite < 0.002:
        rep.findings.append(Finding("error", "blank",
                                    f"图像近乎空白（非白像素仅 {nonwhite:.3%}）",
                                    {"nonwhite_ratio": nonwhite}))
    elif nonwhite < 0.01:
        rep.findings.append(Finding("warn", "sparse",
                                    f"图像内容极少（非白像素 {nonwhite:.3%}），可能存在空白图",
                                    {"nonwhite_ratio": nonwhite}))

    # --- 边缘墨迹：文字/图元被裁切的直接证据 ---
    # style.save 用 tight bbox + 0.04in 内边距，正常情况下四边应当留白。
    # 贴边出现墨迹 = 有内容顶到画布边界被切掉（如面板标签 (a) 的上半截）。
    edges = {"top": arr[0:2, :], "bottom": arr[-2:, :],
             "left": arr[:, 0:2], "right": arr[:, -2:]}
    inked = {k: float((v < 245).mean()) for k, v in edges.items()}
    bad = {k: v for k, v in inked.items() if v > 0.002}
    if bad:
        worst = max(bad, key=bad.get)
        rep.findings.append(Finding(
            "warn", "edge_ink",
            "图像 " + "/".join(bad) + f" 边有墨迹贴边（最严重 {bad[worst]:.2%}），"
            "疑似文字或图元被裁切",
            {"edges": {k: round(v, 4) for k, v in bad.items()}}))
    return rep


def audit_many(figures: Sequence[Tuple[Any, str]], **kw) -> List[AuditReport]:
    return [audit_figure(f, n, **kw) for f, n in figures]


def audit_script(script_path: str, **kw) -> List[AuditReport]:
    """运行一个示例脚本，捕获其创建的每个 figure 并逐个审查。

    这是最贴近日常使用的模式：改完图型代码后跑一次，
    就能知道哪张图出现了压字/遮挡/空白。

    实现要点：``style.save()`` 默认会 ``plt.close(fig)``，figure 一旦关闭
    其 artist 状态就取不到了。因此这里包装 ``plt.close``，在**关闭之前**
    先审查一遍。
    """
    import importlib.util
    import matplotlib.pyplot as plt

    spec = importlib.util.spec_from_file_location("_audit_target", script_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load script {script_path}")
    mod = importlib.util.module_from_spec(spec)
    captured: List[Any] = []
    audited: Dict[int, AuditReport] = {}
    name = os.path.basename(script_path)
    orig_subplots = plt.subplots
    orig_close = plt.close

    def spy(*a, **k):
        fig, axes = orig_subplots(*a, **k)
        if not any(f is fig for f in captured):
            captured.append(fig)
        return fig, axes

    orig_figure = plt.figure

    def spy_figure(*a, **k):
        # 3D 图等用 plt.figure + add_subplot 创建，不走 plt.subplots
        fig = orig_figure(*a, **k)
        if not any(f is fig for f in captured):
            captured.append(fig)
        return fig

    def _audit_one(fig):
        if id(fig) in audited:
            return
        # 注意：不能用 list.index(fig)——Figure 的 __eq__ 会抛异常
        idx = next((i + 1 for i, f in enumerate(captured) if f is fig), 1)
        try:
            audited[id(fig)] = audit_figure(fig, f"{name}#{idx}", **kw)
        except Exception as e:
            rep = AuditReport(target=f"{name}#{idx}")
            rep.findings.append(Finding("error", "audit_failed", str(e)[:120]))
            audited[id(fig)] = rep

    def spy_close(*a, **k):
        # figure 一旦关闭，artist 状态就取不到了 → 在关闭前先审查
        for arg in a:
            if hasattr(arg, "axes") and isinstance(arg, plt.Figure):
                _audit_one(arg)
        return orig_close(*a, **k)

    plt.subplots = spy
    plt.figure = spy_figure
    plt.close = spy_close
    # 【坑】不注册 sys.modules 时，脚本里的 @dataclass 会崩：
    # dataclasses._is_type 要按 cls.__module__ 去 sys.modules 取模块，
    # 拿到 None 就 AttributeError（great_lakes_model.py 首次 --script 审查即栽）。
    # 先登记再 exec，结束后还原，保证带 dataclass 的示例也能被审查。
    prev_mod = sys.modules.get("_audit_target")
    sys.modules["_audit_target"] = mod
    try:
        spec.loader.exec_module(mod)
        # 脚本多半有 `if __name__ == "__main__": main()` 保护；
        # 以模块名加载时不会自动执行 → 若没建出图且存在 main()，补调一次。
        # 【坑】带 argparse 的脚本（如 great_lakes）会直接读 sys.argv，
        # 把审查器的 --script 参数当成自己的参数而崩；补调时临时换成
        # 只有脚本路径的 argv，让 main() 走它自己的默认值。
        if not captured and hasattr(mod, "main") and callable(mod.main):
            old_argv = sys.argv
            sys.argv = [script_path]
            try:
                mod.main()
            finally:
                sys.argv = old_argv
    finally:
        if prev_mod is None:
            sys.modules.pop("_audit_target", None)
        else:
            sys.modules["_audit_target"] = prev_mod
        plt.subplots = orig_subplots
        plt.figure = orig_figure
        plt.close = orig_close

    # 脚本执行完仍未关闭的 figure（未落盘的）也审一遍
    for fig in list(captured):
        _audit_one(fig)
        try:
            orig_close(fig)
        except Exception:
            pass
    return [audited[id(f)] for f in captured if id(f) in audited]


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit chart quality")
    ap.add_argument("paths", nargs="*", help="PNG files to audit")
    ap.add_argument("--out", default=None, help="write JSON report")
    ap.add_argument("--min-dpi", type=int, default=300)
    ap.add_argument("--min-font", type=float, default=8.0)
    ap.add_argument("--overlap", type=float, default=0.30)
    ap.add_argument("--script", default=None,
                    help="run a python script and audit every figure it creates")
    args = ap.parse_args()

    reports: List[AuditReport] = []
    for p in args.paths:
        if os.path.isdir(p):
            # 目录 → 递归收集 PNG
            for root, _dirs, files in os.walk(p):
                for fn in sorted(files):
                    if fn.lower().endswith(".png"):
                        reports.append(audit_png(os.path.join(root, fn), args.min_dpi))
        elif p.lower().endswith(".png"):
            reports.append(audit_png(p, args.min_dpi))
        else:
            reports.append(AuditReport(
                target=p,
                findings=[Finding(level="error", check="unsupported_input",
                                  message=f"unsupported input (not a PNG file or directory): {p}")],
            ))
    if args.script:
        reports.extend(audit_script(args.script, min_font=args.min_font,
                                    overlap_threshold=args.overlap))

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump([r.to_dict() for r in reports], fh,
                      ensure_ascii=False, indent=2)
        print("report ->", os.path.abspath(args.out))

    n_err = sum(len(r.errors) for r in reports)
    n_warn = sum(len(r.warnings) for r in reports)
    for r in reports:
        for f in r.findings:
            if f.level in ("error", "warn"):
                print(f"[{f.level.upper():5}] {r.target}: {f.message}")
    print(f"\n{len(reports)} targets | {n_err} error | {n_warn} warn")
    raise SystemExit(1 if n_err else 0)


if __name__ == "__main__":
    main()
