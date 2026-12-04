# -*- coding: utf-8 -*-
"""style.py —— 论文级样式应用、建图、收尾与统一落盘。

输入/输出约定
--------------
* ``use()`` 全局生效一次；每个图型函数首次调用时会自动兜底启用默认样式。
* 图型函数只负责画，不落盘；统一由 ``save()`` 导出 PDF + 600 dpi PNG。
* ``save()`` 返回**路径列表**（不是单个字符串），与 plot_bank 保持一致。
"""
from __future__ import annotations

import os
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from . import config as _cfg

__all__ = [
    "use", "current", "figure", "finalize", "save", "panel_labels",
    "add_caption", "despine", "available_fonts", "ensure",
    "lift_annotation_above_data",
]

_CURRENT: Optional[_cfg.StyleConfig] = None


def available_fonts() -> set:
    return {f.name for f in font_manager.fontManager.ttflist}


def _pick_font(preferred: Sequence[str]) -> Optional[str]:
    avail = available_fonts()
    for name in preferred:
        if name in avail:
            return name
    return None


def resolved_fonts(cfg: Optional[_cfg.StyleConfig] = None
                   ) -> Tuple[str, Optional[str]]:
    """返回**实际可用**的 (西文字体, 中文字体)。

    预设里的 "Times New Roman" / "SimSun" 只在 Windows 上装得到；Linux
    上必须回退，否则 matplotlib 会报 "findfont: not found" 并按默认字体
    渲染——字宽一变，窄面板的标签留白就不够了。凡是直接按字宽排版的
    代码（工作流框宽、条形端标签）都要用这里的返回值，不能用 ``cfg.font``。
    """
    c = cfg if cfg is not None else ensure()
    en = _pick_font([c.font, "DejaVu Serif", "DejaVu Sans"]) or "DejaVu Sans"
    cn = None
    if c.cn_font:
        cn = _pick_font([c.cn_font, "SimSun", "Microsoft YaHei",
                         "Noto Sans CJK SC"])
        if cn == en:
            cn = None
    return en, cn


def ensure() -> _cfg.StyleConfig:
    """未显式 use() 时自动套用默认样式，保证函数单独调用也好看。"""
    if _CURRENT is None:
        return use("mcm")
    return _CURRENT


def use(config: Union[str, dict, _cfg.StyleConfig, None] = None) -> _cfg.StyleConfig:
    """应用样式。接受预设名 / 配置 dict / StyleConfig / JSON 路径。"""
    global _CURRENT
    if config is None:
        cfg = _cfg.StyleConfig()
    elif isinstance(config, str):
        from . import resources as _res  # 延迟导入避免循环依赖
        tpl = _res.resource_path(config) if config.endswith(".json") else None
        cfg = _cfg.load(tpl) if tpl else _cfg.from_name(config)
    elif isinstance(config, dict):
        cfg = _cfg._coerce(config)
    else:
        cfg = config
    _CURRENT = cfg

    en, cn = resolved_fonts(cfg)
    family = [en] + ([cn] if cn else [])

    grid_axis = cfg.grid_axis
    rc = {
        "font.family": family,
        "font.sans-serif": family + ["DejaVu Sans"],
        "font.size": cfg.base_size,
        "axes.titlesize": cfg.title_size,
        "axes.labelsize": cfg.label_size,
        "xtick.labelsize": cfg.base_size,
        "ytick.labelsize": cfg.base_size,
        "legend.fontsize": cfg.legend_size,
        "figure.titlesize": cfg.title_size + 1,
        "axes.linewidth": cfg.axes_linewidth,
        "lines.linewidth": cfg.line_width,
        "lines.markersize": cfg.marker_size,
        "patch.linewidth": 0.7,
        "axes.edgecolor": "#222222",
        "axes.prop_cycle": plt.cycler(color=cfg.palette()),
        "axes.grid": cfg.grid and grid_axis != "none",
        "grid.linewidth": 0.6,
        "grid.alpha": cfg.grid_alpha,
        "grid.color": "#B0B0B0",
        "axes.axisbelow": True,
        "axes.spines.top": cfg.spines_top,
        "axes.spines.right": cfg.spines_right,
        "legend.frameon": cfg.legend_frame,
        "legend.loc": cfg.legend_loc,
        "figure.dpi": 120,
        "savefig.dpi": cfg.dpi,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": cfg.pdf_fonttype,
        "ps.fonttype": cfg.pdf_fonttype,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
        "figure.autolayout": False,
    }
    plt.rcParams.update(rc)
    if grid_axis in ("x", "both"):
        plt.rcParams["axes.grid.axis"] = grid_axis
    else:
        plt.rcParams["axes.grid.axis"] = "y"
    return cfg


def current() -> _cfg.StyleConfig:
    return ensure()


def figure(kind: str = "full", nrows: int = 1, ncols: int = 1, **kwargs):
    """按配置图幅建图，返回 (fig, ax)。kind: column | full | square | tall。"""
    cfg = ensure()
    if kind not in cfg.sizes:
        raise ValueError("未知图幅 %r；可选：%s" % (kind, "、".join(cfg.sizes)))
    w, h = cfg.sizes[kind]
    fig, ax = plt.subplots(nrows, ncols, **kwargs)
    fig.set_size_inches(w, h)
    return fig, ax


def despine(ax, top: bool = True, right: bool = True):
    if top:
        ax.spines["top"].set_visible(False)
    if right:
        ax.spines["right"].set_visible(False)
    return ax


def finalize(ax, title: Optional[str] = None, xlabel: Optional[str] = None,
             ylabel: Optional[str] = None, legend: bool = True,
             xrot: float = 0, yrot: float = 0, grid: Optional[bool] = None,
             zero_line: bool = False):
    """统一收尾：标题/轴名/图例/网格/刻度角/零线。所有图型共用。"""
    cfg = ensure()
    ax.set_title(title) if title else None
    ax.set_xlabel(xlabel) if xlabel else None
    ax.set_ylabel(ylabel) if ylabel else None
    if xrot:
        for t in ax.get_xticklabels():
            t.set_rotation(xrot)
            t.set_horizontalalignment("right")
    if yrot:
        for t in ax.get_yticklabels():
            t.set_rotation(yrot)
            t.set_verticalalignment("top")
    if getattr(ax, "name", "") == "polar":
        # 雷达 0°/180° 的指标名原来以圆环边为锚点居中，半个词压在辐条上。
        # 加白底衬会连带擦掉一段外圈黑线（实测），改为整体外推刻度：
        # 文字锚点移到圆外，词不再与辐条/外圈相交。pad 取 12pt，小多图
        # （radar_matrix 一格只有几厘米）也不至于把标签顶进邻格。
        ax.tick_params(axis="x", pad=12)
    if grid is not None:
        ax.grid(grid, axis=cfg.grid_axis if cfg.grid_axis != "both" else "y")
    if zero_line:
        ax.axhline(0, color="#3A3A3A", lw=0.8, zorder=1)
    if legend:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, loc=cfg.legend_loc, frameon=cfg.legend_frame)
    return ax


def panel_labels(axes, labels: Optional[Sequence[str]] = None,
                 loc: str = "upper_left", prefix: str = "("):
    """给多面板加 (a) (b) (c) 标注——O 奖论文多面板图的标准做法。

    注意：``fig.get_tightbbox()`` **不把 ax.texts 计入**，而 save() 用
    bbox_inches="tight"。若不把面板标签登记进 ``fig._mcm_extra``，
    落盘时它们会被裁掉上半截（2026-12-02 实测：标签顶到 306.5px，
    tight bbox 只到 274.6px）。这里与 add_caption 用同一套登记机制。
    """
    cfg = ensure()
    if not cfg.panel_labels:
        return axes
    arr = list(np.asarray(axes, dtype=object).flat) if np.ndim(axes) else [axes]
    if labels is None:
        labels = [prefix + chr(ord("a") + i) + ")" for i in range(len(arr))]
    created = []
    for ax, lab in zip(arr, labels):
        if loc == "upper_left":
            t = ax.text(-0.10, 1.08, lab, transform=ax.transAxes,
                        fontsize=cfg.title_size, fontweight="bold", va="bottom", ha="left")
        elif loc == "lower_left":
            t = ax.text(-0.10, -0.16, lab, transform=ax.transAxes,
                        fontsize=cfg.title_size, fontweight="bold", va="top", ha="left")
        else:
            continue
        created.append((ax, t))
    for ax, t in created:
        fig = ax.figure
        extras = getattr(fig, "_mcm_extra", None)
        if extras is None:
            extras = []
            fig._mcm_extra = extras
        extras.append(t)
    return axes


def add_caption(fig, text: str, number: Optional[int] = None, y: float = 0.012):
    """在图下方加 “Figure N: ...” 图注；save() 会自动把它纳入 bbox。"""
    cfg = ensure()
    prefix = cfg.caption_prefix
    full = ("%s %d: %s" % (prefix, number, text)) if number is not None else ("%s: %s" % (prefix, text))
    # 给图注留出版心下方空间：除 x 刻度外还要容纳 xlabel，column 短图幅需要更大边距。
    # 但 axis("off") 的图（框架图/思维导图）没有刻度与轴标题，0.20 会变成
    # 图下方一条醒目的空洞——按"是否有带刻度的坐标轴"分档。
    decorated = any(getattr(ax, "axison", True) for ax in fig.get_axes())
    if not decorated:
        needed = 0.095
    else:
        needed = 0.26 if fig.get_size_inches()[1] < 3.0 else 0.20
    if fig.subplotpars.bottom < needed:
        fig.subplots_adjust(bottom=needed)
    t = fig.text(0.0, y, full, fontsize=cfg.caption_size, ha="left", va="bottom")
    extras = getattr(fig, "_mcm_extra", None)
    if extras is None:
        extras = []
        fig._mcm_extra = extras
    extras.append(t)
    return t


def lift_annotation_above_data(fig, ax, ann, gap_px: float = 6.0):
    """把锚点标注抬到它横向覆盖区间内的数据之上。

    固定抬 10% 轴高不够：文字有宽度，上升趋势的折线会从侧面穿进文字
    （2026-12-02 实测 "Structural break: 2019" 被折线穿过）。这里按实测
    像素包围盒判断，必要时继续上移，最多 6 轮。
    """
    from matplotlib.text import Text
    # 双轴图（twinx）里，压住左轴柱顶标注的往往是右轴那条折线；
    # 只看本轴 lines 会漏掉它，必须把共享 x 轴的兄弟轴一并计入。
    try:
        siblings = [a for a in ax.get_shared_x_axes().get_siblings(ax)]
    except Exception:
        siblings = [ax]
    if ax not in siblings:
        siblings.append(ax)
    for _ in range(6):
        fig.canvas.draw()
        # 只量文字：Annotation 自带的 extent 会把引线箭头算进来
        bb = Text.get_window_extent(ann, fig.canvas.get_renderer())
        top = None
        top_src = ax
        for src in siblings:
            for line in src.lines:
                if str(line.get_linestyle()).lower() in ("none", "", " "):
                    continue
                pts = line.get_xydata()
                if pts is None or len(pts) == 0:
                    continue
                px = line.get_transform().transform(pts)
                px = px[np.isfinite(px).all(axis=1)]
                if len(px) == 0:
                    continue
                # 只看顶点会漏掉陡坡：文字窄窗口内可能一个顶点都没有，
                # 线段却从中间穿过。对直线段按 x 窗口求端点插值才是精确解。
                cand = list(px[(px[:, 0] >= bb.x0) & (px[:, 0] <= bb.x1), 1])
                for (x0, y0), (x1, y1) in zip(px[:-1], px[1:]):
                    lo_x, hi_x = min(x0, x1), max(x0, x1)
                    if hi_x < bb.x0 or lo_x > bb.x1 or x1 == x0:
                        continue
                    for cx in (max(lo_x, bb.x0), min(hi_x, bb.x1)):
                        cand.append(y0 + (y1 - y0) * (cx - x0) / (x1 - x0))
                if cand:
                    hi = float(max(cand))
                    if top is None or hi > top:
                        top, top_src = hi, src
        if top is None or top <= bb.y0 - gap_px:
            return
        target = top + gap_px
        ab = ax.get_window_extent()
        if target + bb.height > ab.y1:
            # 要腾地方就得扩**画出最高那条线的轴**的 ylim。
            # 双轴图里那条线常在兄弟轴上，扩本轴 ylim 它纹丝不动，会死循环。
            lo, hi = top_src.get_ylim()
            need = (target + bb.height + gap_px - ab.y1) / max(ab.height, 1.0)
            top_src.set_ylim(lo, hi + (hi - lo) * max(need, 0.02))
            continue
        # transData 会随 set_ylim 变化，逆变换必须每轮重取
        inv = ax.transData.inverted()
        dy = inv.transform((0, target))[1] - inv.transform((0, bb.y0))[1]
        pos = ann.get_position()
        ann.set_position((pos[0], pos[1] + dy))


def save(fig, name: str, outdir: Optional[str] = None, formats: Optional[Iterable[str]] = None,
         dpi: Optional[int] = None, close: Optional[bool] = None) -> List[str]:
    """统一落盘：矢量 PDF + 600 dpi PNG；name 可含目录；返回路径列表。"""
    cfg = ensure()
    outdir = os.path.abspath(outdir) if outdir else None
    d, base = os.path.split(str(name))
    stem = os.path.splitext(base)[0]
    if outdir is None and d:
        outdir = os.path.abspath(d)
    outdir = outdir or os.getcwd()
    os.makedirs(outdir, exist_ok=True)
    fmts = tuple(formats) if formats is not None else cfg.formats
    extra = getattr(fig, "_mcm_extra", None)
    # 落盘前的最后一次几何修正：add_caption 会改变坐标区尺寸，
    # 凡是"按实测像素算留白"的图型都要在最终尺寸下重算一次。
    for _hook in getattr(fig, "_mcm_pre_save", []):
        _hook(fig)
    # 落盘前再抬一次锚点标注：add_caption 会压缩坐标区，文字像素宽不变，
    # 覆盖的数据区间随之变宽，先前避开的折线可能重新压上来。
    for _ax in fig.get_axes():
        for _ann in getattr(_ax, "_mcm_lift_anns", []):
            lift_annotation_above_data(fig, _ax, _ann)
    # fig.get_tightbbox() 不含 ax.texts：伸出坐标区的数值标签会被 tight bbox
    # 直接切掉（面板标签、条形右端的 +11.80 都栽在这里）。凡伸出坐标区的
    # 文字一律登记进 bbox_extra_artists，库级兜底，图型不必逐个记得登记。
    from matplotlib.text import Text as _Text
    fig.canvas.draw()
    _r = fig.canvas.get_renderer()
    _out = []
    for _ax in fig.get_axes():
        try:
            _ab = _ax.get_window_extent()
        except Exception:
            continue
        for _t in _ax.texts:
            if not _t.get_visible() or not str(_t.get_text()).strip():
                continue
            try:
                _tb = _Text.get_window_extent(_t, _r)
            except Exception:
                continue
            if (_tb.x1 > _ab.x1 + 0.5 or _tb.x0 < _ab.x0 - 0.5
                    or _tb.y1 > _ab.y1 + 0.5 or _tb.y0 < _ab.y0 - 0.5):
                _out.append(_t)
    if _out:
        extra = list(extra or []) + [t for t in _out
                                     if not any(t is e for e in (extra or []))]
        # 写回 fig，审查器算 tight bbox 时才会用同一套 artist，口径不打架
        fig._mcm_extra = extra
    # 【坑】给 savefig 传了 bbox_extra_artists 之后，matplotlib 的
    # Figure.get_tightbbox 会**只**按这份名单裁剪 figure 级文字：
    # 总标题（suptitle）与 figure 级图例不在名单里就被直接切掉。
    # 实测带图注的三面板残差图总标题整行消失（crop 高 2.67 in vs 应 3.20 in）。
    # 因此只要走 extra 这条路，必须把 suptitle / figure 级图例一并登记。
    if extra:
        pinned = [t for t in list(fig.texts) + list(fig.legends)
                  if t.get_visible() and t.get_in_layout()]
        for a in pinned:
            if not any(a is e for e in extra):
                extra.append(a)
        # 【坑，同日二次实测】get_tightbbox 一旦拿到 bbox_extra_artists，
        # 就**只**按这份名单算边界，连各 Axes 自己都不再计入。于是伸出
        # 坐标区的轴刻度文字（雷达 0°/180° 的 Response / Cost）会被裁掉：
        # 落盘 PNG 里 "Response" 只剩 "Respons"。把 Axes 本体也登记进去，
        # 轴刻度、轴标题随之回到 tight bbox 里。
        for a in fig.axes:
            if not any(a is e for e in extra):
                extra.append(a)
        fig._mcm_extra = extra
    written = []
    for ext in fmts:
        path = os.path.join(outdir, stem + "." + ext)
        kw = dict(bbox_inches="tight", pad_inches=0.04)
        if extra:
            kw["bbox_extra_artists"] = extra
        if ext.lower() == "pdf":
            fig.savefig(path, format="pdf", **kw)
        elif ext.lower() == "png":
            fig.savefig(path, format="png", dpi=dpi or cfg.dpi, **kw)
        else:
            fig.savefig(path, format=ext, **kw)
        written.append(os.path.abspath(path))
    if (cfg.close_on_save if close is None else close):
        plt.close(fig)
    return written
