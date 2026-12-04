# -*- coding: utf-8 -*-
"""spatial.py —— 空间分布图。

两类基础入口：
* ``grid_field``：规则经纬度栅格（lon/lat 可为 1D 或 meshgrid），伪彩 + 等值线；
* ``scatter_map``：站点/点事件，按属性着色或按数值定尺寸。

安装 ``mcmplot[geo]`` 后，``scatter_map`` 默认叠加随包 Natural Earth 离线边界，
支持 pyproj CRS 投影；``choropleth_map`` 提供国家/省州填色。运行时不联网。
可选 ``coast`` 参数仍用于叠加用户自己的折线坐标，不改变任何数值。
"""
from __future__ import annotations

from typing import Any, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd

from .. import map_compliance, style, utils
from . import _geo
from ._base import resolve_axes

__all__ = ["grid_field", "scatter_map", "choropleth_map",
           "add_north_arrow", "add_scale_bar"]


def _draw_reference(ax, coast, lonlim=None, latlim=None):
    if coast is None:
        return
    series = coast if isinstance(coast, (list, tuple)) and np.ndim(coast[0]) > 0 else [coast]
    for line in series:
        arr = np.asarray(line, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 2:
            continue
        ax.plot(arr[:, 0], arr[:, 1], color="#5A6470", lw=0.7, zorder=4)
    if lonlim:
        ax.set_xlim(lonlim)
    if latlim:
        ax.set_ylim(latlim)


def grid_field(lon: Any, lat: Any, value: Any, contour: bool = True,
               levels: int = 12, cmap: str = "viridis", colorbar: bool = True,
               colorbar_label: Optional[str] = None, coast: Any = None,
               lonlim: Optional[Tuple[float, float]] = None,
               latlim: Optional[Tuple[float, float]] = None,
               label_contours: bool = True, max_labels: int = 8,
               title: Optional[str] = None, xlabel: str = "Longitude",
               ylabel: str = "Latitude", ax=None, fig_kind: str = "full",
               compliance=None, **kwargs):
    """经纬度栅格伪彩图；``contour=True`` 时叠加等值线。

    ``label_contours``：是否在等值线上标注数值。默认开启，但**只标前
    ``max_labels`` 条等值线**——等值线密集时逐条标注会让标签互相压字，
    整张图不可读。``max_labels=0`` 表示完全不标。
    """
    cfg = style.ensure()
    lon_a, lat_a = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    val = np.asarray(value, dtype=float)
    if lon_a.ndim == 1 and lat_a.ndim == 1:
        LON, LAT = np.meshgrid(lon_a, lat_a)
    else:
        LON, LAT = lon_a, lat_a
    if val.shape != LON.shape:
        raise ValueError("grid_field 的 value 形状 %s 必须与经度/纬度网格 %s 一致"
                         % (val.shape, LON.shape))
    fig, ax, created = resolve_axes(ax, fig_kind)
    mesh = ax.pcolormesh(LON, LAT, val, cmap=cmap, shading="auto", zorder=1, **kwargs)
    if contour:
        cs = ax.contour(LON, LAT, val, levels=levels, colors="white",
                        linewidths=0.45, alpha=0.65, zorder=2)
        if label_contours and max_labels > 0:
            lvls = list(cs.levels)
            # 只取等距的少数几条，避免标签堆叠
            if len(lvls) > max_labels:
                idx = np.linspace(0, len(lvls) - 1, max_labels).round().astype(int)
                lvls = [lvls[i] for i in sorted(set(idx.tolist()))]
            _clabels = ax.clabel(cs, levels=lvls, inline=True,
                                 fontsize=cfg.base_size - 2, fmt="%.1f",
                                 inline_spacing=6)
            # 等值线标注压在线上是制图惯例（inline 会断开线），不是缺陷；
            # 显式豁免，避免审查器把它当"注释被折线穿过"。
            for _t in _clabels:
                _t._mcm_label_on_data = True
    _draw_reference(ax, coast, lonlim, latlim)
    if colorbar:
        cb = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
        if colorbar_label:
            cb.set_label(colorbar_label, fontsize=cfg.base_size)
        cb.ax.tick_params(labelsize=cfg.base_size - 1)
    style.finalize(ax, title=title, xlabel=xlabel, ylabel=ylabel, legend=False, grid=False)
    ax.set_aspect("auto")
    if compliance is not None:
        map_compliance.add_map_compliance(ax, compliance)
    return fig, ax


def _projected_axis(ax, crs):
    """投影图等比例显示；米制坐标用 km 标注，避免七位数刻度挤满两侧。"""
    from matplotlib.ticker import FuncFormatter
    from pyproj import CRS

    ax.set_aspect("equal", adjustable="box")
    obj = CRS.from_user_input(crs)
    metre = bool(obj.axis_info and obj.axis_info[0].unit_name.casefold() in
                 ("metre", "meter", "m"))
    if metre:
        fmt = FuncFormatter(lambda v, pos: "%g" % (v / 1000.0))
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)
        return "Easting (km)", "Northing (km)"
    ax.ticklabel_format(style="plain", axis="both", useOffset=False)
    return "Easting", "Northing"


def scatter_map(data: Any, lon: str, lat: str, value: Optional[str] = None,
                size: Optional[str] = None, hue: Optional[str] = None,
                cmap: str = "viridis", coast: Any = None,
                lonlim: Optional[Tuple[float, float]] = None,
                latlim: Optional[Tuple[float, float]] = None,
                title: Optional[str] = None, colorbar: bool = False,
                size_max: float = 130, alpha: float = 0.85,
                ax=None, fig_kind: str = "full", palette: Optional[List[str]] = None,
                basemap: bool = True, basemap_kind: str = "countries",
                basemap_path: Optional[str] = None, country: Optional[str] = None,
                crs: Any = "EPSG:4326", colorbar_label: Optional[str] = None,
                xlabel: Optional[str] = None, ylabel: Optional[str] = None,
                compliance=None, strict_compliance: bool = False, **kwargs):
    """站点散点地图：颜色/尺寸映射到属性，支持离线边界与 CRS 投影。

    ``basemap=True`` 使用随包 Natural Earth 50m 边界；``basemap_kind`` 可取
    ``countries`` / ``provinces``，后者可用 ``country="China"`` 或 ``"USA"``
    过滤省州。``crs`` 接受任意 pyproj CRS（如 ``ESRI:102003``、``ESRI:54030``）。
    输入点始终是经纬度；``lonlim/latlim`` 在指定投影后按目标 CRS 单位解释。
    未安装 geo 可选依赖时发出警告并退回无底线图，不伪造边界。
    """
    cfg = style.ensure()
    df = utils.frame(data)
    need = [lon, lat] + [c for c in (value, size, hue) if c]
    utils.require_columns(df, need)
    df = df.dropna(subset=[lon, lat])
    fig, ax, created = resolve_axes(ax, fig_kind)
    ax._mcm_no_axis_labels = True   # 非直角坐标图型，无 x/y 量纲
    x, y = _geo.project_xy(df[lon].to_numpy(float), df[lat].to_numpy(float), crs)
    projected = str(crs).upper().replace(" ", "") not in ("EPSG:4326", "4326", "NONE")

    if basemap:
        try:
            if lonlim is not None and latlim is not None:
                extent = (lonlim[0], latlim[0], lonlim[1], latlim[1])
            elif country:
                # 明确选了中国/美国等范围时保留完整边界；只按散点 extent
                # 会把最南/最北省份裁掉，看起来像边界数据缺失。
                extent = None
            else:
                extent = (float(np.nanmin(x)), float(np.nanmin(y)),
                          float(np.nanmax(x)), float(np.nanmax(y)))
            _geo.draw_basemap(ax, kind=basemap_kind, crs=crs, path=basemap_path,
                              country=country, extent=extent)
        except ImportError as exc:
            warnings.warn("%s；本图退回无底线图。" % exc, UserWarning, stacklevel=2)
        if map_compliance.warn_natural_earth_china(
                country, basemap_path, strict=strict_compliance):
            ax._mcm_is_china_map = True
    c = None
    if hue:
        cats = list(df[hue].drop_duplicates())
        cols = palette or cfg.palette(len(cats))
        for i, cat in enumerate(cats):
            mask = (df[hue] == cat).to_numpy()
            s = pd.to_numeric(df.loc[mask, size], errors="coerce") if size else None
            if s is not None:
                s = utils.normalize_minmax(s.to_numpy(float), 25, size_max)
            ax.scatter(x[mask], y[mask], s=s, c=cols[i], label=str(cat),
                       alpha=alpha, edgecolor="white", lw=0.4, zorder=3)
    else:
        if value:
            c = pd.to_numeric(df[value], errors="coerce").to_numpy(float)
        s = utils.normalize_minmax(pd.to_numeric(df[size], errors="coerce").to_numpy(float),
                                   25, size_max) if size else 30
        sc = ax.scatter(x, y, c=c, s=s, cmap=cmap, alpha=alpha,
                        edgecolor="white", lw=0.4, zorder=3, **kwargs)
        if c is not None and colorbar:
            cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
            cb.ax.tick_params(labelsize=cfg.base_size - 1)
            if colorbar_label:
                cb.set_label(colorbar_label, fontsize=cfg.base_size)
    _draw_reference(ax, coast, lonlim, latlim)
    if projected:
        pxlabel, pylabel = _projected_axis(ax, crs)
    else:
        pxlabel, pylabel = "Longitude", "Latitude"
    style.finalize(ax, title=title,
                   xlabel=xlabel or pxlabel, ylabel=ylabel or pylabel,
                   legend=bool(hue), grid=False)
    if compliance is not None:
        map_compliance.add_map_compliance(ax, compliance)
    return fig, ax


def choropleth_map(data: Any, region: str, value: str,
                   level: str = "countries", boundaries: Optional[str] = None,
                   region_key: Optional[str] = None, country: Optional[str] = None,
                   crs: Any = "EPSG:4326", cmap: str = "viridis",
                   colorbar: bool = True, colorbar_label: Optional[str] = None,
                   focus: bool = True, title: Optional[str] = None,
                   missing_color: str = "#EFEFEC", ax=None,
                   fig_kind: str = "full", compliance=None,
                   strict_compliance: bool = False, **kwargs):
    """区域填色图：把 ``data[region]`` 精确匹配到边界属性后按数值着色。

    ``level="countries"`` 默认匹配 Natural Earth 的 ``ADMIN``；``"provinces"``
    默认匹配 ``name``，可用 ``country`` 先过滤国家。也可传自己的 ``boundaries``
    文件并用 ``region_key`` 指定名称列。区域名只做大小写/空白归一，**不模糊猜名**；
    未匹配项会明确警告，边界中无数据的区域统一用 ``missing_color``。
    ``focus=True`` 缩放到有数据区域；投影由 ``crs`` 控制。返回 ``(fig, ax)``。
    """
    from matplotlib import cm as mpl_cm
    from matplotlib import colors as mpl_colors

    cfg = style.ensure()
    df = utils.frame(data)
    utils.require_columns(df, [region, value])
    work = df[[region, value]].copy()
    work["_mcm_key"] = _geo.normalized_key(work[region])
    work["_mcm_value"] = pd.to_numeric(work[value], errors="coerce")
    work = work.dropna(subset=["_mcm_value"])
    if work.empty:
        raise ValueError("choropleth_map: value 列没有可绘制的数值")
    vals = work.groupby("_mcm_key", observed=True)["_mcm_value"].mean()

    gdf = _geo.load_boundaries(level, boundaries, country)
    key = region_key or ("ADMIN" if level == "countries" else "name")
    if key not in gdf.columns:
        raise ValueError("边界没有 region_key=%r；可选列：%s"
                         % (key, ", ".join(map(str, gdf.columns[:30]))))
    gdf["_mcm_key"] = _geo.normalized_key(gdf[key])
    gdf["_mcm_value"] = gdf["_mcm_key"].map(vals)
    missing_keys = set(vals.index) - set(gdf["_mcm_key"])
    missing_names = work.loc[work["_mcm_key"].isin(missing_keys), region].unique()
    _geo.warn_unmatched(missing_names)
    matched = gdf.dropna(subset=["_mcm_value"]).copy()
    if matched.empty:
        raise ValueError("没有任何区域名匹配到边界属性 %r；请检查名称或 region_key" % key)

    gdf = _geo.project_gdf(gdf, crs)
    matched = gdf.loc[matched.index]
    fig, ax, created = resolve_axes(ax, fig_kind)
    ax._mcm_no_axis_labels = True   # 非直角坐标图型，无 x/y 量纲
    if map_compliance.warn_natural_earth_china(
            country, boundaries, strict=strict_compliance):
        ax._mcm_is_china_map = True
    gdf.plot(ax=ax, facecolor=missing_color, edgecolor="#7B858F",
             linewidth=0.45, zorder=0)
    vmin, vmax = float(matched["_mcm_value"].min()), float(matched["_mcm_value"].max())
    if np.isclose(vmin, vmax):
        vmin, vmax = vmin - 0.5, vmax + 0.5
    norm = mpl_colors.Normalize(vmin=vmin, vmax=vmax)
    sm = mpl_cm.ScalarMappable(norm=norm, cmap=cmap)
    matched.plot(ax=ax, color=sm.to_rgba(matched["_mcm_value"].to_numpy()),
                 edgecolor="#68737D", linewidth=0.45, zorder=2, **kwargs)
    extent = matched.total_bounds if focus else gdf.total_bounds
    _geo.apply_extent(ax, extent)
    projected = str(crs).upper().replace(" ", "") not in ("EPSG:4326", "4326", "NONE")
    if projected:
        pxlabel, pylabel = _projected_axis(ax, crs)
    else:
        pxlabel, pylabel = "Longitude", "Latitude"
    if colorbar:
        cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=cfg.base_size - 1)
        if colorbar_label:
            cb.set_label(colorbar_label, fontsize=cfg.base_size)
    style.finalize(ax, title=title, xlabel=pxlabel, ylabel=pylabel,
                   legend=False, grid=False)
    if compliance is not None:
        map_compliance.add_map_compliance(ax, compliance)
    return fig, ax


def add_north_arrow(ax, x: float = 0.94, y: float = 0.92, length: float = 0.06):
    """在轴坐标处画指北针（示意性，不代表真实投影）。"""
    if ax is None:
        raise ValueError("add_north_arrow 需要一个已创建的坐标轴；"
                         "请先调用出图函数拿到 (fig, ax) 再叠加指针")
    ax.annotate("N", xy=(x, y), xytext=(x, y - length),
                xycoords="axes fraction", ha="center", va="bottom",
                fontsize=style.current().base_size,
                arrowprops=dict(arrowstyle="-|>", color="#222222", lw=1.0))
    return ax


def add_scale_bar(ax, x: float = 0.12, y: float = 0.08, length_deg: float = 2.0,
                  label: Optional[str] = None, units: str = "deg"):
    """在轴坐标处画比例尺（经纬度单位，仅示意）。"""
    if ax is None:
        raise ValueError("add_scale_bar 需要一个已创建的坐标轴；"
                         "请先调用出图函数拿到 (fig, ax) 再叠加比例尺")
    cfg = style.current()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    sx = x0 + (x1 - x0) * x
    sy = y0 + (y1 - y0) * y
    ex = sx + length_deg
    ax.plot([sx, ex], [sy, sy], color="#222222", lw=1.2, clip_on=False)
    ax.plot([sx, sx], [sy - (y1 - y0) * 0.012, sy + (y1 - y0) * 0.012], color="#222222", lw=1.0)
    ax.plot([ex, ex], [sy - (y1 - y0) * 0.012, sy + (y1 - y0) * 0.012], color="#222222", lw=1.0)
    ax.text((sx + ex) / 2, sy + (y1 - y0) * 0.02,
            label or ("%g %s" % (length_deg, units)), ha="center",
            va="bottom", fontsize=cfg.base_size - 1, clip_on=False)
    return ax
