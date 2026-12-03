# -*- coding: utf-8 -*-
"""可选地理后端：离线 Natural Earth 边界、投影与区域匹配。

基础依赖仍只有 matplotlib/pandas；只有调用底图、投影或 choropleth 时才
导入 geopandas/pyproj。边界文件随包放在 templates/geo/，运行时不联网。
"""
from __future__ import annotations

import os
import warnings
from typing import Any, Optional, Tuple

import numpy as np

from ..resources import resource_path

GEO_FILES = {
    "countries": "ne_50m_admin_0_countries.zip",
    "provinces": "ne_50m_admin_1_states_provinces.zip",
}
_COUNTRY_CODES = {
    "china": "CHN", "chn": "CHN", "中国": "CHN",
    "usa": "USA", "united states": "USA", "united states of america": "USA",
    "us": "USA", "美国": "USA",
    "canada": "CAN", "can": "CAN", "加拿大": "CAN",
    "brazil": "BRA", "bra": "BRA", "巴西": "BRA",
    "australia": "AUS", "aus": "AUS", "澳大利亚": "AUS",
}


def require_geopandas():
    """延迟导入，给未安装可选依赖的用户一条可执行的修复提示。"""
    try:
        import geopandas as gpd
    except ImportError as exc:  # pragma: no cover - 取决于安装环境
        raise ImportError(
            "地图底图/投影/choropleth 需要可选依赖：pip install mcmplot[geo]"
        ) from exc
    return gpd


def _source(path: str) -> str:
    return "zip://" + path if path.lower().endswith(".zip") else path


def load_boundaries(kind: str = "countries", path: Optional[str] = None,
                    country: Optional[str] = None):
    """读取随包边界或用户自带 GeoJSON/Shapefile/GeoPackage，统一为 EPSG:4326。"""
    if kind not in GEO_FILES:
        raise ValueError("kind 必须是 %s，收到 %r" % (sorted(GEO_FILES), kind))
    if path:
        src_path = os.path.abspath(os.path.expanduser(path))
        if not os.path.exists(src_path):
            raise FileNotFoundError("边界文件不存在：%s" % src_path)
    else:
        src_path = resource_path(GEO_FILES[kind])
        if src_path is None:
            raise FileNotFoundError(
                "找不到随包边界 %s；可用 basemap_path/boundaries 指定自己的文件"
                % GEO_FILES[kind]
            )
    gpd = require_geopandas()
    gdf = gpd.read_file(_source(src_path))
    if gdf.empty:
        raise ValueError("边界文件没有任何要素：%s" % src_path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")
    if country:
        key = str(country).strip()
        code = _COUNTRY_CODES.get(key.casefold(), key.upper() if len(key) == 3 else None)
        mask = None
        if code and "adm0_a3" in gdf.columns:
            mask = gdf["adm0_a3"].astype(str).str.upper().eq(code)
        elif "admin" in gdf.columns:
            mask = gdf["admin"].astype(str).str.casefold().eq(key.casefold())
        if mask is None or not mask.any():
            raise ValueError("边界中找不到 country=%r；请检查国家名或 adm0_a3 代码" % country)
        gdf = gdf.loc[mask].copy()
    return gdf


def project_gdf(gdf, crs: Any):
    """按用户 CRS 投影；None/EPSG:4326 保持经纬度。"""
    if crs is None:
        return gdf
    return gdf if str(gdf.crs) == str(crs) else gdf.to_crs(crs)


def project_xy(lon, lat, crs: Any) -> Tuple[np.ndarray, np.ndarray]:
    """经纬度点投影到目标 CRS；始终使用 always_xy，避免经纬度顺序传反。"""
    if crs is None or str(crs).upper().replace(" ", "") in ("EPSG:4326", "4326"):
        return np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    from pyproj import Transformer
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = transformer.transform(np.asarray(lon, dtype=float),
                                 np.asarray(lat, dtype=float))
    return np.asarray(x), np.asarray(y)


def padded_bounds(bounds, pad: float = 0.04):
    """给 total_bounds 留边；单点/零宽区域也能得到有限范围。"""
    x0, y0, x1, y1 = [float(v) for v in bounds]
    if not np.isfinite([x0, y0, x1, y1]).all():
        return None
    dx, dy = x1 - x0, y1 - y0
    px = dx * pad if dx > 0 else max(abs(x0) * 0.02, 1.0)
    py = dy * pad if dy > 0 else max(abs(y0) * 0.02, 1.0)
    return x0 - px, x1 + px, y0 - py, y1 + py


def apply_extent(ax, bounds, pad: float = 0.04) -> None:
    ext = padded_bounds(bounds, pad)
    if ext is not None:
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])


def draw_basemap(ax, kind: str = "countries", crs: Any = "EPSG:4326",
                 path: Optional[str] = None, country: Optional[str] = None,
                 extent=None):
    """在既有 ax 上画离线边界，返回投影后的 GeoDataFrame。"""
    gdf = project_gdf(load_boundaries(kind, path, country), crs)
    gdf.plot(ax=ax, facecolor="#F6F6F3", edgecolor="#7B858F",
             linewidth=0.45, zorder=0)
    apply_extent(ax, extent if extent is not None else gdf.total_bounds)
    return gdf


def normalized_key(values):
    """区域名匹配只做大小写与首尾空白归一，不模糊猜名。"""
    return values.astype(str).str.strip().str.casefold()


def warn_unmatched(missing) -> None:
    missing = sorted(set(str(v) for v in missing))
    if missing:
        warnings.warn(
            "有 %d 个区域名未匹配到边界，未着色：%s%s。请检查英文名/代码，"
            "或用 region_key 指定边界属性列。"
            % (len(missing), ", ".join(missing[:8]),
               " …" if len(missing) > 8 else ""),
            UserWarning, stacklevel=3,
        )
