# -*- coding: utf-8 -*-
"""map_compliance.py —— 中国地图合规注记与底图风险提示。

官方依据（自然资源部标准地图服务系统，2026-12-02 核实）
--------------------------------------------------------
* 标准地图服务 ``http://bzdt.ch.mnr.gov.cn`` 免费提供标准地图；
* **直接使用标准地图时需要标注审图号**；
* 对地图内容编辑（含放大、缩小、裁切）改动的，公开使用前需重新送审；
* "问题地图"常见错误：漏绘钓鱼岛、赤尾屿、南海诸岛，错误表示台湾省，
  错绘藏南地区和阿克赛钦地区国界线。

本库的立场
----------
随包 Natural Earth 50m 边界只用于草稿迭代，**不满足正式发表的中国地图要求**。
本模块不伪装合规：它提供审图号注记的规范渲染、底图风险提示与审查检查，
底图仍需用户从标准地图服务下载后经 ``basemap_path`` / ``boundaries`` 指定。

审图号格式未在官方说明页查到统一规则，库里**不预设格式、不代填、不编造**；
具体号码以标准地图下载页标注为准，调用方原样抄录。
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional, Union

from . import style

STANDARD_MAP_URL = "http://bzdt.ch.mnr.gov.cn"
_CHINA_KEYS = {"china", "chn", "cn", "中国", "中华人民共和国"}
_PLACEHOLDERS = {"", "-", "--", "n/a", "na", "none", "null", "todo", "tbd",
                 "待填", "待确认", "占位", "xxx", "xxxx"}

__all__ = [
    "STANDARD_MAP_URL", "MapCompliance", "set_default", "current",
    "check_approval_no", "is_china", "add_map_compliance",
    "warn_natural_earth_china",
]


def check_approval_no(value: object) -> str:
    """只挡占位符与明显过短的输入，不校验格式（官方格式未核实）。"""
    s = str(value or "").strip()
    if s.casefold() in _PLACEHOLDERS:
        raise ValueError(
            "审图号是占位符；请从自然资源部标准地图下载页原样抄录，"
            "不要编造。库中不预设审图号格式。"
        )
    if len(s) < 4:
        raise ValueError(f"审图号 {s!r} 过短，疑似误填")
    return s


@dataclass
class MapCompliance:
    """一张地图的合规信息。``approval_no`` 必须由调用方按标准地图原样填写。"""

    approval_no: str
    source: str = "自然资源部标准地图服务"
    source_url: str = STANDARD_MAP_URL
    edited: bool = False            # 是否对底图做过编辑/裁切
    note: str = ""

    def __post_init__(self) -> None:
        self.approval_no = check_approval_no(self.approval_no)

    @property
    def text(self) -> str:
        parts = []
        if self.source:
            parts.append("底图：" + self.source)
        parts.append("审图号：" + self.approval_no)
        if self.note:
            parts.append(self.note)
        if self.edited:
            parts.append("底图经编辑，公开前需重新送审")
        return " · ".join(parts)


_DEFAULT: Optional[MapCompliance] = None


def set_default(value: Optional[Union[MapCompliance, str, dict]]) -> None:
    """设置全局默认合规信息；传 None 清空。"""
    global _DEFAULT
    if value is None:
        _DEFAULT = None
    elif isinstance(value, MapCompliance):
        _DEFAULT = value
    elif isinstance(value, dict):
        _DEFAULT = MapCompliance(**value)
    else:
        _DEFAULT = MapCompliance(str(value))


def current() -> Optional[MapCompliance]:
    return _DEFAULT


def is_china(country: object) -> bool:
    return str(country or "").strip().casefold() in _CHINA_KEYS


def add_map_compliance(ax, compliance: Optional[Union[MapCompliance, str]] = None,
                       *, x: float = 0.985, y: float = 0.055,
                       fontsize: Optional[float] = None,
                       color: str = "#3A3A3A",
                       box_alpha: float = 1.0):
    """在坐标区右下角画合规注记（带白底衬，不压数据）。

    注记会登记进 ``fig._mcm_extra``，避免 ``style.save`` 的 tight 裁剪切掉；
    并标记 ``_mcm_label_on_data``，审查器不会把它当"注释压数据"误报。
    """
    cfg = style.current()
    if compliance is True:
        compliance = current()
    comp = compliance if compliance is not None else current()
    if comp is None:
        raise ValueError("缺合规信息：传 MapCompliance('审图号') 或先 set_default()")
    if isinstance(comp, str):
        comp = MapCompliance(comp)

    fs = float(fontsize) if fontsize else max(8.0, cfg.base_size - 2.0)
    note = ax.text(
        x, y, comp.text, transform=ax.transAxes,
        ha="right", va="bottom", fontsize=fs, color=color, zorder=20,
        clip_on=False,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                  edgecolor="none", alpha=box_alpha),
    )
    note._mcm_label_on_data = True
    ax._mcm_compliance_note = note

    fig = ax.figure
    extra = getattr(fig, "_mcm_extra", None)
    if extra is None:
        extra = []
        fig._mcm_extra = extra
    if note not in extra:
        extra.append(note)
    return ax


def warn_natural_earth_china(country: object, custom_path: Optional[str] = None,
                             *, strict: bool = False) -> bool:
    """用随包 Natural Earth 画中国地图时提示合规风险；返回是否触发。"""
    if not is_china(country) or custom_path:
        return False
    msg = (
        "中国地图合规提示：当前使用随包 Natural Earth 边界，不满足正式发表要求。"
        "正式用图请从自然资源部标准地图服务 %s 下载标准底图，"
        "用 basemap_path/boundaries 指定，并在图上标注审图号；"
        "对底图做编辑（含放大、缩小、裁切）后公开前需重新送审。"
        % STANDARD_MAP_URL
    )
    if strict:
        raise RuntimeError(msg)
    warnings.warn(msg, UserWarning, stacklevel=3)
    return True
