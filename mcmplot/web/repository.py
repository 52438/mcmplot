# -*- coding: utf-8 -*-
"""仓储层：内存会话存储。

为什么用内存
------------
会话里存的是**上传的原始数据表**，它只服务于"这一轮推荐与出图"。
落盘会引入清理责任与隐私面（竞赛数据通常也不宜长期留存在服务器上），
内存 + TTL 过期已经够用，且进程退出即清空。

并发安全
--------
FastAPI 的同步端点跑在线程池里，本模块用 ``threading.Lock`` 保护
字典结构；临界区只做取/放，不做耗时渲染。
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..charts.recommend import FrameProfile, Recommendation
from .errors import Conflict, NotFound

__all__ = ["Session", "SessionRepository", "get_repository"]


@dataclass
class Session:
    """一个会话：上传的数据 + 画像 + 已生成的推荐。"""

    id: str
    filename: str
    frame: Any                     # pandas.DataFrame，服务端持有，不外传
    profile: FrameProfile
    created_at: float = field(default_factory=time.time)
    touched_at: float = field(default_factory=time.time)
    # 图表名 → 该图型在本次会话下的推荐（保留 Recommendation 实例，
    # 因为 args 里带着真实的 DataFrame，HTTP 边界不传实体）
    recommendations: Dict[str, Recommendation] = field(default_factory=dict)
    # 已渲染的图：图型名 → {png: bytes, pdf: bytes, findings: [...]}
    renders: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # 用户声明的列角色修正说明（如 {"year": "已按 year 解析为时间轴"}）
    notes: Dict[str, str] = field(default_factory=dict)
    # 图集装配（已选的图 + LaTeX 产物目录）；延迟创建，删除会话时清理
    book: Any = None

    @property
    def figurebook(self):
        if self.book is None:
            from .figurebook import FigureBook
            self.book = FigureBook(self.id)
        return self.book
    # 修正后的数据表：推荐与渲染必须用同一份，否则会出现
    # "推荐说 x=year、渲染却按原表画"的不一致
    working_frame: Any = None

    def touch(self) -> None:
        self.touched_at = time.time()

    def age(self) -> float:
        return time.time() - self.touched_at

    def public_profile(self) -> Dict[str, Any]:
        """可安全下发给前端的画像（不含原始数据）。"""
        p = self.profile
        return {
            "session_id": self.id,
            "filename": self.filename,
            "n_rows": p.n_rows,
            "n_cols": p.n_cols,
            "columns": list(p.columns),
            "numeric": list(p.numeric),
            "categorical": list(p.categorical),
            "datetime": list(p.datetime),
            "lon": p.lon,
            "lat": p.lat,
            "id_like": list(p.id_like),
            "cardinality": dict(p.cardinality),
            "has_negative": dict(p.has_negative),
            "monotonic_time": p.monotonic_time,
        }


class SessionRepository:
    """带 TTL 与容量上限的会话仓储。"""

    def __init__(self, ttl: int = 3600, max_sessions: int = 32):
        self._ttl = float(ttl)
        self._max = int(max_sessions)
        self._items: Dict[str, Session] = {}
        self._lock = threading.Lock()

    def _purge_expired(self) -> None:
        now = time.time()
        for sid in [k for k, v in self._items.items()
                    if now - v.touched_at > self._ttl]:
            session = self._items.pop(sid, None)
            if session is not None and session.book is not None:
                session.book.cleanup()

    def create(self, filename: str, frame: Any, profile: FrameProfile) -> Session:
        self._purge_expired()
        with self._lock:
            if len(self._items) >= self._max:
                # 淘汰最久未访问的一个
                oldest = min(self._items.values(), key=lambda s: s.touched_at)
                self._items.pop(oldest.id, None)
                if oldest.book is not None:
                    oldest.book.cleanup()
            sid = uuid.uuid4().hex[:12]
            session = Session(id=sid, filename=filename, frame=frame,
                              profile=profile)
            self._items[sid] = session
            return session

    def get(self, session_id: str) -> Session:
        self._purge_expired()
        with self._lock:
            session = self._items.get(session_id)
        if session is None:
            raise NotFound(
                "会话不存在或已过期，请重新上传数据；"
                "会话有效期为 %d 秒" % int(self._ttl))
        session.touch()
        return session

    def put(self, session: Session) -> None:
        with self._lock:
            self._items[session.id] = session

    def delete(self, session_id: str) -> None:
        with self._lock:
            session = self._items.pop(session_id, None)
        if session is not None and session.book is not None:
            session.book.cleanup()

    def count(self) -> int:
        with self._lock:
            return len(self._items)

    def purge(self) -> None:
        with self._lock:
            sessions = list(self._items.values())
            self._items.clear()
        for session in sessions:
            if session.book is not None:
                session.book.cleanup()

    def list_ids(self) -> List[str]:
        with self._lock:
            return list(self._items.keys())


_repo: Optional[SessionRepository] = None
_repo_lock = threading.Lock()


def get_repository(ttl: int = 3600, max_sessions: int = 32) -> SessionRepository:
    """进程级单例仓储。"""
    global _repo
    if _repo is None:
        with _repo_lock:
            if _repo is None:
                _repo = SessionRepository(ttl=ttl, max_sessions=max_sessions)
    return _repo


def reset_repository() -> None:
    """测试用：清空单例仓储。"""
    global _repo
    with _repo_lock:
        if _repo is not None:
            _repo.purge()
