# -*- coding: utf-8 -*-
"""兼容转发：真实实现在 mcmplot.tools.check_docs。

源码树命令 `python tools/check_docs.py` 仍然可用；安装后请用 `mcmplot docs`。

本文件此前是一份独立副本，硬编码了旧口径（59 图型 / 83 PNG），与包内实现
长期漂移——校验器自己成了第二个事实源。现统一为薄包装，口径只有一处。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mcmplot.tools import check_docs as _impl  # noqa: E402

for _k in dir(_impl):
    if not _k.startswith("__"):
        globals()[_k] = getattr(_impl, _k)

if __name__ == "__main__":
    _impl.main()
