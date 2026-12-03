# -*- coding: utf-8 -*-
"""兼容转发：真实实现在 mcmplot.tools.pdf_contact_sheet。

源码树命令 `python tools/pdf_contact_sheet.py ...` 仍然可用；
安装后请用 `mcmplot contact ...`。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mcmplot.tools import pdf_contact_sheet as _impl  # noqa: E402

# 把公开符号透出，兼容 `from figure_audit import audit_figure` 这类旧用法
for _k in dir(_impl):
    if not _k.startswith("__"):
        globals()[_k] = getattr(_impl, _k)

if __name__ == "__main__":
    _impl.main()
