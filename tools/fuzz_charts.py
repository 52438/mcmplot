# -*- coding: utf-8 -*-
"""兼容转发：真实实现在 mcmplot.tools.fuzz_charts。

源码树命令 `python tools/fuzz_charts.py` 仍然可用；
保持薄转发，避免出现第二份实现。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mcmplot.tools import fuzz_charts as _impl  # noqa: E402

if __name__ == "__main__":
    _impl.main()
