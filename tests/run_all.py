# -*- coding: utf-8 -*-
"""统一回归入口：一条命令跑完 tests/ 下全部测试，不依赖 pytest。

背景：本机 Python 3.13 没有 pytest，此前三套测试要分别手敲命令，
换人接手极易漏跑。本脚本自动发现 ``tests/test_*.py`` 里的 ``test_*`` 函数，
逐个执行并汇总，任何一条失败即非零退出，可直接接 CI。

用法：
    python tests/run_all.py                 # 全量
    python tests/run_all.py --list          # 只列清单
    python tests/run_all.py --only spatial  # 只跑名字含 spatial 的模块/用例
    python tests/run_all.py --fail-fast     # 首个失败即停

装了 pytest 的话 ``pytest tests`` 同样能收集这些函数，两种入口等价。
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.join(ROOT, "tests")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def discover(only: str = ""):
    """返回 [(模块名, 用例名, 可调用)]，按文件名与函数定义顺序排列。"""
    items = []
    for fname in sorted(os.listdir(TESTS)):
        if not (fname.startswith("test_") and fname.endswith(".py")):
            continue
        mod_name = fname[:-3]
        if only and only not in mod_name:
            # 模块名不匹配时仍加载，允许 --only 命中单个用例名
            pass
        spec = importlib.util.spec_from_file_location(
            mod_name, os.path.join(TESTS, fname))
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        for attr in vars(module):
            if not attr.startswith("test_"):
                continue
            fn = getattr(module, attr)
            if not callable(fn):
                continue
            if only and only not in mod_name and only not in attr:
                continue
            items.append((mod_name, attr, fn))
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description="mcmplot 统一回归入口")
    ap.add_argument("--only", default="", help="按模块名或用例名过滤")
    ap.add_argument("--list", action="store_true", help="只列出用例，不执行")
    ap.add_argument("--fail-fast", action="store_true", help="首个失败即停止")
    args = ap.parse_args()

    items = discover(args.only)
    if args.list:
        for mod, name, _ in items:
            print("%s::%s" % (mod, name))
        print("%d tests" % len(items))
        return 0
    if not items:
        print("[FAIL] 没有发现任何测试用例（--only 过滤过窄？）")
        return 1

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    failed = []
    t0 = time.time()
    current = None
    for mod, name, fn in items:
        if mod != current:
            print("\n--- %s ---" % mod)
            current = mod
        try:
            fn()
        except Exception:
            failed.append((mod, name))
            print("[FAIL] %s::%s" % (mod, name))
            traceback.print_exc()
            if args.fail_fast:
                break
        else:
            print("[ OK ] %s" % name)
        finally:
            plt.close("all")

    dt = time.time() - t0
    print("\n%d tests | %d passed | %d failed | %.1fs"
          % (len(items), len(items) - len(failed), len(failed), dt))
    if failed:
        for mod, name in failed:
            print("  failed: %s::%s" % (mod, name))
        return 1
    print("all tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())