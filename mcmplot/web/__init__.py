# -*- coding: utf-8 -*-
"""mcmplot Web 工作台。

把 mcmplot 的核心能力开放成可交互界面：
**上传数据 → 看数据画像 → 按意图推荐图型 → 出图 → 图层级体检 → 下载 PDF/PNG**。

这是一个**本地单机**工具：数据只存在于服务进程内存中，进程退出即清空。
默认监听 ``127.0.0.1``，且不设默认值——必须显式通过环境变量指定，
避免误绑到 ``0.0.0.0`` 把接口暴露到内网。

启动
----
::

    export MCMPLOT_WEB_HOST=127.0.0.1
    python -m mcmplot.web          # 或 mcmplot web

依赖 FastAPI 与 uvicorn（``pip install "mcmplot[web]"``）。
FastAPI/uvicorn **不进入核心依赖**——绘图库本身不需要 Web 栈。
"""
from __future__ import annotations

from .app import create_app, run
from .config import ConfigError, Settings, load_settings
from .errors import (BadRequest, Conflict, LibraryError, NotFound,
                     PayloadTooLarge, Unauthorized, WebError)

__all__ = [
    "create_app", "run", "load_settings", "Settings", "ConfigError",
    "WebError", "BadRequest", "NotFound", "Unauthorized",
    "PayloadTooLarge", "Conflict", "LibraryError",
]


def main(argv=None) -> None:
    """``python -m mcmplot.web`` 入口。"""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="mcmplot web",
        description="启动 mcmplot Web 工作台")
    parser.add_argument("--host", default=None,
                        help="监听地址（默认读 MCMPLOT_WEB_HOST）")
    parser.add_argument("--port", type=int, default=None,
                        help="监听端口（默认读 MCMPLOT_WEB_PORT）")
    parser.add_argument("--print-env", action="store_true",
                        help="打印环境变量清单后退出")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.print_env:
        from .config import ENV_VARS
        width = max(len(k) for k, _, _ in ENV_VARS)
        for key, default, desc in ENV_VARS:
            print("%-*s  默认 %-34s  %s" % (width, key, default, desc))
        return

    if args.host:
        import os
        os.environ["MCMPLOT_WEB_HOST"] = args.host
    if args.port:
        import os
        os.environ["MCMPLOT_WEB_PORT"] = str(args.port)

    try:
        run(host=args.host, port=args.port)
    except ConfigError as exc:
        sys.stderr.write("配置错误：%s\n" % exc)
        raise SystemExit(2)
    except ImportError as exc:
        sys.stderr.write(
            "缺少 Web 依赖：pip install \"mcmplot[web]\"\n"
            "（fastapi / uvicorn / python-multipart）\n")
        raise SystemExit(3)


if __name__ == "__main__":
    main()
