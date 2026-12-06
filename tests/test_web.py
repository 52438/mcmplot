# -*- coding: utf-8 -*-
"""Web 工作台的契约测试。

三层分别覆盖：
* **配置层**：环境变量校验、通配符拒绝、密钥不出现在公开信息里。
* **服务层**：真实仓储（不 mock），列角色修正、参数白名单。
* **接口层**：TestClient 真实跑端点，验证状态码与错误结构。

FastAPI / uvicorn 未安装时整组跳过（Web 是可选依赖，不该拖垮核心回归）。
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pandas as pd

try:
    from fastapi.testclient import TestClient

    from mcmplot.web import create_app
    from mcmplot.web.config import (ConfigError, Settings, load_settings)
    from mcmplot.web.errors import BadRequest, LibraryError, NotFound
    from mcmplot.web.repository import SessionRepository
    from mcmplot.web.service import ChartService
    from mcmplot.web.roles import apply_overrides, detect_ordinal_time

    _WEB_AVAILABLE = True
except Exception as exc:          # pragma: no cover - 无 Web 依赖的环境
    _WEB_AVAILABLE = False
    _IMPORT_ERROR = exc


def _skip(msg):
    """未安装 Web 依赖时跳过（不算失败）。"""
    print("(skip) %s" % msg)
    return


CSV = (
    "year,region,sales,profit\n"
    "2020,East,120,30\n2020,West,95,18\n"
    "2021,East,140,42\n2021,West,101,22\n"
    "2022,East,155,48\n2022,West,110,29\n"
    "2023,East,168,55\n2023,West,118,33\n"
)


def _frame():
    import io
    return pd.read_csv(io.StringIO(CSV))


def _client(api_key=None):
    app = create_app(Settings(
        host="127.0.0.1", port=8765, api_key=api_key,
        cors_origins=["http://127.0.0.1:8765"]))
    return TestClient(app)


# ---------- 配置层 ----------

def test_config_requires_explicit_host():
    """未设 MCMPLOT_WEB_HOST 时必须报错——默认不监听任何地址。"""
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    old = os.environ.pop("MCMPLOT_WEB_HOST", None)
    try:
        load_settings()
    except ConfigError as exc:
        assert "MCMPLOT_WEB_HOST" in str(exc), str(exc)
    else:
        raise AssertionError("未设置 host 时应当抛 ConfigError")
    finally:
        if old is not None:
            os.environ["MCMPLOT_WEB_HOST"] = old


def test_config_rejects_wildcard_cors():
    """CORS 不允许通配符。"""
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    old = os.environ.get("MCMPLOT_WEB_CORS_ORIGINS")
    os.environ["MCMPLOT_WEB_HOST"] = "127.0.0.1"
    os.environ["MCMPLOT_WEB_CORS_ORIGINS"] = "*"
    try:
        load_settings()
    except ConfigError as exc:
        assert "通配符" in str(exc), str(exc)
    else:
        raise AssertionError("CORS 通配符应当被拒绝")
    finally:
        if old is None:
            os.environ.pop("MCMPLOT_WEB_CORS_ORIGINS", None)
        else:
            os.environ["MCMPLOT_WEB_CORS_ORIGINS"] = old


def test_config_never_exposes_api_key():
    """公开信息里不能出现密钥。"""
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    s = Settings(host="127.0.0.1", port=8765, api_key="super-secret",
                 cors_origins=["http://127.0.0.1:8765"])
    text = repr(s.public_dict())
    assert "super-secret" not in text, text
    assert s.requires_auth is True


# ---------- 服务层 ----------

def test_service_recommend_stores_recommendations():
    """推荐结果要留在会话里，渲染时才能复用带 DataFrame 的参数。"""
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    svc = ChartService(SessionRepository())
    session = svc.create_session("demo.csv", _frame())
    recs = svc.recommend(session, intent="compare", top=3)
    assert recs, "应当有推荐结果"
    for r in recs:
        assert r["name"] in session.recommendations
        assert isinstance(r["reason"], str) and r["reason"]
        assert "data" not in r["roles"], "不应把 DataFrame 实体传给前端"


def test_service_rejects_unknown_column_role():
    """越权列名必须被拒绝。"""
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    svc = ChartService(SessionRepository())
    session = svc.create_session("demo.csv", _frame())
    recs = svc.recommend(session, intent="trend", top=5)
    chart = recs[0]["name"]
    try:
        svc.render(session, chart=chart, roles={"x": "不存在的列"})
    except BadRequest as exc:
        assert "不在数据表中" in exc.message, exc.message
    else:
        raise AssertionError("越权列名应当被拒绝")


def test_service_rejects_non_role_parameter():
    """非"列名角色"的参数不允许从接口覆写（防 kwargs 注入）。"""
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    svc = ChartService(SessionRepository())
    session = svc.create_session("demo.csv", _frame())
    recs = svc.recommend(session, intent="trend", top=5)
    chart = recs[0]["name"]
    for bad in ("__class__", "fig_kind", "title", "dpi"):
        try:
            svc.render(session, chart=chart, roles={bad: "x"})
        except BadRequest as exc:
            assert "不允许" in exc.message, exc.message
        else:
            raise AssertionError("参数 %r 应当被拒绝" % bad)


def test_role_overrides_fix_year_column():
    """年份整数列被声明为时间轴后，推荐结果应当改变。"""
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    df = _frame()
    cands = detect_ordinal_time(list(df.columns), df)
    names = [c["column"] for c in cands]
    assert "year" in names, cands

    svc = ChartService(SessionRepository())
    session = svc.create_session("demo.csv", df)
    plain = svc.recommend(session, intent="trend", top=5)
    fixed = svc.recommend(session, intent="trend", top=5,
                          overrides={"year": "datetime"})
    assert session.notes.get("year"), session.notes
    # 修正后 line_band 应把 year 当 x 轴
    lb = next((r for r in fixed if r["name"] == "line_band"), None)
    assert lb is not None, [r["name"] for r in fixed]
    assert lb["roles"].get("x") == "year", lb["roles"]


def test_role_overrides_reject_bad_role():
    """非法角色名要明确报错。"""
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    try:
        apply_overrides(_frame(), {"year": "外星语"})
    except ValueError as exc:
        assert "datetime" in str(exc)
    else:
        raise AssertionError("非法角色应当被拒绝")


def test_role_overrides_reject_missing_column():
    """列名不存在要明确报错。"""
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    try:
        apply_overrides(_frame(), {"不存在": "datetime"})
    except ValueError as exc:
        assert "不在数据表中" in str(exc)
    else:
        raise AssertionError("不存在的列应当被拒绝")


# ---------- 接口层 ----------

def test_api_health_and_ready():
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    c = _client()
    r = c.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    r = c.get("/api/ready")
    assert r.status_code == 200
    assert r.json()["intents"] >= 17


def test_api_upload_and_profile():
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    c = _client()
    r = c.post("/api/sessions", files={"file": ("demo.csv", CSV.encode(), "text/csv")})
    assert r.status_code == 200, r.text
    data = r.json()
    sid = data["session_id"]
    assert data["profile"]["n_rows"] == 8
    assert "sales" in data["profile"]["numeric"]
    assert "region" in data["profile"]["categorical"]
    # 画像里绝不能出现原始数据
    assert "values" not in data["profile"]
    r = c.get("/api/sessions/%s/profile" % sid)
    assert r.status_code == 200


def test_api_upload_rejects_empty_and_bad_csv():
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    c = _client()
    r = c.post("/api/sessions", files={"file": ("empty.csv", b"", "text/csv")})
    assert r.status_code == 400, r.text
    assert r.json()["error"]["code"] == "bad_request"


def test_api_recommend_and_render():
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    c = _client()
    sid = c.post("/api/sessions",
                 files={"file": ("demo.csv", CSV.encode(), "text/csv")}
                 ).json()["session_id"]
    r = c.post("/api/sessions/%s/recommend?intent=trend&top=4" % sid,
               json={"overrides": {"year": "datetime"}})
    assert r.status_code == 200, r.text
    recs = r.json()["recommendations"]
    assert recs
    name = recs[0]["name"]
    r = c.post("/api/sessions/%s/render?chart=%s" % (sid, name), json={})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["chart"] == name
    assert isinstance(body["findings"], list)
    # 图片能真的取到
    r = c.get(body["png_url"])
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert len(r.content) > 1000
    r = c.get(body["pdf_url"])
    assert r.status_code == 200
    assert r.content[:4] == b"%PDF", "PDF 头不对"


def test_api_errors_have_stable_shape():
    """错误响应结构固定：{error:{code,message}}。"""
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    c = _client()
    r = c.get("/api/sessions/不存在会话/profile")
    assert r.status_code == 404
    payload = r.json()
    assert set(payload) == {"error"}
    assert set(payload["error"]) >= {"code", "message"}
    assert payload["error"]["code"] == "not_found"
    assert "过期" in payload["error"]["message"]


def test_api_requires_api_key_when_configured():
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    c = _client(api_key="secret123")
    r = c.post("/api/sessions",
               files={"file": ("demo.csv", CSV.encode(), "text/csv")})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthorized"
    r = c.post("/api/sessions",
               files={"file": ("demo.csv", CSV.encode(), "text/csv")},
               headers={"X-API-Key": "secret123"})
    assert r.status_code == 200
    # 健康检查不鉴权（探针要能匿名访问）
    assert c.get("/api/health").status_code == 200


def test_api_sets_security_headers_and_request_id():
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    c = _client()
    r = c.get("/api/health", headers={"X-Request-ID": "abc-123"})
    assert r.headers.get("X-Request-ID") == "abc-123"
    assert r.headers.get("X-Content-Type-Options") == "nosniff"
    assert "X-Frame-Options" in r.headers


def test_api_delete_session():
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    c = _client()
    sid = c.post("/api/sessions",
                 files={"file": ("demo.csv", CSV.encode(), "text/csv")}
                 ).json()["session_id"]
    assert c.delete("/api/sessions/%s" % sid).status_code == 200
    assert c.get("/api/sessions/%s/profile" % sid).status_code == 404


def test_api_intents_lists_all():
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    c = _client()
    r = c.get("/api/intents")
    assert r.status_code == 200
    names = [x["name"] for x in r.json()]
    assert "compare" in names and "trend" in names
    assert len(names) >= 17


def test_web_package_is_importable_without_fastapi():
    """Web 是**可选层**：没装 fastapi 时 `import mcmplot.web` 仍要成功。

    否则 `mcmplot.cli` 的其它子命令会被一起拖垮——用户在没装 Web 依赖的
    机器上跑 `mcmplot audit` 就该正常工作。
    """
    import subprocess
    import sys as _sys

    code = """
import sys
from importlib.abc import MetaPathFinder
BLOCKED = {'fastapi', 'uvicorn', 'starlette'}

class Blocker(MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in BLOCKED:
            raise ImportError('blocked: %s' % name)
        return None

sys.meta_path.insert(0, Blocker())
for m in list(sys.modules):
    if m.split('.')[0] in BLOCKED:
        del sys.modules[m]

try:
    import mcmplot.web as w
except Exception as exc:
    print('IMPORT_FAIL', type(exc).__name__, exc)
    raise SystemExit(1)

# 缺依赖时 create_app 要给可执行提示，而不是裸 ImportError
try:
    w.create_app()
except ImportError as exc:
    msg = str(exc)
    if 'mcmplot[web]' not in msg:
        print('BAD_MSG', msg)
        raise SystemExit(2)
    print('OK', msg)
    raise SystemExit(0)
except Exception as exc:
    print('WRONG_EXC', type(exc).__name__, exc)
    raise SystemExit(3)
print('NO_RAISE')
raise SystemExit(4)
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([_sys.executable, "-c", code], capture_output=True,
                       text=True, cwd=ROOT, env=env)
    out = (r.stdout + r.stderr).strip()
    assert r.returncode == 0, out
    assert "OK" in out, out


# ---------- 图集装配 ----------

def _book_session(c):
    """建一个已经渲染好两张图的会话。"""
    sid = c.post("/api/sessions",
                 files={"file": ("demo.csv", CSV.encode(), "text/csv")}
                 ).json()["session_id"]
    c.post("/api/sessions/%s/recommend?intent=trend&top=8" % sid,
           json={"overrides": {"year": "datetime"}})
    c.post("/api/sessions/%s/recommend?intent=compare&top=8" % sid, json={})
    for name, roles in (("line_band", {"x": "year", "y": "sales",
                                       "hue": "region"}),
                        ("grouped_bar", {"x": "region", "y": "sales"})):
        r = c.post("/api/sessions/%s/render?chart=%s" % (sid, name),
                   json={"roles": roles})
        assert r.status_code == 200, (name, r.text)
    return sid


def test_book_requires_rendered_chart():
    """图集只能引用会话里已渲染的图，杜绝任意路径注入。"""
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    c = _client()
    sid = c.post("/api/sessions",
                 files={"file": ("d.csv", CSV.encode(), "text/csv")}
                 ).json()["session_id"]
    r = c.post("/api/sessions/%s/figurebook/add?chart=line_band" % sid,
               json={"caption": "未渲染"})
    assert r.status_code == 404
    assert "尚未渲染" in r.json()["error"]["message"]


def test_book_numbering_and_escaping():
    """装配后编号连续，caption 与标题都过 tex_escape，且不双编号。"""
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    c = _client()
    sid = _book_session(c)
    for name in ("line_band", "grouped_bar"):
        r = c.post("/api/sessions/%s/figurebook/add?chart=%s" % (sid, name),
                   json={"caption": "增长 25% & 成本_" + name})
        assert r.status_code == 200, r.text
        assert r.json()["label"], r.json()

    r = c.post("/api/sessions/%s/figurebook/build?language=cn" % sid,
               json={"title": "销售报告 & 2026", "author": "峻赫",
                     "abstract": "摘要_含特殊字符%"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert [e["number"] for e in body["entries"]] == [1, 2]
    assert body["check"]["ok"], body["check"]
    assert "图 1:" in body["captions"][0]
    assert r"25\%" in body["captions"][0]
    assert r"\&" in body["captions"][0]

    frag = c.get("/api/sessions/%s/figurebook/fragment.tex" % sid)
    assert frag.status_code == 200
    assert r"\begin{figure}" in frag.text
    # P4 硬约束：ctexart 自动排"图 N："，caption 里不许手写编号
    assert r"\caption{图 " not in frag.text
    # 关键：\\includegraphics 必须是相对文件名，不能是服务端临时目录的
    # 绝对路径——否则用户下载后粘进自己的论文必然 File not found。
    m = __import__("re").search(
        r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", frag.text)
    assert m is not None, frag.text
    ref = m.group(1)
    assert not os.path.isabs(ref), ref
    assert "/" not in ref and "\\" not in ref, ref
    assert ref.endswith(".pdf"), ref

    doc = c.get("/api/sessions/%s/figurebook/document.tex" % sid)
    assert doc.status_code == 200
    assert r"销售报告 \& 2026" in doc.text
    assert r"特殊字符\%" in doc.text


def test_book_duplicate_and_bad_params():
    """重复加入、非法标签、非法 width、未渲染图都要明确拒绝。"""
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    c = _client()
    sid = _book_session(c)
    base = "/api/sessions/%s/figurebook/add?chart=line_band" % sid
    assert c.post(base, json={"caption": "甲"}).status_code == 200
    assert c.post(base, json={"caption": "乙"}).status_code == 400
    r = c.post("/api/sessions/%s/figurebook/add?chart=grouped_bar" % sid,
               json={"caption": "丙", "label": "bad label!"})
    assert r.status_code == 400
    assert "标签只能含" in r.json()["error"]["message"]
    r = c.post("/api/sessions/%s/figurebook/add?chart=grouped_bar" % sid,
               json={"caption": "丁", "width": 99})
    assert r.status_code == 400
    assert "width" in r.json()["error"]["message"]


def test_book_remove_and_reorder():
    """移除与重排都要生效，编号跟着变。"""
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    c = _client()
    sid = _book_session(c)
    for name in ("line_band", "grouped_bar"):
        c.post("/api/sessions/%s/figurebook/add?chart=%s" % (sid, name),
               json={"caption": name})
    r = c.post("/api/sessions/%s/figurebook/reorder" % sid,
               json={"charts": ["grouped_bar", "line_band"]})
    assert r.status_code == 200
    assert [e["chart"] for e in r.json()["entries"]] == ["grouped_bar", "line_band"]
    r = c.post("/api/sessions/%s/figurebook/remove?chart=grouped_bar" % sid)
    assert r.status_code == 200
    assert r.json()["n_figures"] == 1
    r = c.get("/api/sessions/%s/figurebook" % sid)
    assert len(r.json()["entries"]) == 1


def test_book_compile_and_pdf():
    """编译成功时 PDF 可下载；引擎缺失时报可执行提示而非 500。"""
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    c = _client()
    sid = _book_session(c)
    c.post("/api/sessions/%s/figurebook/add?chart=line_band" % sid,
           json={"caption": "趋势"})
    c.post("/api/sessions/%s/figurebook/build?language=cn" % sid,
           json={"title": "报告"})
    r = c.post("/api/sessions/%s/figurebook/compile" % sid)
    assert r.status_code == 200, r.text
    body = r.json()
    if body["ok"]:
        pdf = c.get(body["pdf_url"])
        assert pdf.status_code == 200
        assert pdf.content[:4] == b"%PDF"
    else:
        # 没装 LaTeX 引擎也必须给可执行的说明，不能是 500
        assert "xelatex" in body["error"] or "MCM_LATEX_BIN" in body["error"]


def test_book_empty_guard():
    """空图集不许装配，也不许下载。"""
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    c = _client()
    sid = c.post("/api/sessions",
                 files={"file": ("d.csv", CSV.encode(), "text/csv")}
                 ).json()["session_id"]
    r = c.post("/api/sessions/%s/figurebook/build" % sid, json={})
    assert r.status_code == 400
    assert "图集为空" in r.json()["error"]["message"]
    r = c.get("/api/sessions/%s/figurebook/fragment.tex" % sid)
    assert r.status_code == 404


def test_static_assets_are_served():
    """前端静态资源必须真的能取到——否则页面脚本全挂、交互全失效。

    这条曾漏测：``app.mount`` 收到的是类而不是 StaticFiles 实例，
    静态资源全 500，但 API 测试全绿，一度以为前端没问题。
    """
    if not _WEB_AVAILABLE:
        return _skip("未安装 fastapi")
    c = _client()
    r = c.get("/")
    assert r.status_code == 200, r.text
    assert "图型工作台" in r.text
    for path in ("/static/app.js", "/static/styles.css"):
        r = c.get(path)
        assert r.status_code == 200, (path, r.text[:200])
        assert len(r.content) > 500, (path, len(r.content))
        assert "no-store" in r.headers.get("cache-control", ""), path
