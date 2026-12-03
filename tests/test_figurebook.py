# -*- coding: utf-8 -*-
"""P4 图集装配与引用体检契约测试。

关注三件事：
1. **编号与 label 稳定**——装配顺序即编号，显式 label 冲突必须报错；
2. **体检不假阳性/假阴性**——自动图表索引段默认剔除，手写编号错位能抓到；
3. **与 latex.py 兼容**——registry 产出的 spec 能直接喂给 build_paper。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mcmplot.figurebook import (FigureRegistry, check_tex_figures,
                                find_figure_refs, strip_generated_index)
from mcmplot.latex import FigureSpec, build_paper


def test_numbering_and_label_uniqueness():
    reg = FigureRegistry()
    a = reg.add("a.pdf", "First result")
    b = reg.add("b.pdf", "Second result")
    c = reg.add("c.pdf", "First result")
    assert [e.number for e in reg] == [1, 2, 3]
    assert [e.label for e in reg] == ["first-result", "second-result",
                                     "first-result-2"]
    assert [a.ref, b.ref, c.ref] == ["fig:first-result", "fig:second-result",
                                    "fig:first-result-2"]
    try:
        reg.add("d.pdf", "Another", label="first-result")
    except ValueError:
        pass
    else:
        raise AssertionError("显式 label 重复必须报错，不能静默改名")


def test_tex_fragment_caption_has_no_manual_number():
    reg = FigureRegistry()
    reg.add("a.pdf", "增长 25% 的分布", label="growth")
    fragment = reg.tex_fragment()
    assert r"\begin{figure}[htbp]" in fragment
    assert r"\caption{增长 25\% 的分布}" in fragment
    assert "Figure 1:" not in fragment
    assert reg.captions()[0] == "Figure 1: 增长 25\\% 的分布"
    assert r"\label{fig:growth}" in fragment
    assert r"\includegraphics[width=0.85\linewidth]{a.pdf}" in fragment


def test_chinese_prefix_and_custom_format():
    cn = FigureRegistry(language="cn")
    cn.add("a.pdf", "敏感性分析")
    assert cn.captions()[0] == "图 1: 敏感性分析"
    assert r"\caption{敏感性分析}" in cn.tex_fragment()
    custom = FigureRegistry(prefix="Panel", caption_fmt="{prefix}-{number} {caption}")
    custom.add("a.pdf", "Alpha")
    assert custom.captions()[0] == "Panel-1 Alpha"
    assert r"\caption{Alpha}" in custom.tex_fragment()


def test_specs_feed_build_paper():
    reg = FigureRegistry()
    for name in ("one", "two", "three"):
        reg.add(f"{name}.pdf", f"Caption of {name}", label=name)
    tex = build_paper("T", "A", "Abs", figures=reg.to_specs(),
                      sections={"正文": r"见图~\ref{fig:one}。"},
                      append_index=False)
    for name in ("one", "two", "three"):
        assert f"\\label{{fig:{name}}}" in tex
    assert r"\caption{Caption of three}" in tex
    assert "Figure 3:" not in tex
    assert "图表索引" not in tex


def test_unreferenced_and_unknown_refs():
    tex = (r"\begin{figure}\caption{Figure 1: A}\label{fig:a}\end{figure}"
           "\n"
           r"\begin{figure}\caption{Figure 2: B}\label{fig:b}\end{figure}"
           "\n正文 " + r"\ref{fig:a} 与 \ref{fig:ghost}。")
    report = check_tex_figures(tex)
    assert report["unreferenced"] == ["fig:b"]
    assert report["unknown_refs"] == ["fig:ghost"]
    assert report["figure_count"] == 2
    assert not report["ok"]
    assert find_figure_refs(r"\ref{fig:a}, \cref{fig:b,c}") == ["a", "b", "c"]


def test_generated_index_is_ignored_by_default():
    reg = FigureRegistry()
    reg.add("a.pdf", "Alpha", label="a")
    reg.add("b.pdf", "Beta", label="b")
    tex = build_paper("T", "A", "Abs", figures=reg.to_specs(),
                      sections={"正文": "本节不引用任何图。"}, append_index=True)
    strict = check_tex_figures(tex)
    assert strict["unreferenced"] == ["fig:a", "fig:b"]
    assert "图表索引" not in strip_generated_index(tex)
    loose = check_tex_figures(tex, ignore_index=False)
    assert loose["unreferenced"] == []
    assert loose["ok"]  # 索引段把所有图都"引用"了 —— 正是要剔除的假阴性


def test_numbering_mismatch_detected():
    tex = (r"\begin{figure}\caption{图 1: A}\label{fig:a}\end{figure}"
           "\n"
           r"\begin{figure}\caption{图 7: B}\label{fig:b}\end{figure}"
           "\n" + r"\ref{fig:a} \ref{fig:b}")
    report = check_tex_figures(tex)
    assert len(report["numbering_mismatch"]) == 1
    assert report["numbering_mismatch"][0]["position"] == 2
    assert report["numbering_mismatch"][0]["written"] == 7
    assert not report["ok"]


def test_json_roundtrip_preserves_fragment():
    with tempfile.TemporaryDirectory() as tmp:
        reg = FigureRegistry(language="cn")
        reg.add("a.pdf", "甲", label="alpha")
        reg.add("b.pdf", "乙 %", label="beta")
        path = reg.to_json(os.path.join(tmp, "registry.json"))
        restored = FigureRegistry.from_json(path)
        assert [e.number for e in restored] == [1, 2]
        assert [e.label for e in restored] == ["alpha", "beta"]
        assert restored[1].caption == "乙 %"
        assert restored.prefix == "图 "
        assert restored.captions()[1] == "图 2: 乙 \\%"
        assert r"\caption{乙 \%}" in restored.tex_fragment()
        # 相对文件名必须原样保留，否则 fragment 会带上盘符导致 LaTeX 编译失败
        assert restored[0].pdf == "a.pdf"
        assert restored.tex_fragment() == reg.tex_fragment()


def test_registry_check_cross_diff():
    reg = FigureRegistry()
    for name in ("one", "two", "three"):
        reg.add(f"{name}.pdf", f"Caption {name}", label=name)
    tex = build_paper(
        "T", "A", "Abs", figures=reg.to_specs(indices=[1, 2]),
        sections={"正文": r"\ref{fig:one} \ref{fig:two}"}, append_index=False)
    report = reg.check(tex)
    assert report["missing_from_tex"] == ["fig:three"]
    assert report["extra_in_tex"] == []
    assert report["unreferenced"] == []
    assert not report["ok"]


def test_add_spec_keeps_preescaped_caption():
    spec = FigureSpec(pdf="x.pdf", caption=r"带 $x^2$ 的标题", label="math")
    reg = FigureRegistry()
    reg.add_spec(spec)
    assert r"\caption{带 $x^2$ 的标题}" in reg.tex_fragment()


def test_no_double_number_in_ctex_paper():
    """ctexart 会自动排"图 N："，装配层不能再手写编号。"""
    reg = FigureRegistry(language="cn")
    reg.add("a.pdf", "敏感性分析", label="sens")
    tex = build_paper("T", "A", "Abs", language="cn",
                      figures=reg.to_specs(), append_index=False)
    assert r"\caption{敏感性分析}" in tex
    assert "图 1:" not in tex
    assert reg.captions() == ["图 1: 敏感性分析"]


def test_windows_path_normalized_for_latex():
    reg = FigureRegistry()
    reg.add(r"C:\paper\figures\a.pdf", "Alpha", label="alpha")
    assert "C:/paper/figures/a.pdf" in reg.tex_fragment()


def test_cli_reports_and_strict_exit():
    with tempfile.TemporaryDirectory() as tmp:
        tex_path = os.path.join(tmp, "paper.tex")
        with open(tex_path, "w", encoding="utf-8") as fh:
            fh.write(r"\begin{figure}\caption{Figure 1: A}\label{fig:a}\end{figure}"
                     "\n正文无引用。")
        base = [sys.executable, "-m", "mcmplot.cli", "figures", tex_path, "--json"]
        loose = subprocess.run(base, cwd=ROOT, capture_output=True, text=True)
        assert loose.returncode == 0, loose.stderr
        data = json.loads(loose.stdout)
        assert data["unreferenced"] == ["fig:a"]
        strict = subprocess.run(base + ["--strict"], cwd=ROOT,
                                capture_output=True, text=True)
        assert strict.returncode == 1
