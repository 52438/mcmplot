# -*- coding: utf-8 -*-
"""文档一致性校验器的自测。

背景：check_docs 曾是"README 说全过、自己却跑不过"的典型——
模块清单漏了 dynamic/uncertainty，图型数与 PNG 总数还停在 43/67，
所以 59 图型的版本一上线它必然报错，而没有任何测试盯着它。
本测试把它变成回归项：只要源码或产物变了而清单没跟上，这里先红。
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "mcmplot", "tools"))

import check_docs  # noqa: E402


def test_counts_cover_all_chart_modules():
    """计数必须覆盖全部含图型函数的模块，漏一个模块就会少数 4–9 个。"""
    assert check_docs.count_charts() == check_docs.EXPECTED_CHARTS
    assert check_docs.EXPECTED_CHARTS >= 50, "清单本身就是旧的，先更新 EXPECTED_CHARTS"


def test_docs_are_consistent():
    """README / SKILL 的当前口径必须与源码、示例产物一致。"""
    problems = check_docs.check()
    assert problems == [], "文档与源码不一致:\n" + "\n".join(problems)


def test_png_total_matches_expected_dirs():
    """示例图总数由十组示例目录构成，辅助产物目录不得计入。"""
    pngs = check_docs.count_pngs()
    assert sum(pngs.values()) == check_docs.EXPECTED_PNG_TOTAL


def test_missing_optional_doc_is_not_a_problem():
    """仓库外的 SKILL.md 缺席不算不一致。

    SKILL.md 位于 workspace 的 .workbuddy/ 下，不在本仓库内；CI 单独
    checkout 仓库时它不存在。早先把它当必需文档，CI 首次运行直接红在
    "文档缺失" 上——那是校验器的口径错，不是文档不一致。
    """
    import os
    skill = check_docs.DOCS[1]
    assert skill in check_docs.DOCS_OPTIONAL
    real_exists = check_docs.os.path.exists

    def _fake(p):
        if os.path.normcase(str(p)) == os.path.normcase(skill):
            return False
        return real_exists(p)

    check_docs.os.path.exists = _fake
    try:
        problems = check_docs.check()
    finally:
        check_docs.os.path.exists = real_exists
    assert problems == [], "仓库外文档缺席不该报错：\n" + "\n".join(problems)
