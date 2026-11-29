"""证据出处的一行标签。问答、报告、前端三处必须同一个口径。

为什么单独一个模块：`answer.build_context` 和 `report.build_pool` 各自拼
`《{doc_id}》P{page}` 拼了两遍，网页来源一进来就两边都要改——
改一处漏一处的结果是「问答里角标写着网络来源，报告里写成《网络来源》P0」，
读者会以为那是某份叫《网络来源》的年报第 0 页。

网页证据和 PDF 证据的差别是**结构性的**，不是措辞问题：
PDF 有书名和页码（可回第 37 页），网页没有页码、只有发布者和发布日期。
所以标签也必须换形状：`《x》P37` → `网络来源·媒体·日期`。
"""

from __future__ import annotations


def head(c: dict, n: int | None = None) -> str:
    """证据块的标题行。n 是引用编号，None 时不带编号（用于纯展示）。"""
    prefix = f"[{n}] " if n is not None else ""
    if c.get("kind") == "web":
        # 第一行是「标题（日期）」，正文从第二行开始
        title = (c.get("text") or "").split("\n", 1)[0].strip()[:60]
        head_line = (f"【网络来源·{c.get('media') or '网页'}·"
                     f"{c.get('date') or '日期不详'}】")
        return f"{prefix}{head_line}{title}"
    return (f"{prefix}《{c.get('doc_id')}》P{c.get('page')} · "
            f"{c.get('section') or '正文'}")


def short(c: dict) -> str:
    """不带编号的短标签，给前端/来源列表用。"""
    if c.get("kind") == "web":
        return f"网络来源 · {c.get('media') or '网页'} · {c.get('date') or '日期不详'}"
    return f"《{c.get('doc_id')}》P{c.get('page')}"
