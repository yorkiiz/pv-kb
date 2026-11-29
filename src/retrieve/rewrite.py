"""查询归一：把用户口语里的简称补全为文档中的全称。

【为什么需要这一步】
下游有三处都用「全称 in query」做子串匹配，用户说简称时三处会同时失配：

    router.route()              → companies 为空 → 掉进最泛的 hybrid 分支
    graph_rag.link()            → 实体列表为空 → 图谱整条路失效
    hybrid.feature_rerank()     → w_doc 公司命中特征归零

一处归一，三处同时受益。

【光伏版的两处调整】
1. 后缀表换成 绿能/股份/电源/科技/光能/能源，能自动推导隆基、通威、晶澳、天合、大全。
2. TCL中环 剥不出短名（「中环」不是后缀），必须走别名表。
   反过来「阳光」是高频日常词，必须加消歧守卫，否则「阳光充足的地区」会被
   改写成「阳光电源充足的地区」——这是规则归一最典型的误伤。
"""

from __future__ import annotations

import re

from src.index.kg_pv import CORE_COMPANIES

CORP_SUFFIX_WORDS = ("绿能", "股份", "电源", "科技", "光能", "能源", "材料",
                     "集团", "控股", "有限公司")
CORP_SUFFIX = re.compile(r"(?:" + "|".join(CORP_SUFFIX_WORDS) + r")$")

# 剥后缀推不出来的，手工补
ALIAS = {
    "TCL中环": ["中环", "TCL"],
    "隆基绿能": ["隆基股份"],
}

# 短名本身是日常用语，看到这些后文说明不是指公司
AMBIGUOUS = {
    "阳光": ("充足", "明媚", "直射", "照射", "辐照", "资源", "房", "下", "好的"),
    "大全": ("套", "书"),
    "天合": (),
}


def short_name(full: str) -> str:
    """隆基绿能 → 隆基；通威股份 → 通威。"""
    return CORP_SUFFIX.sub("", full)


def candidates(full: str) -> list[str]:
    out = [short_name(full)] + ALIAS.get(full, [])
    seen, res = set(), []
    for c in out:
        if c and c != full and c not in seen and len(c) >= 2:
            seen.add(c)
            res.append(c)
    return res


def normalize(query: str, companies: list[str] | None = None) -> dict:
    """把 query 里的公司简称补全为全称。幂等。"""
    companies = companies if companies is not None else CORE_COMPANIES
    out = query
    hit: list[str] = []

    for full in companies:
        if full in out:
            hit.append(full)
            continue
        for short in candidates(full):
            pattern = re.compile(
                re.escape(short) + r"(?!" + "|".join(
                    re.escape(w) for w in CORP_SUFFIX_WORDS) + r")")
            guards = AMBIGUOUS.get(short, ())
            done: list[bool] = []

            def _sub(m: re.Match, _full: str = full, _short: str = short,
                     _guards: tuple = guards) -> str:
                tail = m.string[m.end():m.end() + 3]
                if any(tail.startswith(g) for g in _guards):
                    return _short
                done.append(True)
                return _full

            new = pattern.sub(_sub, out)
            if done:
                out = new
                if full not in hit:
                    hit.append(full)
                break

    return {"query": out, "entities": hit, "changed": out != query}


# 口语财务词 → 报表术语。只用于检索，不改写返回给用户的 query。
#
# 【为什么必须做】
# 年报里不存在「是否盈利」「赚了多少钱」这种说法，写的是
# 「归属于上市公司股东的净利润」。实测「大全能源2025年是否盈利」：
# BM25 命中 44 条，排第一的是 P94「承诺事项履行情况」——那里全是
# 「是否履行完毕」「是否及时」，全靠「是否」两个字挣分；
# 真正的答案在 P8 的汇总表（净利润 -112,916.79 万元），排在 10 名之外。
# 同一件事问成「净利润是多少」，P8 立刻是第 1 名。
#
# 同一个词（盈利）在语料里 df=44，IDF 高，看起来该给高分，
# 但它出现在「是否实现盈利」这类叙述里，不在表里 —— 词面匹配
# 无法区分「提到概念」和「给出数字」，这是 BM25 的固有边界。
PROFIT_WORDS = ("盈利", "赚钱", "挣钱", "赚了", "挣了", "亏损", "亏了", "赔钱",
                "净利润为正", "净利润为负", "业绩怎么样")
REVENUE_WORDS = ("营收", "营业额", "收入多少", "卖了多少")

INTENT_TERMS: tuple[tuple[tuple[str, ...], str], ...] = (
    (PROFIT_WORDS, "净利润"),
    (REVENUE_WORDS, "营业收入"),
)


def expand_intent(query: str) -> dict:
    """把口语财务词补成报表术语。幂等：已含术语时不重复追加。"""
    terms: list[str] = []
    for words, term in INTENT_TERMS:
        if term not in query and any(w in query for w in words):
            terms.append(term)
    if not terms:
        return {"query": query, "terms": [], "changed": False}
    return {"query": query + " " + " ".join(terms), "terms": terms, "changed": True}


def rewrite_llm(query: str, companies: list[str] | None = None) -> dict:
    """LLM 改写（保留接口，未启用）。规则归一验证有效后再考虑。"""
    raise NotImplementedError("规则归一验证有效后再实现")


if __name__ == "__main__":
    cases = ["隆基的产能", "通威和隆基对比", "中环的硅片出货量",
             "阳光充足的地区发电效率", "大全能源的多晶硅成本",
             "TCL中环2025年营收", "晶澳、天合、隆基三家组件出货排名"]
    for q in cases:
        r = normalize(q)
        mark = "→" if r["changed"] else "="
        print(f"{q}\n  {mark} {r['query']}   entities={r['entities']}")
