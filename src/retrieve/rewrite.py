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

from src.companies import ALL_COMPANIES, CORE_COMPANIES

CORP_SUFFIX_WORDS = ("绿能", "股份", "电源", "科技", "光能", "能源", "材料",
                     "集团", "控股", "有限公司")
CORP_SUFFIX = re.compile(r"(?:" + "|".join(CORP_SUFFIX_WORDS) + r")$")

# 剥后缀推不出来的，手工补
ALIAS = {
    "TCL中环": ["中环", "TCL"],
    "隆基绿能": ["隆基股份"],
}

# 扩到 39 家后的安全边界：全称匹配对全部 39 家开放（用户打全称就能识别），
# 但「简称 → 全称」的改写只对下面这些公司开放。
# 原因：39 家里有一批名字剥后缀会得到 2 字短名（如「晶科」「林洋」），
# 而 AMBIGUOUS 守卫只覆盖阳光/大全/天合三个；贸然给全部公司派生短名，
# 会把「阳光充足」「晶科怎么样」这类日常表述误改写，规则归一最怕误伤。
# 32 家新公司靠全称匹配已经够用，不为了省几个字引入幻觉。
SHORTNAME_OK = set(CORE_COMPANIES) | set(ALIAS)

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
    """只对 SHORTNAME_OK 里的公司派生简称；其余公司只做全称匹配。"""
    if full not in SHORTNAME_OK:
        return []
    out = [short_name(full)] + ALIAS.get(full, [])
    seen, res = set(), []
    for c in out:
        if c and c != full and c not in seen and len(c) >= 2:
            seen.add(c)
            res.append(c)
    return res


def normalize(query: str, companies: list[str] | None = None) -> dict:
    """把 query 里的公司简称补全为全称。幂等。"""
    companies = companies if companies is not None else ALL_COMPANIES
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


# ---------------------------------------------------------------- 意图 → 报表术语
#
# 【这一层真正解决的是什么】
# 不是同义词词典，是**词汇鸿沟（vocabulary gap）**。用户说「盈利 / 赚钱 / 日子好过吗」，
# 年报只写「归属于上市公司股东的净利润」。实测「大全能源2025年是否盈利」：
# BM25 命中 44 条，第一名是 P94「承诺事项履行情况」——那里全是
# 「是否履行完毕」「是否及时」，全靠「是否」两个字挣分；真正的答案在 P8
# 汇总表（净利润 -112,916.79 万元），落在 10 名之外。
# 「盈利」df=44、IDF 高，但它出现在「是否实现盈利」这类叙述里，不在表里 ——
# 词面匹配分不清「提到概念」和「给出数字」，这是 BM25 的固有边界。
#
# 【为什么不能只靠枚举词表】
# 口语表达是开放的：「这年干得怎么样」「有没有赚到」「是不是不行了」「进账如何」
# 永远枚举不完；每补一个词就多一条维护负担，而评测集只有 13 题、其中 3 题是
# 照着已发现的 bug 出的，漏掉的新问法根本测不出来（见 README §7 的可信度边界）。
# 所以词表降级为「精确加速器」，另加一层**按问句形态兜底**：
#   判定为「对公司经营结果的是非 / 程度提问」且 query 没有自带明确指标词
#   → 注入核心财务指标组（净利润 + 营业收入）。
# 覆盖率由「财报有哪些指标」这个 schema 决定，不由「用户会怎么说」决定。
#
# 【为什么不交给 LLM 改写】
# 模型不知道库里有哪些词面，容易扩出更不沾边的词；还多一次 API 调用、
# 6 秒延迟和一个失败点。这一步是确定性的，该由代码做 —— 和项目里
# 「数值不让模型算、排行交给图谱」是同一个原则。
PROFIT_WORDS = ("盈利", "赚钱", "挣钱", "赚了", "挣了", "亏损", "亏了", "赔钱",
                "净利润为正", "净利润为负", "业绩怎么样")
REVENUE_WORDS = ("营收", "营业额", "收入多少", "卖了多少")
CASH_WORDS = ("现金流", "现金紧张", "账上没钱", "回款", "手头紧")
DEBT_WORDS = ("负债", "欠债", "杠杆", "还得起")

# 精确映射：命中口语词就追加对应报表术语（原有行为，保留）
INTENT_TERMS: tuple[tuple[tuple[str, ...], str], ...] = (
    (PROFIT_WORDS, "净利润"),
    (REVENUE_WORDS, "营业收入"),
    (CASH_WORDS, "经营活动产生的现金流量净额"),
    (DEBT_WORDS, "资产负债率"),
)

# 年报「主要会计数据和财务指标」表里必有的两行。7 家公司的汇总表都含它们，
# 顶上来的是整张表，不是一个孤立数字。
FALLBACK_TERMS = ("净利润", "营业收入")

# 用户已自带明确检索词时不兜底，避免把「产能 / TOPCon / 出货量」这类题带偏。
# 这组是「领域名词」而非禁用词：命中即说明 query 已有可命中的词面。
EXPLICIT_TERMS = (
    "净利润", "营业收入", "营业总收入", "扣除非经常性损益", "毛利率", "每股收益",
    "资产负债率", "现金流量", "净资产收益率", "研发", "分红", "派息", "股息",
    "产能", "产量", "出货", "装机", "硅片", "组件", "电池片", "硅料", "多晶硅",
    "TOPCon", "HJT", "BC", "钙钛矿", "逆变器", "储能", "价格", "成本",
    "收入", "利润", "营收", "营业额", "同比", "增长", "下降",
    # 产业链 / 技术 / 位置类问题本来就不该往财务表上引
    "产业链", "环节", "上游", "下游", "传导", "位置", "布局", "技术路线",
)

# 是非 / 程度 / 好坏类句式的形态标记。不枚举具体说法，靠句式识别。
# 注意：**不把问号当标记** —— 中文里带「？」的问题太多了，
# 「隆基绿能处于产业链什么位置？」也会被误判成经营结果提问。
JUDGMENT_MARKERS = ("吗", "是否", "有没有", "是不是", "怎么样", "怎样", "如何",
                    "好不好", "行不行", "算不算", "会不会", "赚没", "亏没")


def _is_judgment(query: str) -> bool:
    return any(m in query for m in JUDGMENT_MARKERS)


def _has_explicit_term(query: str) -> bool:
    return any(t in query for t in EXPLICIT_TERMS)


def expand_intent(query: str) -> dict:
    """把口语财务词补成报表术语；未命中词表但属于经营结果问法时按形态兜底。

    幂等：已含术语不重复追加。只改检索 query，不改写返回给用户的原始 query。
    `fallback` 供 trace 区分「精确命中」与「形态兜底」，便于统计覆盖率。
    """
    terms: list[str] = []
    for words, term in INTENT_TERMS:
        if term not in query and any(w in query for w in words):
            terms.append(term)

    fallback = False
    if not terms and _is_judgment(query) and not _has_explicit_term(query):
        terms = [t for t in FALLBACK_TERMS if t not in query]
        fallback = bool(terms)

    if not terms:
        return {"query": query, "terms": [], "changed": False, "fallback": False}
    return {"query": query + " " + " ".join(terms),
            "terms": terms, "changed": True, "fallback": fallback}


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
