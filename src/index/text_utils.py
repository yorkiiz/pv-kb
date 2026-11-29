"""中文分词与归一化工具。

BM25 的召回质量在中文本质上取决于分词，这一层必须统一，
否则索引和查询用的切词方式不一致，BM25 直接失效。
"""

from __future__ import annotations

import re

import jieba

# 影视 / 财务 / 法律领域补充词典：不切分专有名词与科目名
DOMAIN_WORDS = [
    "归属于上市公司股东的净利润", "归属于上市公司股东的扣除非经常性损益的净利润",
    "经营活动产生的现金流量净额", "基本每股收益", "加权平均净资产收益率",
    "关联交易", "关联方", "非经营性资金占用", "权益分派", "利润分配",
    "营业收入", "营业成本", "毛利率", "资产负债率", "商誉", "存货",
    "光线传媒", "万达电影", "华策影视", "博纳影业", "八仙", "哪吒",
    "劳动合同法", "劳动法", "个人所得税法", "专项附加扣除",
    "董事会", "监事会", "股东大会", "独立董事", "保荐机构", "会计师事务所",
]
for w in DOMAIN_WORDS:
    jieba.add_word(w, freq=10000)

STOPWORDS = set("""
的 了 和 是 在 有 与 及 或 为 对 中 上 下 个 我 你 他 它 们 这 那 其 之
一 二 三 四 五 六 七 八 九 十 年 月 日 元 万 亿 请 问 请问 是 否 是 什么
如何 怎么 哪些 哪家 多少 为什么 可以 吗 呢 吧 啊 也 都 就 而 但 并
""".split())

_PUNCT = re.compile(r"^[\W_]+$", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """搜索模式分词：长词 + 子词一起出，提升中文召回。"""
    text = text.lower()
    toks = []
    for t in jieba.lcut_for_search(text):
        t = t.strip()
        if not t or _PUNCT.match(t):
            continue
        if t in STOPWORDS:
            continue
        if len(t) == 1 and not t.isalnum():
            continue
        toks.append(t)
    return toks


def extract_numbers(text: str) -> list[str]:
    """抽取金额/比例类数字，供图谱与表格校验使用。"""
    return re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?%?", text)
