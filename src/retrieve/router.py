"""光伏产业查询路由：按问题形态选检索策略。

和影视版 router.py 的差别：
- 公司表换成光伏全量 39 家（src.companies.ALL_COMPANIES）；新增「产业链」和「报告」两类策略，
  这两类是光伏产业问答区别于财报问答的核心诉求；
- 技术路线（TOPCon/HJT/BC/钙钛矿）作为独立实体类别参与路由，
  因为「HJT 和 TOPCon 谁布局多」里一个公司名都没有，纯公司表匹配会漏。

依然用规则而不是 LLM 分类：延迟 0ms、可单测、出错能归因。
"""

from __future__ import annotations

import re

from src.companies import ALL_COMPANIES
from src.index.kg_pv import CHAIN, TECHS

COMPARE_WORDS = ["对比", "比较", "哪个", "谁更", "谁高", "差异", "分别", "vs", "相比",
                 "谁多", "谁少", "谁强", "优势", "劣势"]
NUM_WORDS = ["多少", "金额", "比例", "占比", "增长", "下降", "同比", "环比", "产能",
             "出货", "营收", "收入", "毛利率", "净利润", "产量", "装机"]
MULTI_DOC_WORDS = ["各家", "所有公司", "全部公司", "这几家", "行业内", "各公司",
                   "主要厂商", "龙头"]
SUPERLATIVE_WORDS = ["最高", "最低", "最大", "最小", "排名", "第一", "哪家", "排序"]
ORDER_WORDS = ["排序", "排个序", "排名", "从高到低", "从低到高", "依次", "大小排"]

# 产业链关系诉求：这类问题必须走图，向量检索答不了「谁在谁上游」
CHAIN_WORDS = ["产业链", "上游", "下游", "传导", "供应链", "环节", "位于", "处在",
               "影响哪些", "波及", "带动", "成本端", "需求端"]
REPORT_WORDS = ["报告", "写一份", "出一份", "分析一下", "盘点", "格局", "深度",
                "综述", "简报", "调研"]

# 时效性诉求：这类问题的答案**不在年报里**，因为年报是截止日的快照
# （2025 年报 2026 年 4 月才发），问「本周多晶硅什么价」本地语料必然答不出。
#
# 判据要「时间词 + 市场词」同时出现，不能用单个词：
#   · 只有「价格」→「硅料价格下跌会传导到哪些环节」是产业链推理题，不该联网；
#   · 只有「最新」→「最新的产能政策怎么定」缺主语，先别乱查；
#   · 「本周 + 价格」→ 这才是真的在问当下行情。
WEB_FRESH = ["最新", "本周", "本周内", "今日", "今天", "现在", "当前", "目前",
             "最近", "近期", "本月", "上月", "上个月", "今年", "刚刚", "实时"]
WEB_MARKET = ["价格", "报价", "均价", "行情", "涨", "跌", "政策", "新闻", "动态",
              "招标", "中标", "开工率", "库存", "装机", "海关", "出口数据"]
WEB_EXPLICIT = ["联网", "上网查", "网上查", "搜索一下", "查一下最新", "最新消息"]

TECH_WORDS = TECHS


def route(query: str) -> dict:
    companies = [c for c in ALL_COMPANIES if c in query]
    techs = [t for t in TECH_WORDS if t in query]
    segs = [s for s in CHAIN if s in query]

    is_compare = any(w in query for w in COMPARE_WORDS)
    is_num = any(w in query for w in NUM_WORDS)
    is_chain = any(w in query for w in CHAIN_WORDS)
    is_report = any(w in query for w in REPORT_WORDS)
    is_order = any(w in query for w in ORDER_WORDS)
    web = (any(w in query for w in WEB_EXPLICIT)
           or (any(w in query for w in WEB_FRESH)
               and any(w in query for w in WEB_MARKET)))

    def mk(strategy: str, reason: str, entities: list[str], hops: int) -> dict:
        return {"strategy": strategy, "reason": reason, "entities": entities,
                "techs": techs, "segments": segs, "hops": hops, "web": web}

    # 报告类优先：它要走完整报告生成链路，而不是单轮问答
    if is_report:
        return mk("report", "报告类诉求 → 多节生成 + 全局证据池", companies, 2)

    wants_cross = (any(w in query for w in MULTI_DOC_WORDS)
                   or (any(w in query for w in SUPERLATIVE_WORDS) and not companies))
    if wants_cross and not companies:
        return mk("multi_doc", "跨公司横向对比 → 按公司分别召回后统一比较", [], 1)

    if len(companies) >= 3 and (is_num or is_order):
        return mk("multi_doc", "多主体数值排序 → 按公司分别召回，保证每家进上下文",
                  companies, 1)

    # 产业链传导：即使没有点名公司也要走图，这是纯向量必错的题型
    if is_chain or (segs and not companies):
        return mk("chain", "产业链关系 → 沿 UPSTREAM_OF 取上下游子图", companies, 2)

    if (len(companies) >= 2 or (companies and techs)) and (is_compare or is_num):
        return mk("graph", "多主体 + 比较/数值 → 图求交 + 多文档检索", companies, 2)

    if is_compare and (companies or techs):
        return mk("hybrid_diverse", "比较类问题 → 混合检索 + 文档多样性", companies, 1)

    if companies or techs:
        return mk("hybrid_graph", "单主体 → 混合检索 + 图谱补关系", companies, 1)

    if is_num:
        return mk("hybrid_table", "数值类 → 混合检索（表格加权）", [], 1)

    return mk("hybrid", "通用问题 → 混合检索", [], 1)


if __name__ == "__main__":
    for q in ["隆基绿能的产能是多少", "TOPCon 和 HJT 谁布局更多",
              "硅料价格下跌会传导到哪些环节", "各组件厂商出货量排名",
              "写一份 TOPCon 产业链的产能格局报告", "通威股份和隆基绿能对比"]:
        r = route(q)
        print(f"{q}\n  → {r['strategy']}  ({r['reason']})")
