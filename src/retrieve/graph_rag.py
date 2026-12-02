"""图谱检索：实体链接 → 意图过滤 → 子图扩展 / 产业链遍历 → 事实序列化。

光伏版在影视版基础上加了一个 `chain` 模式，这是本域跑赢纯向量检索的关键：
「硅料跌价会传导到哪些环节」「某公司在产业链什么位置」这类问题，
答案不在任何单个文档片段里，只能沿图谱的 UPSTREAM_OF 边遍历得到。

其余设计沿用原项目已验证的结论：
1. 实体链接只用词典精确匹配。本域实体是封闭集合（7 家公司 + 6 个环节 + 5 条技术），
   向量链接只会引入歧义。
2. 子图扩展必须先做意图过滤。不问过滤就把一家公司的 30 条边全塞给 4B 模型，
   它只会答非所问。
3. 每条事实带 doc_id / page / source_chunk，生成阶段直接变引用角标。
"""

from __future__ import annotations

import networkx as nx

from src.index import kg_pv as kg

INTENT_RULES = [
    (["关联交易", "关联方", "供应商", "客户", "采购", "销售给"],
     {"RELATED_TXN", "SUBSIDIARY"}),
    (["子公司", "参股", "持股", "控股", "股权"], {"SUBSIDIARY"}),
    (["技术", "路线", "TOPCon", "HJT", "BC", "钙钛矿", "PERC", "电池效率", "叠层"],
     {"USES_TECH"}),
    (["营收", "收入", "产品", "业务", "毛利", "分产品"], {"REVENUE_FROM", "BELONGS_TO"}),
    (["产能", "出货", "产量", "扩产"], {"HAS_CAPACITY"}),
    (["产业链", "上游", "下游", "传导", "环节", "供应链"],
     {"UPSTREAM_OF", "BELONGS_TO"}),
]


def intent_rels(query: str) -> set[str] | None:
    for words, rels in INTENT_RULES:
        if any(w in query for w in words):
            return rels
    return None


def link(query: str, g: nx.MultiDiGraph) -> list[str]:
    """词典精确匹配。公司优先，其次环节（含口语别名），最后技术路线。"""
    hits: list[str] = []
    # 39 家全覆盖：漏掉的公司即使图谱里有节点也链不上，
    # 等于这 32 家的图谱路径整体失效。
    for c in kg.ALL_COMPANIES:
        nid = kg.node_id("Company", c)
        if c in query and g.has_node(nid):
            hits.append(nid)
    for seg in kg.segments_in(query):
        nid = kg.node_id("Segment", seg)
        if g.has_node(nid):
            hits.append(nid)
    for t in kg.TECHS:
        canon = kg.TECH_ALIAS.get(t, t)
        nid = kg.node_id("Tech", canon)
        if (t in query or canon in query) and g.has_node(nid):
            hits.append(nid)
    # 产品名也要链。同一环节下各家的产品叫法差异很大（「高纯多晶硅」vs
    # 「高纯晶硅、化工及相关业务」），只链到 Segment 的话，问「大全能源高纯多晶硅
    # 收入」拿到的是整个环节的事实，模型得自己在块里找行——而一块里往往塞了
    # 分行业/分产品/分地区四张表，找错行是常态（实测把分行业的 483,852.61
    # 当成了分产品高纯多晶硅的 477,780.55）。
    # 取最长的两个匹配，避免短名（如「其他」）把具体产品挤掉。
    prod_hits = sorted(
        (d.get("name", "") for _, d in g.nodes(data=True)
         if d.get("type") == "Product" and len(d.get("name", "")) >= 3
         and d.get("name", "") in query),
        key=len, reverse=True)[:2]
    for name in prod_hits:
        nid = kg.node_id("Product", name)
        if g.has_node(nid):
            hits.append(nid)
    return list(dict.fromkeys(hits))


def _fact(u: str, v: str, d: dict) -> dict:
    return dict(s=u, o=v, relation=d.get("relation"),
                evidence=d.get("evidence", ""), amount=d.get("amount", ""),
                unit=d.get("unit", ""), amount_yuan=d.get("amount_yuan", 0),
                ratio=d.get("ratio", ""), doc_id=d.get("doc_id", ""),
                page=d.get("page"), source_chunk=d.get("source_chunk", ""),
                by=d.get("by", ""), weight=d.get("weight", 1))


def neighbors(g: nx.MultiDiGraph, node: str, allowed: set[str] | None) -> dict[str, list]:
    out: dict[str, list] = {}
    for _, v, d in g.out_edges(node, data=True):
        if allowed and d.get("relation") not in allowed:
            continue
        out.setdefault(v, []).append(d)
    for u, _, d in g.in_edges(node, data=True):
        if allowed and d.get("relation") not in allowed:
            continue
        out.setdefault(u, []).append(d)
    return out


def multi_entity_intersection(g, ents: list[str], allowed) -> list[dict]:
    if len(ents) < 2:
        return []
    sets = [set(neighbors(g, e, allowed).keys()) for e in ents]
    common = set.intersection(*sets) - set(ents)
    facts: list[dict] = []
    for node in common:
        for e in ents:
            if g.has_edge(e, node):
                for _, d in g[e][node].items():
                    if not allowed or d.get("relation") in allowed:
                        facts.append(_fact(e, node, d))
    return facts


def chain_walk(g, segs: list[str], hops: int = 2, max_facts: int = 20) -> list[dict]:
    """从给定环节出发，沿 UPSTREAM_OF 双向走，把整条链和链上公司一起带回。

    这是「硅料跌价传导到谁」的唯一正确答案来源：图谱里存的是
    多晶硅料→硅片→电池片→组件→逆变器→电站 这条固定链，
    走到第几跳就代表传导到第几层。
    """
    facts: list[dict] = []
    seen = set()
    for seg in segs:
        node = seg if ":" in seg else kg.node_id("Segment", seg)
        if not g.has_node(node):
            continue
        # 先补齐整条链的骨架，保证模型看到完整上下游
        for u, v, d in g.edges(data=True):
            if d.get("relation") == "UPSTREAM_OF":
                k = f"{u}->{v}"
                if k not in seen:
                    seen.add(k)
                    facts.append(_fact(u, v, d))
        # 再挂上该环节的公司和它们的产品
        for nb, ds in neighbors(g, node, {"BELONGS_TO"}).items():
            for d in ds:
                facts.append(_fact(nb, node, d) if d.get("relation") == "BELONGS_TO"
                             else _fact(node, nb, d))
        if len(facts) >= max_facts:
            break
    return facts[:max_facts]


def expand(g, ents: list[str], hops: int = 2, allowed=None,
           max_facts: int = 40) -> tuple[list[dict], list[str]]:
    if not ents:
        return [], []
    seen_nodes = set(ents)
    frontier = set(ents)
    facts: list[dict] = []
    seen_edge: set[str] = set()

    for _ in range(hops):
        nxt: set[str] = set()
        for n in frontier:
            for _, v, d in g.out_edges(n, data=True):
                if allowed and d.get("relation") not in allowed:
                    continue
                k = f"{n}->{v}|{d.get('source_chunk')}|{d.get('relation')}"
                if k not in seen_edge and len(facts) < max_facts:
                    seen_edge.add(k)
                    facts.append(_fact(n, v, d))
                nxt.add(v)
            for u, _, d in g.in_edges(n, data=True):
                if allowed and d.get("relation") not in allowed:
                    continue
                k = f"{u}->{n}|{d.get('source_chunk')}|{d.get('relation')}"
                if k not in seen_edge and len(facts) < max_facts:
                    seen_edge.add(k)
                    facts.append(_fact(u, n, d))
                nxt.add(u)
        frontier = nxt - seen_nodes
        seen_nodes |= nxt
        if not frontier or len(facts) >= max_facts:
            break
    return facts[:max_facts], sorted(seen_nodes)


# 排行/对比类问句。识别到这类意图 + 环节词时，不走向量那条路，
# 而是把该环节所有公司的营收从图里拉成一张表——见 revenue_rank 的注释。
RANK_WORDS = ("最高", "最低", "最多", "最少", "最大", "最小", "排名",
              "排序", "谁更", "哪家", "哪一家", "对比", "比较", "几家")


def revenue_rank(g: nx.MultiDiGraph, segs: list[str], top_n: int = 10,
                 companies: list[str] | None = None) -> list[dict]:
    """按产业链环节，把各公司该产品线收入拉成一张排行表。

    为什么不让模型自己比：7B 模型比 14 位数字有两类稳定失败。
    一是**只看得到进上下文的那一家**——实测问「哪家公司的光伏组件收入最高」，
    天合光能的收入表没被召回，模型看到晶澳的数字就答了晶澳。
    二是**比反**，把小的说成大。
    这类问题是确定性的，该由图谱算，模型只负责解释算出来的结果。

    金额一律用 amount_yuan（已按表内单位归一化成元）排序。
    不归一化的话，大全能源的「万元」表会被当成元，排名直接错到底。
    """
    best: dict[tuple[str, str], dict] = {}
    for u, v, _k, d in g.edges(keys=True, data=True):
        if d.get("relation") != "REVENUE_FROM":
            continue
        comp = u.split(":", 1)[-1]
        if companies and comp not in companies:
            continue
        prod = v.split(":", 1)[-1]
        seg = kg.segment_of(prod)
        if segs and seg not in segs:
            continue
        unit = d.get("unit") or "元"
        yuan = d.get("amount_yuan") or kg.to_yuan(d.get("amount"), unit)
        if yuan <= 0:
            continue
        key = (u, v)
        # 同一产品在「分产品」和「分行业」两张表里都会出现，取较大值去重
        if key in best and best[key]["amount_yuan"] >= yuan:
            continue
        best[key] = {
            "s": u, "o": v, "relation": "REVENUE_FROM",
            "amount": d.get("amount"), "unit": unit, "amount_yuan": yuan,
            "ratio": d.get("ratio", ""), "doc_id": d.get("doc_id"),
            "page": d.get("page"), "source_chunk": d.get("source_chunk"),
            "segment": seg, "product": prod, "company": comp,
        }
    out = sorted(best.values(), key=lambda r: -r["amount_yuan"])[:top_n]
    for i, r in enumerate(out, 1):
        r["rank"] = i
    return out


def _yi(yuan: float) -> str:
    return f"{yuan / 1e8:,.2f} 亿元"


def _rank_summary(segs: list[str], facts: list[dict]) -> str:
    """把排行压成一行结论，放上下文最前面。

    位置很重要：7B 模型对上下文首尾敏感度远高于中间。把算好的结论放最前面，
    它照抄的概率高；放在十几条事实之后，它就会自己重新"推理"一遍然后算错。
    """
    seg = "、".join(segs) if segs else "全部"
    parts = [f"{f['rank']}. {f['company']}「{f['product']}」{_yi(f['amount_yuan'])}"
             f"（原文 {f['amount']} {f['unit']}，P{f.get('page')}）" for f in facts]
    top = facts[0]
    lines = ["【已由图谱计算，直接采用，不要自行比较】",
             f"2025 年「{seg}」环节收入排行：" + "；".join(parts) + "。",
             f"最高为 {top['company']}，{_yi(top['amount_yuan'])}。"]

    # 口径提示。跨公司比营收最大的风险不是算错，而是**口径不同还硬比**：
    # 隆基「组件及电池」含电池片销售，天合「光伏产品」是组件+系统，
    # 只有晶澳「光伏组件」是纯组件口径。三者放在一个榜上，必须让读者知道。
    prods = {f["product"] for f in facts}
    if len(prods) > 1:
        lines.append("口径提示：各公司披露口径不同（"
                     + "、".join(f"{f['company']}为「{f['product']}」" for f in facts[:4])
                     + "），严格可比性有限，回答时须说明这一点。")
    return "\n".join(lines)


def _product_revenue_summary(comp: str, prod: str, f: dict) -> str:
    unit = f.get("unit") or "元"
    yuan = f.get("amount_yuan") or 0
    conv = f"（= {_yi(yuan)}）" if unit != "元" and yuan else ""
    gross = f"，毛利率 {f['ratio']}" if f.get("ratio") else ""
    return (f"【已由图谱计算，直接采用，不要自行比较】{comp}「{prod}」2025 年营业收入 "
            f"{f['amount']} {unit}{conv}{gross}，出处《{f.get('doc_id', '')}》"
            f"P{f.get('page')} 主营业务分产品表（非分行业、非分地区口径）。")


def serialize(facts: list[dict]) -> str:
    lines = []
    for f in facts:
        s = f["s"].split(":", 1)[-1]
        o = f["o"].split(":", 1)[-1]
        extra = []
        if f.get("rank"):
            extra.append(f"该环节收入排名第 {f['rank']}")
        if f.get("ratio"):
            extra.append(f"毛利率/比例 {f['ratio']}")
        if f.get("amount"):
            u = f.get("unit") or ""
            extra.append(f"数值 {f['amount']}{u}" + (f"（={_yi(f['amount_yuan'])}）"
                                                    if f.get("amount_yuan") and u not in ("", "元")
                                                    else ""))
        if f.get("weight", 1) > 3:
            extra.append(f"年报提及 {f['weight']} 次")
        tag = f"（{'; '.join(extra)}）" if extra else ""
        src = f"  《{f['doc_id']}》P{f['page']}" if f.get("doc_id") else ""
        lines.append(f"- {s} —[{f['relation']}]→ {o}{tag}{src}")
    return "\n".join(lines)


def retrieve(query: str, hops: int = 2, max_facts: int = 30,
             segments: list[str] | None = None) -> dict:
    g = kg.load()
    ents = link(query, g)
    allowed = intent_rels(query)

    segs = segments or [e.split(":", 1)[1] for e in ents if e.startswith("Segment:")]
    # 「某公司在产业链什么位置」这类问句里只有公司名、没有环节词。
    # 这时把该公司的主营环节补进起点，才走得动 UPSTREAM_OF。
    if not segs and (allowed is None or "UPSTREAM_OF" in allowed):
        for e in ents:
            if e.startswith("Company:"):
                segs.extend(kg.MAIN_SEGMENT.get(e.split(":", 1)[1], []))
    facts: list[dict] = []
    mode = "expand"

    # 排行类问句优先：一旦命中，不再走产业链传导（chain_walk）。
    # 问「谁的组件收入最高」时走 chain 会返回一堆 UPSTREAM_OF 关系，
    # 唯独没有数字，模型只能凭印象答。
    if segs and any(w in query for w in RANK_WORDS):
        # 问句里点名了公司就只在点名范围里排（「晶澳和天合谁更高」不该把隆基拉进来）
        only = [e.split(":", 1)[-1] for e in ents if e.startswith("Company:")]
        ranked = revenue_rank(g, segs, companies=only or None)
        if len(ranked) >= 2:
            facts, mode = ranked, "revenue_rank"

    if not facts and segs and (allowed and "UPSTREAM_OF" in allowed or not allowed):
        facts = chain_walk(g, segs, hops=hops, max_facts=max_facts)
        if facts:
            mode = "chain"

    if not facts:
        # 单公司 + 单一产品 + 问金额：图谱里已经有这条分产品营收边，直接给结论。
        # 这条边只从「分产品」表抽（extract_products 只处理 mode=="product" 的行），
        # 所以口径是干净的，比让模型自己在多表混排的块里找行可靠得多。
        prods = [e for e in ents if e.startswith("Product:")]
        comps = [e for e in ents if e.startswith("Company:")]
        if len(prods) == 1 and comps:
            for c in comps:
                hit = next((d for _u, v, d in g.out_edges(c, data=True)
                            if v == prods[0] and d.get("relation") == "REVENUE_FROM"), None)
                if hit:
                    facts, mode = [_fact(c, prods[0], hit)], "product_revenue"
                    break

    if not facts:
        facts = multi_entity_intersection(g, ents, allowed)
        mode = "intersection" if facts else "expand"
        if not facts:
            facts, _ = expand(g, ents, hops=hops, allowed=allowed, max_facts=max_facts)

    # 技术路线类问题：把该技术的所有布局公司拉齐，这才是「谁押注多」的依据
    techs = [e for e in ents if e.startswith("Tech:")]
    if techs and len(facts) < max_facts:
        seen = {f"{f['s']}->{f['o']}" for f in facts}
        for t in techs:
            for u, _, d in g.in_edges(t, data=True):
                if d.get("relation") != "USES_TECH":
                    continue
                k = f"{u}->{t}"
                if k in seen:
                    continue
                seen.add(k)
                facts.append(_fact(u, t, d))
        mode = "tech_coverage"
    if techs and len(ents) >= 2:
        mode = "tech_coverage"

    chunks = list(dict.fromkeys(f["source_chunk"] for f in facts if f["source_chunk"]))
    context = serialize(facts)
    summary = ""
    if mode == "revenue_rank":
        summary = _rank_summary(segs, facts)
        context = summary + "\n" + context
    elif mode == "product_revenue":
        f = facts[0]
        summary = _product_revenue_summary(f["s"].split(":", 1)[-1],
                                           f["o"].split(":", 1)[-1], f)
        context = summary + "\n" + context
    return {
        "query": query,
        "entities": ents,
        "mode": mode,
        "intent": sorted(allowed) if allowed else "all",
        "facts": facts,
        "summary": summary,
        "context": context,
        "source_chunks": chunks,
        "graph_size": {"nodes": g.number_of_nodes(), "edges": g.number_of_edges()},
    }


if __name__ == "__main__":
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "硅料价格下跌会传导到哪些环节"
    r = retrieve(q)
    print(f"entities={r['entities']} mode={r['mode']} facts={len(r['facts'])}")
    print(r["context"][:1200])
