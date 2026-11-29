"""生成层：把检索结果压成受限上下文，强制引用，控制幻觉。

设计要点（面试可讲）：
1. 上下文不是把 top-k 全塞进去。每个 chunk 都带编号和出处，
   超过 token 预算就按分数截断 —— 4B 模型对长上下文的中间部分几乎无效，
   塞 8 条不如给 4 条精准的。
2. 强制引用编号 [1][2]，答案里出现不存在的编号直接判为幻觉。
   这是最低成本的忠实度校验，不需要额外的 judge 模型。
3. 图谱事实单独成段，标明「结构化事实」，让模型知道它和原文片段的可信度等价。
"""

from __future__ import annotations

import json
import re

from src import llm
from src.generate.attribute import (attribute, check_citation_support,
                                   check_company_attribution,
                                   split_citations)
from src.generate.label import head as src_head

SYSTEM = ("你是严谨的光伏产业研究助手。只能依据给定资料回答，禁止使用资料之外的知识，"
          "禁止编造数字和企业名。资料不足时直接回答「资料中未提及」。")

PROMPT = """【资料片段】
{chunks}

{graph_block}
问题：{query}

回答要求（严格遵守）：
1. 先给结论，再给依据，总字数不超过 250 字。
2. 每句依据后面必须用方括号标注来源编号，编号只能来自上面的资料，例如 [1]、[2]；
   来自图谱事实的标注 [G]。编号必须是**这句话的数字实际所在的那一条**：
   年报里「主要会计数据」和「主要财务指标」是两张相邻表，前者是营收/利润，
   后者是每股收益/ROE，不要把数字标到相邻那张表上。
   角标写在句号前，不要单独写在句号后面。
3. 数字必须**原样照抄**资料里的写法（含千分位逗号和单位）。
   反例：资料写「70,347,049,950.42元」，答成「7034.70亿元」是严重错误——
   自己做了除法且量级错了一位。正确做法是照抄 70,347,049,950.42元。
4. 资料里没有的，直接回答「资料中未提及」，不要猜测、不要补充行业常识。
   注意：**已经根据资料给出了答案，就不要再补一句「资料中未提及」**——
   两句话互相矛盾，读者不知道该信哪句。只有整份资料都答不了时才拒答。
5. 严格区分这几组容易混淆的概念，混淆即算错：
   - 产能 vs 产量 vs 出货量（三者不是一回事，不可互相顶替）
   - 已投产产能 vs 在建 / 规划产能
   - 量产 vs 中试 vs 实验室效率
   - 分产品营收 vs 总营收（问某个产品时必须用分产品口径）
6. 问 A 公司不能拿 B 公司的数据回答，问 2025 年不能拿其他年份顶替。
7. 标题为「【网络来源·…】」的片段是**外部网页快照**，不是年报：
   - 引用时必须连发布日期一起说，例如「截至 2026-11-27，多晶硅致密料报价…」；
     只给结论不给日期的网页引用等于没有引用（网页内容是会变的）；
   - 网页上的市场价/政策**不能**写成某家公司的年报数据，反过来也不行；
   - 网页与年报数字不一致时要把两者都写出来并说明口径不同，不要只挑一个。
8. 若【图谱结构化事实】里出现「【已由图谱计算，直接采用】」开头的排行，
   名次与数字必须与之一致：不要自己重新比较，也不要把第一名换成资料里
   先出现的那家。答案要给出**前两名**及各自收入，标 [G]。
   若排行后跟了「口径提示」，必须用一句话说明各公司口径不同、严格可比性有限；
   只报名次不报口径，等于给了一个假答案。
9. 是非判断类问题（「是否盈利」「有没有亏损」「是否增长」）**不算**「资料未提及」：
   资料给出了可判定的数字，就必须做**一步**结论，例如净利润为负数 → 不盈利。
   允许的判断只有三种：正负号、同比增速的正负、两个数的大小比较。
   超出这三种的推导一律不许做。给结论时必须原样照抄那个数字并标角标，
   不要只抛一句「不盈利」而不摆数字——那是没有依据的判断。

输出示例：
隆基绿能2025年硅片及硅棒业务收入为XX亿元，毛利率X%，同比下降X个百分点 [1]。

现在回答："""

_DATE_IN_TEXT = re.compile(r"\d{4}\s*[-/年]\s*\d{1,2}|\d{1,2}\s*月\s*\d{1,2}\s*日|截至")


def attach_dates(sentences: list[dict], used: list[dict]) -> list[dict]:
    """给「引用了网页却没说日期」的句子补一个系统日期标记。

    网页和 PDF 最大的差别是**没有版本**：同一个 URL 明天内容就变了。
    所以「网页来源」的引用必须带发布日期，否则读者无法判断是不是旧闻。
    prompt 里写了三遍，7B 仍然一半的句子不写日期——这种事不能靠模型自觉，
    像口径提示一样由系统直接附上，前端用一个灰色小标区分「这不是模型写的」。
    """
    for s in sentences:
        ids = [i for i in (s.get("cites") or []) if 1 <= i <= len(used)]
        webs = [used[i - 1] for i in ids if used[i - 1].get("kind") == "web"]
        if webs and not _DATE_IN_TEXT.search(s.get("text", "")):
            s["date_hint"] = webs[0].get("date") or ""
    return sentences


_ABSTAIN_RE = re.compile(
    r"(资料|原文|文中|文档|年报|招股书|以上内容|所给材料)[^。；\n]{0,14}?"
    r"(未提及|没有提及|未涉及|未包含|未找到|未披露)")


def prune_contradictions(text: str,
                         sentences: list[dict]) -> tuple[str, list[dict], int]:
    """剔除「已经答出来了，还补一句资料未提及」的自相矛盾句。

    7B 这个毛病极顽固：prompt 里写「已经给出答案就不要再补未提及」，
    实测仍然照写——同一份回答里先给出「均价 39.7 元/千克 [1]」，
    紧接着补「资料中未提及本周多晶硅的具体价格」。两句话互相打架，
    读者会连带怀疑前面那个正确的数字：**自相矛盾比不回答更伤可信度**。

    所以要剪，不劝。判据要窄，只剪**纯拒答句**：
      · 没有引用（有引用说明它在陈述资料内容，不是拒答）；
      · 没有数字（有数字就是在给信息）；
      · 不含转折（「…未提及，但…」是补充缺失范围，是有效信息）；
      · 不长（长句一般包容了别的内容，不能整句删）。
    并且前提是全篇已经有「带引用 + 带数字」的实质回答——
    真答不出来的时候，拒答句是唯一该留的东西，绝不能剪。
    """
    answered = any(s.get("cites") and re.search(r"\d", s.get("text", ""))
                   for s in sentences)
    if not answered:
        return text, sentences, 0

    kept, dropped = [], []
    for s in sentences:
        t = s.get("text", "")
        noise = (not s.get("cites")
                 and _ABSTAIN_RE.search(t)
                 and not re.search(r"\d", t)
                 and not re.search(r"但|不过|然而|其余|其他", t)
                 and len(t) <= 60)
        (dropped if noise else kept).append(s)
    if not dropped:
        return text, sentences, 0

    new = text
    for s in dropped:
        new = new.replace(s["text"], "", 1)   # 只删一次，别误伤后文同名短句
    new = re.sub(r"\n{3,}", "\n\n", new).strip()
    # 只删句子不重排角标：[n] 指向 sources 的下标，与句序无关。
    return new, kept, len(dropped)


MAX_CHUNK_CHARS = 700
MAX_CONTEXT_CHARS = 4200


def build_context(chunks: list[dict]) -> tuple[str, list[dict]]:
    """按分数顺序拼上下文，超预算截断，编号从 1 开始。

    排序时把「主要会计数据」摘要表提到前面：同一个科目在合并报表、
    母公司报表、附注里数值不同，小模型会照着第一条给的数抄，
    所以口径最权威的那张表必须排第一。
    """
    ordered = sorted(chunks,
                     key=lambda c: -(c.get("features", {}) or {}).get("headline", 0.0))
    parts, used = [], []
    total = 0
    for c in ordered:
        body = c.get("text", "")[:MAX_CHUNK_CHARS]
        block = f"{src_head(c, len(used) + 1)}\n{body}"
        if total + len(block) > MAX_CONTEXT_CHARS:
            break
        total += len(block)
        parts.append(block)
        used.append(c)
    return "\n\n".join(parts), used


def answer(query: str, chunks: list[dict], graph_context: str = "",
           graph_facts: list[dict] | None = None,
           temperature: float = 0.1) -> dict:
    ctx, used = build_context(chunks)
    graph_block = f"【图谱结构化事实】\n{graph_context}\n" if graph_context else ""
    prompt = PROMPT.format(chunks=ctx or "（无）", graph_block=graph_block, query=query)
    text = llm.chat(prompt, system=SYSTEM, temperature=temperature,
                    max_tokens=420)

    # 顺序有讲究：先对「编号 vs 数字」做确定性校验，再判公司归属。
    # 反过来的话，一个错编号的句子会先被当成张冠李戴标红，
    # 而它其实只是编号标错、数字和主体都是对的。
    texts = [c.get("raw_text") or c.get("text", "") for c in used]
    sentences = attribute(split_citations(text), texts)
    sentences = check_citation_support(sentences, texts)
    # 网页里的行情数字（「多晶硅 34080 元/吨」）不属于任何一家公司的年报，
    # 不把它单独传进去，公司归属校验会把它判成「张冠李戴」——每一句都误报。
    web_texts = [t for c, t in zip(used, texts) if c.get("kind") == "web"]
    sentences = check_company_attribution(sentences, web_texts=web_texts)

    # 编号集合要在**修正之后**才算。修正前算的话，模型标错的 [2] 会被算进
    # cited，而真正该出现的 [1] 反而只在 inferred 里；前端拿到的
    # inferred 标志也就跟着错了（把唯一正确的来源标成"系统推断"）。
    sentences = attach_dates(sentences, used)
    # 剪掉「先给数字、再说未提及」的自相矛盾句（理由见 prune_contradictions）
    text, sentences, pruned = prune_contradictions(text, sentences)
    cited = sorted({i for s in sentences for i in (s.get("cites") or [])})
    invalid = [i for i in cited if i > len(used)]
    fixes = [{"from": s["cited_fix"]["from"], "to": s["cited_fix"]["to"],
              "text": s["text"][:60]}
             for s in sentences if s.get("cited_fix")]

    # sources 必须同时覆盖「模型自标」和「系统推断」两种角标，
    # 否则点虚线角标会查不到来源，前端只能显示空抽屉。
    inferred = sorted({s["inferred"] for s in sentences if s.get("inferred")})
    keep = sorted(set(cited) | set(inferred))

    # 数字级溯源校验：答案里出现的金额/比例，必须能在上下文里找到。
    # 找不到的基本就是模型编的 —— 这是最便宜的一种幻觉检测，
    # 不需要额外 judge 模型，对产业数据问答这种"数字就是答案"的场景特别有效。
    ctx_nums = set(re.findall(r"\d[\d,\.]*", ctx + " " + graph_context))
    ans_nums = re.findall(r"\d[\d,\.]*", text)
    unsupported = [n for n in ans_nums
                   if n.strip(".,") and n not in ctx_nums and len(n.strip(".,")) >= 4]
    mism = [s for s in sentences if s.get("mismatch")]

    src_list = []
    for i in keep:
        if not (1 <= i <= len(used)):
            continue
        c = used[i - 1]
        item = {"id": i, "inferred": i not in cited,
                "doc_id": c["doc_id"], "page": c["page"],
                "section": c.get("section"), "kind": c.get("kind"),
                "chunk_id": c.get("chunk_id"),
                "snippet": c.get("text", "")[:220],
                "text": c.get("raw_text") or c.get("text", "")}
        # 网页来源必须带 url 和日期：没有链接的网页引用回不到原文，
        # 没有日期的引用无法判断是不是旧闻。
        if c.get("kind") == "web":
            item.update({"url": c.get("url", ""), "date": c.get("date", ""),
                         "media": c.get("media", "")})
        src_list.append(item)
    # 图谱事实也要能点开。否则模型写 [G] 的地方是个死链——
    # 读者看到脚注却查不到出处，比不标还糟。
    if graph_facts:
        src_list.append({
            "id": "G", "kind": "graph", "inferred": False,
            "doc_id": "产业链图谱", "page": 0,
            "section": f"{len(graph_facts)} 条结构化事实",
            "snippet": "；".join(
                f"{f['s'].split(':', 1)[1]}—{f['relation']}→{f['o'].split(':', 1)[1]}"
                for f in graph_facts[:4]),
            "facts": [{"s": f["s"], "o": f["o"], "relation": f["relation"],
                       "amount": f.get("amount", ""), "unit": f.get("unit", ""),
                       "amount_yuan": f.get("amount_yuan", 0),
                       "rank": f.get("rank"),
                       "ratio": f.get("ratio", ""),
                       "doc_id": f.get("doc_id", ""), "page": f.get("page")}
                      for f in graph_facts],
        })

    return {
        "query": query,
        "answer": text.strip(),
        "sentences": sentences,
        "citations": cited,
        "invalid_citations": invalid,
        "citation_fixes": fixes,
        "pruned": pruned,
        "unsupported_numbers": unsupported[:5],
        "mismatched": [{"company": s["mismatch"]["company"],
                        "numbers": s["mismatch"]["numbers"]} for s in mism][:3],
        "grounded": not unsupported and not mism,
        "sources": src_list,
        "context_chars": len(ctx),
        "used_chunks": len(used),
        # 「未提及」出现在答案里不等于拒答：模型常在给出正确数字之后
        # 又补一句「其余细节资料中未提及」。只有**没有任何引用、且以拒答开头**
        # 才算真拒答，否则界面会把一条有效回答标成"没查到"。
        "abstained": ("未提及" in text and not cited),
    }


if __name__ == "__main__":
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "光线传媒2025年营业收入是多少"
    from src.retrieve import hybrid
    r = hybrid.retrieve(q, top_k=5)
    out = answer(q, r["results"])
    print(json.dumps(out, ensure_ascii=False, indent=2))
