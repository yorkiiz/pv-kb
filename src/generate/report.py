"""报告生成：多节结构化输出 + 全局统一证据编号 + 引用校验。

与 answer.py 的差别：
- answer.py 是「一问一答，250 字以内」，引用只到段落级；
- report.py 是「一次生成一篇报告」，必须在开头就建立**全局证据池**，
  所有分节共用同一套编号。否则每节各自编号，前端角标会指向错的来源。

三个关键设计（面试可讲）：
1. **证据池先编号，后生成**。模型只被允许输出池内编号，
   生成后再做一次「编号 → 证据」的反向校验，越界编号直接标为无效引用。
2. **分节生成而不是一次长文**。4B 模型单次输出超过 600 字就开始丢字段、
   前后矛盾。拆成 4 节各 200 字，整体质量明显更高，且单节失败可降级。
3. **每个论断都要能被一句话验证**。校验用两件事：引用编号是否越界、
   结论句里的数字是否在证据池原文中出现。不通过就在该段打 unsupported 标记，
   而不是悄悄删掉——使用者需要知道哪一段不可信。
"""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from pathlib import Path

from src import llm
from src.generate.attribute import (attribute, check_citation_support,
                                   check_company_attribution, split_citations)
from src.generate.label import head as src_head

ROOT = Path(__file__).resolve().parents[2]

MAX_EVIDENCE_CHARS = 560
MAX_POOL_CHARS = 5200

SYSTEM = ("你是光伏产业分析师，为投资与商务决策写简报。"
          "只依据给定证据写作，禁止使用证据之外的知识，禁止编造数字。")

SECTION_PROMPT = """【证据池】（编号全局唯一，引用时必须用这里的编号）
{pool}

【已写好的部分】
{written}

现在写「{title}」这一节。
要求：
1. 只写这一节，不要输出标题，不要写其他节。
2. 严格 3-4 句话，**总字数不超过 150 字**，超出会被截断，信息反而丢失。
3. 每个事实句末尾必须标注来源编号，如 [1][3]；来自图谱事实的标注 [G]。
   编号只能来自上面证据池，禁止编造编号。
4. 数字必须原样照抄证据里的写法，包括千分位逗号和单位。
   反例：证据写「70,347,049,950.42元」，答案写「7034.70亿元」是**严重错误**，
   因为模型自己做了除法且算错了量级。正确做法是照抄 70,347,049,950.42元。
   证据里没有的数字，就不要写这句话，严禁写 XX、XXX 之类占位符。
5. 证据不足就写「现有资料未覆盖」，不要推测。
6. 纯文本输出：不要用 # 标题、不要用 ** 加粗、不要用 - 列表符号。
"""

# 报告骨架。三节里有一节不由模型写：
# 「关键经营数据」直接渲染年报原文表格，模型只负责两节叙述。
#
# 这不是偷懒，是实测后的结论：让 7B 模型复述 70,347,049,950.42 元这种数字，
# 它会同时犯两个错——自己除以一亿换算成"703.47亿元"、再把这个数安到另一家公司头上。
# 表面上仍然"读得通"，但每一个数字都不可信。
# 结构化数据本来就在表格里，直接把表格渲染出来，零幻觉、零延迟、还更专业。
NARRATIVE_SECTIONS = [
    ("产业链定位", "在硅料→硅片→电池片→组件→逆变器→电站链条上的位置，上下游关系。"
                  "不要写具体金额和产能数字，数据见下表。"),
    ("技术路线与风险", "TOPCon/HJT/BC/钙钛矿 的押注情况，以及价格、产能过剩等风险。"
                    "不要写具体金额，只做定性判断。"),
]

TABLE_SECTION = "关键经营数据"

MD_LINE = re.compile(r"^\s{0,3}#{1,6}\s*", re.M)
MD_BOLD = re.compile(r"\*\*(.+?)\*\*")
MD_BULLET = re.compile(r"^\s*[-*]\s+", re.M)


def clean_section(text: str) -> str:
    """去掉小模型习惯性输出的 markdown 装饰。

    4B/7B 模型不管 prompt 怎么写都会带 # 标题和 ** 加粗，
    前端是纯文本渲染，不去掉页面上全是符号。这里做确定性清理，
    而不是在 prompt 里反复哀求。
    """
    t = MD_LINE.sub("", text)
    t = MD_BOLD.sub(r"\1", t)
    t = MD_BULLET.sub("", t)
    t = re.sub(r"\n{2,}", "\n", t)
    return t.strip()


def build_pool(chunks: list[dict], facts: list[dict]) -> tuple[str, list[dict]]:
    """证据池：chunk 在前（可回原文），图谱事实在后（结构化、无原文）。"""
    pool, items = [], []
    total = 0
    idx = 0
    for c in chunks:
        body = (c.get("raw_text") or c.get("text", ""))[:MAX_EVIDENCE_CHARS]
        idx += 1
        block = f"[{idx}] 来源：{src_head(c)}\n{body}"
        if total + len(block) > MAX_POOL_CHARS:
            break
        total += len(block)
        pool.append(block)
        item = {"id": idx, "kind": c.get("kind"), "chunk_id": c["chunk_id"],
                "doc_id": c["doc_id"], "page": c["page"],
                "section": c.get("section"), "snippet": body[:300],
                "text": body}
        if c.get("kind") == "web":
            item.update({"url": c.get("url", ""), "date": c.get("date", ""),
                         "media": c.get("media", "")})
        items.append(item)

    for f in facts:
        idx += 1
        block = (f"[{idx}] 图谱事实：{f['s'].split(':', 1)[1]} "
                 f"--{f['relation']}--> {f['o'].split(':', 1)[1]}"
                 + (f"（{f['amount']}）" if f.get("amount") else "")
                 + f"，出处《{f['doc_id']}》P{f['page']}")
        if total + len(block) > MAX_POOL_CHARS + 1200:
            break
        total += len(block)
        pool.append(block)
        items.append({"id": idx, "kind": "graph", "relation": f["relation"],
                      "s": f["s"], "o": f["o"], "amount": f.get("amount", ""),
                      "doc_id": f["doc_id"], "page": f["page"],
                      "snippet": f.get("evidence", "")})
    return "\n\n".join(pool), items


def verify(section_text: str, items: list[dict]) -> dict:
    """校验一节的引用与数字，返回可渲染的结果。"""
    by_id = {it["id"]: it for it in items}
    cited = [int(x) for x in re.findall(r"\[(\d+)\]", section_text)]
    valid = sorted({i for i in cited if i in by_id})
    invalid = sorted({i for i in cited if i not in by_id})

    # 数字溯源：答案里的长数字必须能在证据池原文里找到
    # 注意判据是 `!= "graph"`：chunk 项的 kind 现在是 table/text/web（按块的真实类型），
    # 老代码按 `== "chunk"` 判断，一旦改掉 kind，所有 chunk 都会被当成图谱事实、
    # 只取一个空的 amount 字段——数字溯源直接失效，而且表现是「全绿其实全没查」。
    pool_nums = set(re.findall(
        r"\d[\d,\.]*",
        " ".join(it["text"] if it["kind"] != "graph" else (it.get("amount") or "")
                 for it in items)))
    ans_nums = [n for n in re.findall(r"\d[\d,\.]*", section_text)
                if len(n.strip(".,")) >= 3]
    unsupported = [n for n in ans_nums if n not in pool_nums]

    sents = attribute(
        split_citations(section_text),
        [it.get("text") or it.get("snippet") or "" for it in items],
        [it["id"] for it in items])
    # 与问答侧同一层校验：编号被模型标错时按「句中的数字」改正。
    # 报告是全局编号（证据池横跨 10 段原文 + 20 条图谱事实），
    # 模型错一位的概率比单轮问答更高，这一层在报告里更不能省。
    sents = check_citation_support(
        sents, [it.get("text") or it.get("snippet") or "" for it in items],
        [it["id"] for it in items])
    # 网页证据是市场口径，不属于任何一家公司（理由见 attribute 里的注释）
    sents = check_company_attribution(
        sents, web_texts=[it["text"] for it in items
                          if it["kind"] == "web" and it.get("text")])
    cited_after = sorted({i for s in sents for i in (s.get("cites") or [])})
    fixes = [{"from": s["cited_fix"]["from"], "to": s["cited_fix"]["to"],
              "text": s["text"][:60]}
             for s in sents if s.get("cited_fix")]
    inferred = sorted({s["inferred"] for s in sents if s.get("inferred")})
    # sources 用修正后的编号集合，否则改正过的 [1] 不在来源列表里，
    # 琥珀色角标点下去是个空抽屉。
    keep = sorted((set(cited_after) | set(inferred)) & set(by_id))
    mism = [s for s in sents if s.get("mismatch")]

    return {
        "text": section_text.strip(),
        "sentences": sents,
        "cited": valid,
        "cited_final": cited_after,
        "citation_fixes": fixes,
        "invalid_cited": invalid,
        "unsupported_numbers": unsupported[:5],
        "mismatched": [{"company": s["mismatch"]["company"],
                        "numbers": s["mismatch"]["numbers"]} for s in mism][:3],
        "grounded": not invalid and not unsupported and not mism,
        "sources": [dict(by_id[i], inferred=i not in cited_after) for i in keep],
    }


_ALL_TABLES: OrderedDict[str, list[dict]] = OrderedDict()
_ALL_TABLES_KEY: tuple | None = None
_TABLE_CACHE_CAP = 2      # 报告一次只点名一两家公司，不值得为 6 家留 24 MB


def _all_tables(company: str | None = None) -> list[dict]:
    """表格块兜底池，按公司 LRU 缓存（只留最近 6 家）。

    200 篇扩库后表格块有 31,785 条（全量约 83 MB），而兜底只在
    「点名了公司 + 候选里没有好表」时触发，且 scan() 里本来就按
    company 过滤——所以直接在 SQL 侧收窄到那一家，顺带保住内存。
    """
    global _ALL_TABLES_KEY
    from src.index import store as db
    gen = db.generation()
    if gen != _ALL_TABLES_KEY:
        _ALL_TABLES.clear()
        _ALL_TABLES_KEY = gen
    key = company or "*"
    hit = _ALL_TABLES.get(key)
    if hit is not None:
        _ALL_TABLES.move_to_end(key)
        return hit
    tables = list(db.iter_chunks(company=company, kind="table"))
    _ALL_TABLES[key] = tables
    while len(_ALL_TABLES) > _TABLE_CACHE_CAP:
        _ALL_TABLES.popitem(last=False)
    return tables


def _table_score(header: list[str]) -> int:
    hj = "|".join(header)
    if not any(k in hj for k in ("营业收入", "毛利率")):
        return 0
    # 主要子公司表也有「营业收入」列（在第 7 列左右），会被判成经营数据表。
    # 但它首列是公司名，不是产品线，读者要的不是这张。直接压到阈值以下。
    if any(k in hj for k in ("公司名称", "企业名称", "子公司名称")):
        return 2
    score = 0
    if "营业收入" in hj:
        score += 4
    if "毛利率" in hj:
        score += 3
    if "分产品" in hj:
        score += 2
    elif "分行业" in hj:
        score += 1
    if "净利润" in hj or "产能" in hj:
        score += 1
    return score


def _pick_columns(header: list[str], max_cols: int = 5) -> list[int]:
    """按列名挑要渲染的列，而不是无脑取前 5 列。

    年报表格动辄 9~11 列，「营业收入」并不总在第 2 列。截前 5 列会把它切掉，
    渲染出来是一张有表头没数字的表——比不展示更糟。
    首列是科目名/产品名，必须保留；其余按「营业收入 → 毛利率 → 占比」优先级补。
    """
    idx = [0]
    for key in ("营业收入", "毛利率", "占比", "比例"):
        for i, h in enumerate(header):
            if i not in idx and key in (h or ""):
                idx.append(i)
                break
    return sorted(idx)[:max_cols]


def pick_tables(chunks: list[dict], items: list[dict], company: str | None,
                max_n: int = 2, max_rows: int = 7) -> list[dict]:
    """挑出可渲染的经营数据表，直接从原文表格转结构，不经过模型。

    先用候选块，不够再从全量表格里按公司补。
    候选是 top-10 混合检索结果，里面常常只有成本分析表——
    因为营收表在年报正文里，和 query 的语义相似度不一定最高。
    但读者要的恰恰是营收表，所以必须允许跳出候选去找。
    """
    from src.index.kg_pv import parse_md_table, pick_header

    def scan(source: list[dict]) -> list[tuple[int, dict]]:
        got: list[tuple[int, dict]] = []
        for c in source:
            if c.get("kind") != "table":
                continue
            if company and company not in c["doc_id"]:
                continue
            header, rows = parse_md_table(c.get("raw_text") or c.get("text") or "")
            if not header:
                continue
            # 年报表格首行常常是「单位：元」或合并单元格痕迹，
            # 真正表头在第 2-3 行。不探测的话列名全是垃圾。
            header, rows = pick_header([header] + rows)
            if not header:
                continue
            rows = [r for r in rows if len([x for x in r if (x or "").strip()]) >= 2]
            if len(rows) < 2:
                continue
            score = _table_score(header)
            if score < 4:      # 必须含「营业收入」列，否则宁可不展示
                continue
            # 年报的「主要会计数据」表是横向的：科目在行、年份在列，
            # 解析出的第一行其实是数据（"营业收入 | 70,347,..."），不是表头。
            # 这种表头显示出来比不显示更糟，所以置空并把它降级为数据行。
            no_header = bool(len(header) > 1 and
                             re.fullmatch(r"[\d,\.\-—%]+", (header[1] or "").strip() or "x"))
            if no_header:
                rows = [header] + rows
                header = []
            cite = next((it["id"] for it in items
                         if it.get("chunk_id") == c["chunk_id"]), None)
            # 横向表（科目在行、年份在列）没有真表头，按列名挑会只剩一列，
            # 所以这种表原样保留前几列。
            cols = list(range(min(5, max(len(r) for r in rows) if rows else 5))) \
                if no_header else _pick_columns(header)
            got.append((score, {
                "caption": f"{c['doc_id']} · P{c['page']} · {c.get('section') or '正文'}",
                "no_header": no_header,
                "header": [] if no_header else [(header[i] or "—") for i in cols],
                "rows": [[r[i] if i < len(r) else "" for i in cols] for r in rows[:max_rows]],
                "cite": cite,
                "doc_id": c["doc_id"], "page": c["page"],
                "chunk_id": c["chunk_id"],
            }))
        return got

    scored = scan(chunks)
    if len(scored) < max_n and company:
        seen = {t["chunk_id"] for _, t in scored}
        extra = [x for x in scan(_all_tables(company))
                 if x[1]["chunk_id"] not in seen]
        scored += extra
    scored.sort(key=lambda x: -x[0])
    return [t for _, t in scored[:max_n]]


def generate(query: str, chunks: list[dict], facts: list[dict],
             company: str | None = None,
             temperature: float = 0.2) -> dict:
    pool, items = build_pool(chunks, facts)
    if not items:
        return {"title": query, "sections": [], "sources": [],
                "note": "未检索到可用证据"}

    # query 里已经带了公司名时不要再拼一遍，否则标题变成
    # 「隆基绿能：隆基绿能的营收与产能」
    title = query if (company and query.startswith(company)) else \
        (f"{company}：{query}" if company else query)
    sections: list[dict] = []
    for name, hint in NARRATIVE_SECTIONS:
        # 「已写好的部分」只放每节首句，不放全文。
        # 放全文会把上下文预算吃光，证据池后半被挤掉，
        # 模型看不到后面的编号就只能瞎标 —— 实测第 3 节引用直接归零。
        written = "\n".join(
            f"- {s['title']}：{s['text'][:50]}…" for s in sections) or "（无，这是第一节）"
        prompt = SECTION_PROMPT.format(pool=pool, written=written,
                                       title=f"{name}（{hint}）")
        try:
            text = llm.chat(prompt, system=SYSTEM, temperature=temperature,
                            max_tokens=360)
        except Exception as e:
            text = f"（本节生成失败：{e}）"
        v = verify(clean_section(text), items)
        v["title"] = name
        v["kind"] = "text"
        sections.append(v)

    # 数据节插在中间：叙述 → 数据 → 判断，符合读报告的顺序
    tables = pick_tables(chunks, items, company)
    if tables:
        sections.insert(1, {"title": TABLE_SECTION, "kind": "table",
                            "tables": tables, "text": "", "sentences": [],
                            "cited": sorted({t["cite"] for t in tables if t["cite"]}),
                            "invalid_cited": [], "unsupported_numbers": [],
                            "mismatched": [], "grounded": True, "sources": []})

    # 证据池里被用到的全部条目：模型自标的 + 系统推断的，去重后按编号排
    src_map: dict[int, dict] = {}
    for s in sections:
        for src in s["sources"]:
            src_map.setdefault(src["id"], src)

    return {
        "title": title,
        "sections": sections,
        "sources": [src_map[k] for k in sorted(src_map)],
        "evidence_total": len(items),
        "grounded": all(s["grounded"] for s in sections),
        "chars": sum(len(s["text"]) for s in sections),
    }


if __name__ == "__main__":
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "TOPCon 产业链产能格局"
    out = generate(q, [], [])
    print(json.dumps(out, ensure_ascii=False, indent=2)[:2000])
