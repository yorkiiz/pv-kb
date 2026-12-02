"""统一流水线：路由 → 检索（混合/图谱）→ 生成 → 返回完整链路轨迹。

两条出口：
- ask()     单轮问答（250 字以内，引用到段落）
- report()  多节报告（全局证据池，角标贯穿全文）

返回值里的 trace 是给前端画链路用的：两路召回各自命中了什么、RRF 融合后
谁被提上来、图谱走了哪条路径、引用来自哪一段原文。演示时这个比答案本身有说服力。
"""

from __future__ import annotations

import time
from pathlib import Path

from src.generate.answer import answer as generate_answer
from src.generate.report import generate as generate_report
from src.index.store import chunk_store  # noqa: F401  （对 app.py 保持向后兼容的导出）
from src.retrieve import graph_rag, hybrid, router, web
from src.retrieve.rewrite import expand_intent, normalize

ROOT = Path(__file__).resolve().parents[1]


def diversify(chunks: list[dict], per_doc: int = 2, top_k: int = 6) -> list[dict]:
    """限制单文档占比，保证比较类问题能覆盖多家公司。"""
    count: dict[str, int] = {}
    out: list[dict] = []
    for c in chunks:
        d = c["doc_id"]
        if count.get(d, 0) >= per_doc:
            continue
        count[d] = count.get(d, 0) + 1
        out.append(c)
        if len(out) >= top_k:
            break
    return out


# 年报开头几页是目录、释义、重要提示，语义上和任何问题都"有点相关"，
# 向量检索很容易把它们捞进 top-k，但它们几乎不含答案，只会挤占上下文。
# 不做硬过滤（释义页对"什么是 TOPCon"这类问题是有用的），只降权。
NOISE_SECTIONS = ("目录", "释义", "重要提示", "备查文件", "审计报告", "公司简介")


def deprioritize(cand: list[dict]) -> list[dict]:
    for c in cand:
        sec = c.get("section") or ""
        if any(k in sec for k in NOISE_SECTIONS):
            c["final"] = c.get("final", 0.0) - 0.5
            c["noise"] = True
    return sorted(cand, key=lambda x: -x.get("final", 0.0))


# 7 家公司年报都有这张汇总表，章节名固定（各家序号不同、关键字一致）：
#   大全 P8「六、近三年主要会计数据和财务指标」、天合 P8、隆基 P13、阳光 P9 …
# 经营结果类问法不必靠 BM25 碰运气命中它，按 (doc_id, section) 查是确定性的。
FINANCIAL_SUMMARY_HINTS = ("主要会计数据", "分季度主要财务")


def _pin_financial_summary(cand: list[dict], hy: dict,
                           rt: dict, intent: dict | None) -> list[dict]:
    """经营结果类问法：把该公司年报的汇总表直接钉进证据池。

    词表 / 术语追加终究还是词面匹配，有残余漏网：实测「天合光能业绩还行吗」
    注入「净利润 营业收入」后，按公司过滤的 BM25 top-5 依然没有汇总表。
    这一层改成结构化召回 —— 只要点名单家公司 + 命中经营结果意图，
    就用 doc_id + section 直接取表。覆盖率由财报结构决定，不由用户说法决定，
    也不随 embedding 版本、IDF 分布变化而翻面。

    钉入发生在 deprioritize 之后，并显式记在 hy.stats.pinned：
    trace 里能看出「这块不是检索排上来的，是系统按结构补的」，不伪装成召回。
    """
    hy["stats"]["pinned"] = 0
    ents = rt.get("entities") or []
    solo = (ents[0] if len(ents) == 1
            and rt["strategy"] not in ("chain", "multi_doc", "report") else None)
    if not solo or not intent:
        return cand
    if not (intent.get("fallback") or intent.get("terms")):
        return cand

    from src.index.store import find_sections
    pinned = find_sections(solo, FINANCIAL_SUMMARY_HINTS, limit=3)
    if not pinned:
        return cand
    seen = {c["chunk_id"] for c in cand}
    extra = []
    for p in pinned:
        if p["chunk_id"] in seen:
            continue
        d = dict(p)
        d.setdefault("final", 0.0)
        d.setdefault("features", {})
        d["pinned"] = True
        extra.append(d)
        seen.add(p["chunk_id"])
    hy["stats"]["pinned"] = len(extra)
    return extra + list(cand)


def _retrieve(nq: str, rt: dict, top_k: int) -> tuple[dict, dict | None, list[dict]]:
    """按策略取候选块 + 图谱事实。两条出口共用。"""
    if rt["strategy"] == "multi_doc":
        # 按「当前索引里真实存在的公司」逐家召回：现在 7 家就发 7 次，
        # 200 篇全量重建后自动变 39 家，不用再改代码。
        # 若直接传 ALL_COMPANIES(39)，索引没建全时会对 32 家各白跑一次
        # 在线 embedding 再返回空；若传 CORE_COMPANIES(7)，扩库后跨公司
        # 对比题又会只覆盖 7 家 —— 两头都不对。
        from src.companies import indexed_companies
        md = hybrid.retrieve_by_doc(nq, indexed_companies(), per_doc=1)
        results = list(md["results"])

        # 跨公司对比**必须**同时走图：这类问题的答案是一个名次，
        # 而名次只能靠把各家数字放在一起算出来，向量召回给不了。
        # 早先这里 gr=None，于是「谁的组件收入最高」只拿到各家一张叙述页，
        # 模型看见哪家就答哪家（实测错答晶澳，正确答案是天合）。
        gr = graph_rag.retrieve(nq, hops=rt.get("hops", 1),
                                segments=rt.get("segments"))
        if gr and gr["mode"] == "revenue_rank":
            store = chunk_store()
            have = {c.get("chunk_id") for c in results}
            # 只补前三名的原文表：排行事实本身要能被角标回溯到真实表格，
            # 但全塞进去会挤占上下文（7 家 × 多产品线能到 20+ 块）。
            for f in gr["facts"][:3]:
                cid = f.get("source_chunk")
                if cid in store and cid not in have:
                    c = dict(store[cid])
                    c.setdefault("final", 0.0)
                    c.setdefault("features", {})
                    results.append(c)
                    have.add(cid)

        hy = {"stats": {"bm25_recall": 0, "vec_recall": len(results),
                        "fused": len(results), "overlap": 0},
              "bm25_hits": [], "vec_hits": [], "results": results}
        return hy, gr, deprioritize(results)

    # 只点名一家公司的题，召回必须锁在这家公司自己的年报里。
    # chain（产业链位置）和多主体/报告类问题本来就要跨文档，不锁。
    ents = rt.get("entities") or []
    solo = (ents[0] if len(ents) == 1
            and rt["strategy"] not in ("chain", "multi_doc", "report") else None)
    hy = hybrid.retrieve(nq, top_k=top_k, company=solo)
    cand = list(hy["results"])
    gr = None
    if rt["strategy"] in ("graph", "hybrid_graph", "hybrid_diverse", "chain", "report"):
        gr = graph_rag.retrieve(nq, hops=rt.get("hops", 2),
                                segments=rt.get("segments"))
        store = chunk_store()
        seen = {c["chunk_id"] for c in cand}
        for cid in gr["source_chunks"]:
            if cid in store and cid not in seen:
                c = dict(store[cid])
                c.setdefault("final", 0.0)
                c.setdefault("features", {})
                cand.append(c)
                seen.add(cid)
            if len(cand) >= top_k + 4:
                break
    return hy, gr, deprioritize(cand)


def _web_retrieve(nq: str, rt: dict, use_web: bool | None,
                  max_chunks: int = 3) -> dict | None:
    """联网那一路。默认按路由判定自动决定，也可由请求显式开关。

    失败一律降级成 None（web.retrieve 内部已经吞掉所有异常），
    外部接口抖动不该让整个问答 500。
    """
    if not web.enabled(rt, use_web):
        return None
    return web.retrieve(nq, n=6, max_chunks=max_chunks)


def _merge_web(cand: list[dict], wres: dict | None, top_k: int) -> list[dict]:
    """网页证据排在本地证据**前面**。

    顺序是有讲究的：build_context 的预算是按顺序截断的，网页块放后面
    就会被 4200 字的预算直接砍掉——而这一类问题（「本周多晶硅什么价」）
    恰恰本地证据全都答不上，把预算留给年报等于把唯一有用的证据丢了。
    """
    if not wres or not wres["chunks"]:
        return cand[:top_k]
    w = wres["chunks"]
    ids = {c["chunk_id"] for c in w}
    local = [c for c in cand if c["chunk_id"] not in ids]
    return w + local[:max(top_k - len(w), 3)]


def ask(query: str, top_k: int = 6, use_web: bool | None = None) -> dict:
    t0 = time.time()
    # 实体归一：把「隆基」补成「隆基绿能」。路由、图链接、重排三处都靠全称做
    # 子串匹配，不归一的话简称会让这三处同时失配。
    nz = normalize(query)
    # 术语扩展：把「是否盈利」「赚了多少钱」补成「净利润」，否则 BM25
    # 只会命中「是否履行完毕」那类叙述章节，财务汇总表进不了 top-k。
    ie = expand_intent(nz["query"])
    nq = ie["query"]
    rt = router.route(nq)

    hy, gr, cand = _retrieve(nq, rt, top_k)
    cand = _pin_financial_summary(cand, hy, rt, ie)

    if rt["strategy"] in ("hybrid_diverse", "graph"):
        cand = diversify(cand, per_doc=2, top_k=top_k)
    wres = _web_retrieve(nq, rt, use_web)
    cand = _merge_web(cand, wres, top_k)

    gen = generate_answer(query, cand,
                          graph_context=(gr["context"] if gr else ""),
                          graph_facts=(gr["facts"] if gr else None))

    # 口径提示不交给模型自觉。7B 被明确要求"必须说明口径不同"也照样会漏，
    # 而漏掉这句就等于给了一个假名次，所以由系统直接附上，前端单独展示。
    caveat = ""
    if gr and gr.get("mode") == "revenue_rank":
        caveat = next((ln for ln in (gr.get("summary") or "").split("\n")
                       if ln.startswith("口径提示")), "")
    if caveat:
        gen["caveat"] = caveat

    return {
        "query": query,
        "normalize": {"query": nq, "entities": nz["entities"],
                      "changed": nz["changed"], "intent": ie["terms"],
                      "intent_fallback": ie.get("fallback", False)},
        "route": rt,
        "hybrid": {
            "stats": hy["stats"],
            "bm25_top": hy["bm25_hits"][:8],
            "vec_top": hy["vec_hits"][:8],
            "fused_top": hy["results"][:top_k],
        },
        "graph": {
            "entities": gr["entities"], "mode": gr["mode"], "intent": gr["intent"],
            "facts": gr["facts"][:15], "size": gr["graph_size"],
        } if gr else None,
        "web": _web_trace(wres),
        "answer": gen,
        "elapsed_ms": int((time.time() - t0) * 1000),
    }


def _web_trace(wres: dict | None) -> dict | None:
    if wres is None:
        return None
    return {"provider": wres["provider"], "error": wres["error"],
            "cached": wres["cached"], "elapsed_ms": wres["elapsed_ms"],
            "hits": [{"chunk_id": c["chunk_id"], "section": c["section"],
                      "url": c.get("url", ""), "date": c.get("date", ""),
                      "media": c.get("media", ""),
                      "title": c["text"].split("\n", 1)[0][:80]}
                     for c in wres["chunks"]]}


def report(query: str, top_k: int = 10, sections: int | None = None,
           use_web: bool | None = None) -> dict:
    """报告出口。检索走 hybrid + graph 的并集，证据池一次建好，四节共用编号。"""
    t0 = time.time()
    nz = normalize(query)
    # 术语扩展：把「是否盈利」「赚了多少钱」补成「净利润」，否则 BM25
    # 只会命中「是否履行完毕」那类叙述章节，财务汇总表进不了 top-k。
    ie = expand_intent(nz["query"])
    nq = ie["query"]
    rt = router.route(nq)

    hy, gr, cand = _retrieve(nq, rt, top_k)
    cand = _pin_financial_summary(cand, hy, rt, ie)
    wres = _web_retrieve(nq, rt, use_web, max_chunks=3)
    cand = _merge_web(cand, wres, top_k)
    facts = gr["facts"][:18] if gr else []
    company = rt["entities"][0] if len(rt.get("entities", [])) == 1 else None

    rep = generate_report(query, cand, facts, company=company)

    return {
        "query": query,
        "normalize": {"query": nq, "entities": nz["entities"],
                      "changed": nz["changed"], "intent": ie["terms"],
                      "intent_fallback": ie.get("fallback", False)},
        "route": rt,
        "hybrid": {"stats": hy["stats"],
                   "bm25_top": hy["bm25_hits"][:6],
                   "vec_top": hy["vec_hits"][:6],
                   "fused_top": hy["results"][:top_k]},
        "graph": {"entities": gr["entities"], "mode": gr["mode"],
                  "intent": gr["intent"], "facts": gr["facts"][:15],
                  "size": gr["graph_size"]} if gr else None,
        "web": _web_trace(wres),
        "report": rep,
        "elapsed_ms": int((time.time() - t0) * 1000),
    }


if __name__ == "__main__":
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "硅料价格下跌会传导到哪些环节"
    mode = sys.argv[2] if len(sys.argv) > 2 else "ask"
    out = report(q) if mode == "report" else ask(q)
    print(f"route={out['route']['strategy']}  {out['elapsed_ms']}ms")
    if out.get("graph"):
        print(f"graph mode={out['graph']['mode']} facts={len(out['graph']['facts'])}")
    if mode == "report":
        for s in out["report"]["sections"]:
            print(f"\n## {s['title']}  cited={s['cited']}")
            print(s["text"][:400])
    else:
        print("\n--- 答案 ---\n", out["answer"]["answer"])
        print("--- 引用 ---", out["answer"]["citations"])
