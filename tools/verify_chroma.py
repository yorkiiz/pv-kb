"""ChromaDB 迁移 go/no-go 端到端回归验证（阶段 4 关卡，可复跑）。

    # 必须用装了 chromadb 的解释器，并显式切到 chroma 后端
    RAG_VECTOR_BACKEND=chroma python tools/verify_chroma.py
    RAG_VECTOR_BACKEND=chroma python tools/verify_chroma.py --skip-llm

为什么需要这份脚本：只跑 13 题评测看不出「换库破坏了溯源」这一类问题。
Qdrant 和 Chroma 同为 cosine 量纲时，recall/MRR/答案正确率会逐项相同，
但 chunk 的 metadata 若少一个字段、company 过滤若失效、chunk_id 若对不上
pv.db，角标点开 /api/source 就会翻到错页或查无此块 —— 这些都不体现在
指标里，却是最伤用户信任的失败。所以单独验 5 件事：

1. Chroma metadata 与 pv.db 逐字段一致（角标能翻回正确原文页的前提）；
2. 逐家公司 where 过滤隔离（不能串到别家公司）；
3. retrieve_by_doc 跨文档对比（每家都要有代表块）；
4. 历史踩坑题防串味（天合光能 Q4 扣非，不得冒出大全能源）；
5. 角标 -> sources -> /api/source 端到端回溯到正确 doc_id/page。

--skip-llm 跳过第 5 项（要调在线 chat），只跑纯检索侧的 1~4 项，
适合日常快速回归；完整 go/no-go 不要加这个参数。

硬约束：不启用任何本地 embedding / chat 模型，向量一律由在线
src.llm.embed() 计算。本脚本不 import 任何本地模型。
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.companies import (ALL_COMPANIES, company_of,   # noqa: E402
                           indexed_companies)
from src.index import store, vector            # noqa: E402


def check(cond: bool, label: str) -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}")
    return bool(cond)


def metadata_parity() -> bool:
    """Chroma metadata 必须与 pv.db 逐字段一致，否则角标回溯会翻错页。"""
    import chromadb
    from chromadb.config import Settings

    print("\n=== 1. Chroma metadata vs pv.db 逐字段一致 ===")
    con = sqlite3.connect(ROOT / "data" / "pv.db")
    con.row_factory = sqlite3.Row
    db = {r["chunk_id"]: dict(r) for r in con.execute("SELECT * FROM chunks")}
    con.close()

    client = chromadb.PersistentClient(
        path=str(ROOT / "data" / "chroma"),
        settings=Settings(anonymized_telemetry=False))
    col = client.get_collection(name="chunks", embedding_function=None)
    metas = col.get(include=["metadatas"])["metadatas"]

    ok = True
    ok &= check(col.count() == len(db) == len(metas),
                f"规模一致 pv.db={len(db)} chroma={col.count()} metas={len(metas)}")

    cids_c = {m.get("chunk_id") for m in metas}
    cids_d = set(db)
    ok &= check(not (cids_c - cids_d) and not (cids_d - cids_c),
                f"chunk_id 双向零差集（只在 chroma={len(cids_c - cids_d)}，"
                f"只在 pv.db={len(cids_d - cids_c)}）")

    fields = ["doc_id", "source", "page", "section", "kind", "text", "raw_text"]
    mis = Counter()
    for m in metas:
        d = db.get(m.get("chunk_id"))
        if not d:
            continue
        for f in fields:
            a, b = m.get(f, ""), (d.get(f) or "")
            same = (int(a or 0) == int(b or 0)) if f == "page" else (str(a) == str(b))
            if not same:
                mis[f] += 1
    ok &= check(sum(mis.values()) == 0,
                f"7 个字段零不一致 {dict(mis) if mis else ''}")

    empty = sum(1 for m in metas if not m.get("company"))
    ok &= check(empty == 0, f"company 字段无空值（空值={empty}）")
    # 按「当前索引里真实存在的公司」校验，7 份年报和 200 篇全量重建后都能跑；
    # 不能写死 7 家，否则扩库后这脚本反而成了倒退的口径。
    want = set(indexed_companies())
    covered = {m.get("company") for m in metas}
    ok &= check(covered == want,
                f"company 覆盖索引内全部 {len(want)} 家（实际 {len(covered)} 家）")
    # 每个 company 值都必须是语料清单里的合法公司或可识别的头部，
    # 防止 company_of() 把 32 家新公司归成奇怪的字符串。
    unknown = {c for c in covered if c not in set(ALL_COMPANIES)}
    ok &= check(not unknown, f"company 值均在语料清单内（异常 {sorted(unknown)[:5]}）")

    # /api/source 回溯抽样：neighbors 的 doc_id / target.page 都要对得上
    probe = [m["chunk_id"] for m in metas[:3] + metas[-2:]]
    back = 0
    for cid in probe:
        nb = store.neighbors(cid, before=2, after=2)
        tgt = store.get(cid)
        cm = next(m for m in metas if m["chunk_id"] == cid)
        back += int(bool(nb) and int(tgt["page"]) == int(cm["page"])
                    and nb["doc_id"] == cm["doc_id"])
    ok &= check(back == len(probe), f"/api/source 回溯抽样 {back}/{len(probe)}")
    return ok


def retrieval_side() -> bool:
    """2~4：跨公司过滤与历史踩坑题（纯检索侧，只调在线 embedding）。"""
    from src.retrieve.hybrid import retrieve, retrieve_by_doc

    print("\n=== 2. 逐家公司 Chroma where 过滤隔离 ===")
    ok = True
    companies = indexed_companies()
    for co in companies:
        hits = vector.search("营业收入 净利润 主要会计数据", top_k=10, company=co)
        bad = [h for h in hits if h["chunk"].get("company") != co
               or not h["chunk"]["doc_id"].startswith(co)]
        ok &= check(len(hits) > 0 and not bad,
                    f"{co}: {len(hits)} 条, 越界 {len(bad)}")

    print("\n=== 3. retrieve_by_doc 跨公司对比 ===")
    r = retrieve_by_doc("2025年营业收入是多少", companies, per_doc=2)
    cnt, leak = Counter(), []
    for c in r["results"]:
        owner = company_of(c["doc_id"])
        if owner in companies:
            cnt[owner] += 1
        else:
            leak.append(c["doc_id"])
    ok &= check(len(cnt) == len(companies) and not leak,
                f"每家都有代表块 {dict(cnt)}，无法归属 {len(leak)}")

    print("\n=== 4. 跨公司污染防护（历史踩坑题）===")
    q = "天合光能第四季度扣除非经常性损益后的净利润是多少"
    hy = retrieve(q, top_k=8, company="天合光能")
    bad = [h["doc_id"] for h in hy["vec_hits"]
           if not h["doc_id"].startswith("天合光能")]
    ok &= check(not bad, f"vec_hits 里别家公司 {len(bad)} 条 {bad[:3]}")
    return ok


def citation_e2e() -> bool:
    """5：角标 -> sources -> /api/source 回溯（要调在线 chat）。"""
    from src.pipeline import ask

    print("\n=== 5. 角标端到端回溯 ===")
    qs = ["天合光能2025年光伏产品的收入是多少？",
          "通威股份2025年饲料、食品及相关业务的收入是多少？",
          "隆基绿能在光伏产业链里处于什么位置？"]
    ok = True
    for q in qs:
        a = ask(q, top_k=6, use_web=False)["answer"]
        print(f"  Q: {q}")
        print(f"     citations={a['citations']} invalid={a['invalid_citations']} "
              f"grounded={a['grounded']} fixes={len(a['citation_fixes'])}")
        ok &= check(not a["invalid_citations"], "无越界角标")
        for s in a["sources"]:
            if s["id"] == "G":
                continue  # 图谱来源无需 chunk 回溯
            cid = s.get("chunk_id")
            nb = store.neighbors(cid, before=1, after=1) if cid else None
            tgt = store.get(cid) if cid else None
            good = bool(nb and tgt and int(tgt["page"]) == int(s["page"])
                        and tgt["doc_id"] == s["doc_id"]
                        and nb["doc_id"] == s["doc_id"])
            ok &= check(good, f"[{s['id']}] {s['doc_id']} P{s['page']} 回溯")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-llm", action="store_true", help="跳过第 5 项（不调在线 chat）")
    args = ap.parse_args()

    print(f"vector_backend = {vector.name()} | {vector.backend()}")
    if vector.name() != "chroma":
        print("[WARN] 当前后端不是 chroma；本脚本为 Chroma 迁移验收设计，"
              "请用 RAG_VECTOR_BACKEND=chroma 运行。")

    results = {
        "metadata_parity": metadata_parity(),
        "retrieval_side": retrieval_side(),
        "citation_e2e": True if args.skip_llm else citation_e2e(),
    }
    print("\n=== 结论 ===")
    for k, v in results.items():
        print(f"  {k:18s} {'PASS' if v else 'FAIL'}")
    passed = all(results.values())
    print("  =>", "GO" if passed else "NO-GO")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
