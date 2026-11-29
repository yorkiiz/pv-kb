"""改动前/后快照：逐位比对检索与切片内容，确认重构无行为变化。"""
from __future__ import annotations
import hashlib, json, sys, time

sys.path.insert(0, ".")

from src.index.bm25 import BM25
from src.index.store import chunk_store
from src.retrieve import hybrid

QUERIES = [
    "隆基绿能2025年组件及电池业务的收入是多少？",
    "通威股份2025年饲料、食品及相关业务的收入是多少？",
    "阳光电源2025年光伏逆变器等电力电子转换设备的收入是多少？",
    "TCL中环2025年光伏硅片的收入是多少？",
    "晶澳科技2025年光伏组件的收入是多少？",
    "天合光能2025年光伏产品的收入是多少？",
    "硅料价格下跌会传导到哪些环节？",
    "隆基绿能在光伏产业链里处于什么位置？",
    "TOPCon 和 HJT 哪条技术路线布局的公司更多？",
    "晶澳科技和天合光能哪家光伏组件收入更高？",
    "各家公司的2025年营业收入分别是多少？",
    "大全能源2025年高纯多晶硅的收入是多少？",
    "隆基绿能",
    "组件",
    "2025年营业收入",
]

out = {"chunks": {}, "bm25": {}, "hybrid": {}}

t0 = time.time()
store = chunk_store()
out["load_store_ms"] = round((time.time() - t0) * 1000)
for cid, c in store.items():
    key = "|".join(str(c.get(k)) for k in
                   ("doc_id", "page", "section", "kind", "source", "text", "raw_text"))
    out["chunks"][cid] = hashlib.md5(key.encode()).hexdigest()[:12]
out["n_chunks"] = len(store)

idx = BM25.load()
for q in QUERIES:
    out["bm25"][q] = [[h["chunk_id"], repr(h["score"])] for h in idx.search(q, top_k=20)]

for q in QUERIES:
    r = hybrid.retrieve(q, top_k=10)
    out["hybrid"][q] = [[h["chunk_id"], repr(h["final"])] for h in r["results"]]

# /api/source 的相邻块上下文：迁移到 seq 之后必须逐字一致。
# 关键不是「看起来一样」，而是每份文档的首块/尾块这些边界情况也一样。
import app  # noqa: E402

sample = list(store.keys())[::37]
for doc in sorted({c["doc_id"] for c in store.values()}):
    ids = [cid for cid, c in store.items() if c["doc_id"] == doc]
    sample += ids[:2] + ids[-2:]
out["source"] = {cid: app.api_source(cid) for cid in dict.fromkeys(sample)}
print(f"source contexts: {len(out['source'])}")

json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"wrote {sys.argv[1]}: {out['n_chunks']} chunks, "
      f"{len(out['bm25'])} bm25, {len(out['hybrid'])} hybrid, "
      f"store load {out['load_store_ms']}ms")
