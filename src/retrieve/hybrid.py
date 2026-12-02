"""混合检索：BM25 + 向量双路召回 → RRF 融合 → 特征重排。

设计要点（面试可讲）：
1. RRF 只看名次不看分数，绕开 BM25 分数（0~30）和余弦相似度（0~1）量纲不可比的问题，
   不需要归一化、不需要调 alpha，换 embedding 模型也不用重调。
2. 本地没有能在 4GB 显存上跑的 cross-encoder（bge-reranker-v2-m3 要 ~2GB 且延迟高），
   所以重排用「特征加权」替代，特征全部可解释、权重可被评测集校准。
   生产环境应该换成 cross-encoder，接口在这里预留了。
3. 两路召回必须返回同一套 chunk_id，否则融合无意义。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.index.bm25 import BM25
from src.index.text_utils import tokenize
from src.index.vector import search as vec_search

RRF_K = 60
RECALL_N = 50

# 两路可靠性不对等：在本语料上向量召回明显强于 BM25（见 eval 报告），
# 等权 RRF 会把 BM25 的错误第一名抬到与向量第一名同分，所以用加权 RRF。
# 权重在 eval dev 子集上扫出来的，test 子集只做验证不做调整。
W_RRF_VEC = 1.0
W_RRF_BM25 = 0.4

# 重排特征权重。
# 注意：下面这套权重是在**影视项目**的 dev 子集（q01-q24）上校准的，
# 搬到光伏域之后必须重标 —— 已经踩过一次，见 W_TABLE 的注释。
W_COVERAGE = 0.50   # IDF 加权覆盖
W_EXACT = 0.15      # 强标识符（书名号/编号/数字）原样命中
W_DOC = 0.10        # 问题点名的公司在本文档里
W_BM25 = 0.10
W_VEC = 0.15
W_TABLE = 0.30      # 问金额时表格优先
# ↑ 原值 0.05（影视域）。光伏域上调的原因：`coverage` 是 IDF 加权词覆盖，
# 它系统性偏好**叙述文本**——一段"2025年公司实现营业收入…"能把 query 里的
# "2025/营业收入"全覆盖；而分产品收入表整块是产品名+一串数字，
# 对 "2025""收入""多少" 的覆盖度反而低。于是重排把答案所在的表压到 top5 之外。
# 实测（9 道有标注的题）：W_TABLE 0.05 → 0.30，recall 0.889→1.000，MRR 0.509→0.731。
# 这项只在 query 含"多少/金额/占比"等 NUM_HINT 时生效，非数字类提问不受影响。
BLEND = 0.7         # 特征分与 RRF 名次分的混合比例（影视域结论，此处未重标）
W_HEADLINE = 0.35   # 法定摘要表优先

NUM_HINT = ("多少", "金额", "比例", "占比", "增长", "下降", "同比", "环比", "几")
# 年报头部指标的法定摘要表（"主要会计数据"）特征词。
# 同样的科目名在合并报表、母公司报表、附注里都会出现，数值口径不同；
# 问"营业收入是多少"应优先给这张摘要表，否则容易答成母公司口径。
HEADLINE_METRICS = ("营业收入", "净利润", "每股收益", "净资产", "资产总额",
                    "现金流", "营收", "毛利率")
HEADLINE_FINGERPRINT = ("归属于上市公司股东的净利润", "基本每股收益",
                        "加权平均净资产收益率", "经营活动产生的现金流量净额")

# 从 kg_pv 取，不要再手写一份。
# 这里原来留着影视项目的四家公司（光线传媒/万达电影/华策影视/博纳影业），
# 是复制工程时漏改的：重排特征里的 `doc_match`（问题点名的公司出现在本文档里）
# 对光伏 query 恒为 0 —— 每块都加到 0，等于把重排最可靠的一个信号关掉了。
# 而 W_DOC=0.10 本该把「问隆基却召回通威」的块压下去，
# 现在它什么都不做，重排就退化成纯 IDF 覆盖度排序。
# 39 家全覆盖：漏掉的公司 query 会让 q_companies=[]，W_DOC 这个
# 最可靠的重排信号静默归零（影视域踩过的坑，别在光伏域重演）。
from src.companies import ALL_COMPANIES as COMPANIES  # noqa: E402
COMPANIES = tuple(COMPANIES)


@dataclass
class Hit:
    chunk_id: str
    chunk: dict
    rrf: float = 0.0
    bm25_rank: int | None = None
    vec_rank: int | None = None
    features: dict = field(default_factory=dict)
    final: float = 0.0

    @property
    def text(self) -> str:
        return self.chunk["text"]

    def as_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.chunk["doc_id"],
            "page": self.chunk["page"],
            "section": self.chunk["section"],
            "kind": self.chunk["kind"],
            "text": self.chunk["text"],
            "rrf": round(self.rrf, 5),
            "bm25_rank": self.bm25_rank,
            "vec_rank": self.vec_rank,
            "features": {k: round(v, 4) for k, v in self.features.items()},
            "final": round(self.final, 4),
        }


def rrf_fuse(bm25_hits: list[dict], vec_hits: list[dict], k: int = RRF_K,
             w_bm25: float = W_RRF_BM25,
             w_vec: float = W_RRF_VEC) -> dict[str, Hit]:
    """加权倒数排名融合：score(d) = Σ w_i / (k + rank_i(d))"""
    merged: dict[str, Hit] = {}
    for h in bm25_hits:
        cid = h["chunk_id"]
        if cid not in merged:
            merged[cid] = Hit(chunk_id=cid, chunk=h["chunk"])
        merged[cid].rrf += w_bm25 / (k + h["rank"])
        merged[cid].bm25_rank = h["rank"]
    for h in vec_hits:
        cid = h["chunk_id"]
        if cid not in merged:
            merged[cid] = Hit(chunk_id=cid, chunk=h["chunk"])
        merged[cid].rrf += w_vec / (k + h["rank"])
        merged[cid].vec_rank = h["rank"]
    return merged


def _norm(vals: dict[str, float]) -> dict[str, float]:
    if not vals:
        return {}
    lo, hi = min(vals.values()), max(vals.values())
    if hi - lo < 1e-9:
        return {k: 1.0 for k in vals}
    return {k: (v - lo) / (hi - lo) for k, v in vals.items()}


def feature_rerank(query: str, hits: dict[str, Hit],
                   bm25_hits: list[dict], vec_hits: list[dict],
                   idf_fn=None) -> list[Hit]:
    """特征加权重排。

    核心特征是 IDF 加权覆盖：query 里"八仙""唐探1900"这类稀有词的命中，
    比"2025""营业收入"这种到处都有的词重要得多。不加权的话，
    一段到处提"营业收入"的审计说明会把真正含答案的那张表挤掉。
    """
    q_tokens = set(tokenize(query))
    bm25_raw = {h["chunk_id"]: h["score"] for h in bm25_hits}
    vec_raw = {h["chunk_id"]: h["score"] for h in vec_hits}
    bm25_n, vec_n = _norm(bm25_raw), _norm(vec_raw)
    rrf_n = _norm({cid: h.rrf for cid, h in hits.items()})

    import re
    strong = re.findall(r"《[^》]+》|[A-Za-z_]{3,}|\d+(?:\.\d+)?%?", query)
    q_companies = [c for c in COMPANIES if c in query]
    wants_number = any(w in query for w in NUM_HINT)
    total_idf = sum(idf_fn(t) for t in q_tokens) if (idf_fn and q_tokens) else 0.0

    for cid, h in hits.items():
        raw = h.chunk.get("text") or h.chunk.get("raw_text", "")
        c_tokens = set(tokenize(raw))
        common = q_tokens & c_tokens
        if idf_fn and total_idf > 0:
            coverage = sum(idf_fn(t) for t in common) / total_idf
        else:
            coverage = len(common) / len(q_tokens) if q_tokens else 0.0
        exact = (sum(1 for s in strong if s in raw) / len(strong)) if strong else 0.0
        doc = h.chunk["doc_id"]
        doc_match = (sum(1 for c in q_companies if c in doc) / len(q_companies)
                     if q_companies else 0.0)
        table = (1.0 if h.chunk.get("kind") == "table" else 0.0) if wants_number else 0.0
        hit_head = sum(1 for f in HEADLINE_FINGERPRINT if f in raw)
        headline = (hit_head / len(HEADLINE_FINGERPRINT)
                    if any(m in query for m in HEADLINE_METRICS) else 0.0)

        h.features = {
            "coverage": coverage, "exact": exact, "doc_match": doc_match,
            "table": table, "headline": headline,
            "bm25": bm25_n.get(cid, 0.0), "vec": vec_n.get(cid, 0.0),
            "rrf": rrf_n.get(cid, 0.0),
        }
        feat = (W_COVERAGE * coverage + W_EXACT * exact + W_DOC * doc_match
                + W_TABLE * table + W_HEADLINE * headline
                + W_BM25 * h.features["bm25"] + W_VEC * h.features["vec"])
        # 与 RRF 名次混合：纯特征重排容易把好结果整批掀翻，
        # 混入 RRF 相当于给它一个"不许偏离原排序太远"的锚点。
        h.final = BLEND * feat + (1 - BLEND) * h.features["rrf"]
    return sorted(hits.values(), key=lambda x: -x.final)


def retrieve_by_doc(query: str, docs: list[str], per_doc: int = 2) -> dict:
    """跨文档对比模式：对每份文档单独召回，保证每家都有代表块进上下文。

    普通 top-k 检索会被高分文档垄断，问"四家公司谁的营收最高"时
    可能只召回一家公司的内容，模型只能拿这一家下结论 —— 这是
    跨文档比较类问题最常见的翻车方式。

    注意：这里按 doc_id 前缀在 Python 侧过滤，而不是用 Qdrant 的 payload filter。
    因为 doc_id 带"《公司名：2025年年度报告》"这样的后缀，精确匹配对不上；
    在 50 条候选里做前缀过滤的成本可以忽略。
    """
    from src.index.vector import search as vsearch

    picked: list[dict] = []
    for d in docs:
        # 按公司做库内过滤检索，而不是从全局 top-50 里挑：
        # 全局检索时该公司可能一条都进不了前 50，横向对比就缺一家。
        cands = vsearch(query, top_k=max(per_doc * 3, 6), company=d)
        if not cands:
            continue

        def rank(h):
            txt = h["chunk"].get("text") or ""
            fp = sum(1 for f in HEADLINE_FINGERPRINT if f in txt)
            is_head_table = 1 if (h["chunk"].get("kind") == "table" and fp >= 2) else 0
            return (-is_head_table, -fp, -h["score"])

        best = sorted(cands, key=rank)[:per_doc]
        for n, h in enumerate(best):
            c = dict(h["chunk"])
            c["final"] = round(h["score"], 4)
            c["features"] = {"doc_rank": n, "headline": 1.0 if n == 0 else 0.0}
            picked.append(c)
    return {"query": query, "results": picked, "per_doc": per_doc, "docs": docs}


def retrieve(query: str, top_k: int = 8, recall_n: int = RECALL_N,
             use_rerank: bool = True, w_bm25: float = W_RRF_BM25,
             company: str | None = None) -> dict:
    """完整混合检索链路，返回结构化过程（供前端可视化与评测）。

    `company` 非空时把召回池限制在该公司的文档内。理由是实测出来的跨公司污染：
    问「天合光能第四季度扣除非经常性损益后的净利润是多少」，向量和 BM25 都把
    **大全能源 P9 的分季度主要财务数据**排在前面——因为那一页的表格结构和问法
    最像，而检索阶段不知道「问的是哪家公司」。答案层能标红（check_company_
    attribution 会命中 mismatch），但它给出的是别家的数字，溯源角标还指向别家
    年报，这是最坏的一种错：看起来有据可查。
    """
    idx = BM25.load()
    bm25_hits = idx.search(query, top_k=recall_n)
    if company:
        kept = [h for h in bm25_hits if h["chunk"]["doc_id"].startswith(company)]
        # 过滤后为空说明公司名和 doc_id 对不上（换了语料命名），
        # 这时宁可保留全量也不要让 BM25 这一路整个消失。
        bm25_hits = kept or bm25_hits
    vec_hits = vec_search(query, top_k=recall_n, company=company)

    fused = rrf_fuse(bm25_hits, vec_hits, w_bm25=w_bm25)
    if use_rerank:
        ranked = feature_rerank(query, fused, bm25_hits, vec_hits,
                                idf_fn=idx.idf_of)
    else:
        ranked = sorted(fused.values(), key=lambda x: -x.rrf)

    return {
        "query": query,
        "bm25_hits": [{"chunk_id": h["chunk_id"], "rank": h["rank"],
                       "score": round(h["score"], 3),
                       "doc_id": h["chunk"]["doc_id"],
                       "section": h["chunk"]["section"]} for h in bm25_hits],
        "vec_hits": [{"chunk_id": h["chunk_id"], "rank": h["rank"],
                      "score": round(h["score"], 3),
                      "doc_id": h["chunk"]["doc_id"],
                      "section": h["chunk"]["section"]} for h in vec_hits],
        "results": [h.as_dict() for h in ranked[:top_k]],
        "stats": {
            "bm25_recall": len(bm25_hits),
            "vec_recall": len(vec_hits),
            "fused": len(fused),
            "overlap": len({h["chunk_id"] for h in bm25_hits}
                           & {h["chunk_id"] for h in vec_hits}),
        },
    }


if __name__ == "__main__":
    import json
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "光线传媒 2025 年营业收入是多少"
    out = retrieve(q)
    print(f"query: {q}")
    print(f"stats: {out['stats']}")
    for i, r in enumerate(out["results"], 1):
        print(f"\n[{i}] {r['doc_id']} P{r['page']} | {r['section']} | "
              f"final={r['final']} bm25={r['bm25_rank']} vec={r['vec_rank']}")
        print(r["text"][:200].replace("\n", " "))
