"""BM25 稀疏检索（自实现）。

为什么不用 rank_bm25 库：
1. 需要中文分词 + 领域词典，库默认按空格切词，中文直接用等于废了；
2. 需要能对"标题/章节"字段加权（BM25F 思路），库不支持；
3. 面试时每一行都能解释，比调包有价值。

公式：score = Σ IDF(t) * tf*(k1+1) / (tf + k1*(1 - b + b*dl/avgdl))
IDF(t) = ln(1 + (N - df + 0.5) / (df + 0.5))   —— 加 1 保证非负

**存储结构（v2）**
倒排表用 CSR 扁平数组，不是 `dict[str, list[tuple[int, float]]]`：

    term_row : dict[str, int]       词项 → 行号
    ptr      : int32[n_terms+1]     CSR 偏移，词项 r 的倒排是 [ptr[r], ptr[r+1])
    post_idx : int32[n_entries]     切片下标
    post_tf  : float32[n_entries]   tf
    idf      : float64[n_terms]

为什么改：Python 的 `(int, float)` 元组一条要 131 字节（元组 56 + float 24 + int 28 + list 槽 8），
38.3 万条倒排就是 50.3 MB。同样的数据放 int32+float32 是 8 字节/条 = 3.1 MB，**16 倍**。
再加上不再自己存一份完整切片（改用 `src.index.store` 的唯一副本），
单切片占用从 15.1 KB 降到 1.6 KB —— 3000 份年报的常驻内存从 28 GB 降到约 3 GB。

评分循环同时从「Python 逐条累加」换成 numpy 向量化，顺带解决了大库下
高频词倒排表扫一遍要几百毫秒的问题（见 README 的规模测算）。
"""

from __future__ import annotations

import json
import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.index.store import chunk_store
from src.index.text_utils import tokenize

ROOT = Path(__file__).resolve().parents[2]  # 项目根，随文件位置推导
CHUNKS = ROOT / "data" / "chunks.jsonl"
INDEX = ROOT / "data" / "bm25.pkl"
FORMAT = 2  # 存储格式版本；改了布局就 +1，load() 会拒绝旧索引并提示重建

K1 = 1.5
B = 0.75
# 章节标题里的词权重放大：标题命中的信息量远高于正文偶然出现
SECTION_BOOST = 2.0


class BM25:
    format = FORMAT

    def __init__(self, chunks: list[dict]):
        self.chunk_ids: list[str] = []
        self.term_row: dict[str, int] = {}
        self.n = len(chunks)
        self.doc_len = np.zeros(self.n, dtype=np.float64)
        self.avgdl = 0.0
        self._build(chunks)

    # ---------------- 构建 ----------------

    def _build(self, chunks: list[dict]) -> None:
        # 先按老结构收集，转成 CSR 后立刻释放临时对象。
        # 构建期的内存峰值不是问题（离线跑一次），检索期的常驻才是。
        tmp: dict[str, list[tuple[int, float]]] = defaultdict(list)
        total = 0.0
        for i, c in enumerate(chunks):
            self.chunk_ids.append(c["chunk_id"])
            body = Counter(tokenize(c["raw_text"]))
            head = Counter(tokenize(f"{c['doc_id']} {c['section'] or ''}"))
            tf: Counter[str] = Counter()
            for t, v in body.items():
                tf[t] += float(v)
            for t, v in head.items():
                tf[t] += v * SECTION_BOOST
            length = sum(tf.values()) or 1.0
            self.doc_len[i] = length
            total += length
            for t, v in tf.items():
                tmp[t].append((i, v))
        self.avgdl = total / max(self.n, 1)

        # ---- 转 CSR ----
        n_terms = len(tmp)
        self.term_row = {t: r for r, t in enumerate(tmp)}
        ptr = np.zeros(n_terms + 1, dtype=np.int32)
        ptr[1:] = [len(pl) for pl in tmp.values()]
        np.cumsum(ptr, out=ptr)          # ptr[r] = 词项 r 的起始下标
        entries = int(ptr[-1])

        post_idx = np.empty(entries, dtype=np.int32)
        post_tf = np.empty(entries, dtype=np.float32)
        for t, r in self.term_row.items():
            pl = tmp[t]
            s, e = int(ptr[r]), int(ptr[r + 1])
            post_idx[s:e] = [x[0] for x in pl]
            post_tf[s:e] = [x[1] for x in pl]

        self.ptr = ptr
        self.post_idx = post_idx
        self.post_tf = post_tf
        self.n_terms = n_terms

        # IDF 用 math.log 而不是 np.log：两者都是 C 库的 log，
        # 但保留 math 能保证和重构前的分数**逐位一致**，方便比对回归。
        df = np.diff(ptr)
        self.idf = np.array(
            [math.log(1 + (self.n - int(d) + 0.5) / (int(d) + 0.5)) for d in df],
            dtype=np.float64)
        self.default_idf = math.log(1 + (self.n + 0.5) / 0.5)
        del tmp

    # ---------------- 查询 ----------------

    def idf_of(self, token: str) -> float:
        r = self.term_row.get(token)
        return float(self.idf[r]) if r is not None else self.default_idf

    def search(self, query: str, top_k: int = 50) -> list[dict]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        scores = np.zeros(self.n, dtype=np.float64)
        touched = False
        # `sorted(set(...))` 而不是裸 `set(...)`：Python 的字符串哈希带进程级随机盐
        # （PYTHONHASHSEED），set 的迭代顺序每个进程都不一样，浮点累加顺序一变，
        # 分数就在第 16 位有效数字上飘。分数差 1e-16 不改变答案，但它让
        # 「改动前后逐位比较」变成一件做不到的事——上一次重构就是这么被绊住的。
        # 排序的代价是 10 来个词的一次比较，换回的是跨进程可复现。
        for t in sorted(set(q_tokens)):
            r = self.term_row.get(t)
            if r is None:
                continue
            s, e = int(self.ptr[r]), int(self.ptr[r + 1])
            if s == e:
                continue
            ids = self.post_idx[s:e]        # 同一词项内切片下标必不重复
            # 必须显式转 float64：NumPy 2.x（NEP 50）把 Python 标量当"弱类型"，
            # `php_float * float32_array` 的结果仍是 **float32**。
            # 踩过这个坑——tf 在 float32 里做乘法，分数在第 7 位有效数字上飘 1e-7，
            # 表面看是"重构无损"，实际排序会在并列处悄悄换位。
            tf = self.post_tf[s:e].astype(np.float64)
            dl = self.doc_len[ids]
            denom = tf + K1 * (1.0 - B + B * dl / self.avgdl)
            scores[ids] += float(self.idf[r]) * tf * (K1 + 1.0) / denom
            touched = True
        if not touched:
            return []

        nz = np.flatnonzero(scores)
        if nz.size == 0:
            return []
        k = min(top_k, nz.size)
        cand = nz[np.argpartition(-scores[nz], k - 1)[:k]] if nz.size > k else nz
        # 主键分数降序、次键切片下标升序：并列时给确定的名次，
        # 免得同一问题两次检索返回的顺序不一样（演示时最忌讳这个）。
        order = cand[np.lexsort((cand, -scores[cand]))]

        store = chunk_store()
        # 一次 IN 查询取回全部 top-k 正文；逐个 .get() 是 50 次主键查询。
        cids = [self.chunk_ids[i] for i in order]
        got = store.get_many(cids)
        out = []
        for rank, (i, cid) in enumerate(zip(order, cids), 1):
            chunk = got.get(cid)
            if chunk is None:
                # 索引和 chunks.jsonl 不同步时（重切片了但没重建索引），
                # 这里不静默跳过——静默会让检索结果莫名变少，比报错难查得多。
                raise RuntimeError(
                    f"BM25 索引里的 {cid} 不在 data/chunks.jsonl 中，"
                    f"索引与切片已不同步。重建：python -m src.index.bm25")
            out.append({"chunk_id": cid, "score": float(scores[i]),
                        "rank": rank, "chunk": chunk})
        return out

    # ---------------- 持久化 ----------------

    def save(self, path: Path = INDEX) -> None:
        # 以 `python -m src.index.bm25` 方式构建时 __module__ 是 __main__，
        # pickle 出来在别处加载会找不到类。统一改回真实模块路径。
        self.__class__.__module__ = "src.index.bm25"
        with path.open("wb") as fp:
            pickle.dump(self, fp)

    @staticmethod
    def load(path: Path = INDEX) -> "BM25":
        """带缓存的加载。原因是一次反序列化要 1 秒多，而这个函数在**每次提问**
        都会走到（hybrid.retrieve 开头），等于每一轮问答白扔一秒——不是检索慢，
        是重复读盘。缓存键带上 mtime/size：重建索引后不用重启服务也能吃到新的，
        否则调试时会出现「重建了但行为没变」的假象。"""
        st = path.stat()
        key = (str(path), st.st_mtime_ns, st.st_size)
        if BM25._cache_key == key and BM25._cache is not None:
            return BM25._cache
        with path.open("rb") as fp:
            idx = pickle.load(fp)
        if getattr(idx, "format", 0) != FORMAT:
            raise RuntimeError(
                f"{path} 是旧存储格式（v{getattr(idx, 'format', '?')}），"
                f"当前代码要 v{FORMAT}。重建：python -m src.index.bm25")
        BM25._cache, BM25._cache_key = idx, key
        return idx

    _cache: "BM25 | None" = None
    _cache_key: tuple | None = None

    # ---------------- 诊断 ----------------

    def size_report(self) -> dict:
        """各部分实际占多少，用来验证优化有没有落地。"""
        n_ent = int(self.post_idx.size)
        return {
            "chunks": self.n,
            "terms": self.n_terms,
            "postings": n_ent,
            "chunk_ids_MB": round(sum(56 + len(s) for s in self.chunk_ids) / 1e6, 2),
            "term_row_MB": round(self.n_terms * 88 / 1e6, 2),
            "ptr_MB": round(self.ptr.nbytes / 1e6, 2),
            "post_idx_MB": round(self.post_idx.nbytes / 1e6, 2),
            "post_tf_MB": round(self.post_tf.nbytes / 1e6, 2),
            "idf_MB": round(self.idf.nbytes / 1e6, 2),
            "doc_len_MB": round(self.doc_len.nbytes / 1e6, 2),
        }


def build() -> BM25:
    chunks = [json.loads(l) for l in CHUNKS.open(encoding="utf-8")]
    idx = BM25(chunks)
    idx.save()
    rep = idx.size_report()
    print(f"BM25 索引完成: {idx.n} chunks, {idx.n_terms} 个词项, "
          f"{rep['postings']} 条倒排, avgdl={idx.avgdl:.1f}")
    print(f"  内存: " + " · ".join(f"{k.replace('_MB','')} {v}MB"
                                   for k, v in rep.items() if k.endswith("_MB")))
    return idx


if __name__ == "__main__":
    # 用 python -m 跑时，本模块既是 __main__ 又是 src.index.bm25，
    # 会存在两个 BM25 类对象，pickle 时会报 "not the same object"。把两处对齐。
    import sys
    from src.index import bm25 as _self
    _self.BM25 = BM25
    sys.modules["__main__"].BM25 = BM25
    _self.build()
