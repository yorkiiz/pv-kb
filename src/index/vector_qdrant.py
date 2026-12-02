"""Qdrant 后端实现（默认向量后端；ChromaDB 见 vector_chroma.py）。

后端选择由 src/index/vector.py 的 RAG_VECTOR_BACKEND 路由：
    qdrant（默认） → 本文件
    chroma          → src/index/vector_chroma.py
两者共用同一份 chunk_id 与同一套 build / search / backend 契约。

Qdrant 的优势（也是它仍是默认后端的原因）：
1. 本地模式（path 参数）不需要起服务，但**代码和生产一模一样**，
   换到真服务只改一个环境变量 `QDRANT_URL` —— 这不是"预留"，是实测可切；
2. 原生支持 payload 过滤且带索引，元数据过滤能下推到检索阶段；
3. 后续要加稀疏向量（sparse vector）做真正的库内混合检索，Qdrant 直接支持。

【为什么必须留一条 server 模式】
本地模式是 LMDB，**同一份索引同一时刻只能被一个进程打开**（文件锁）。
这意味着 uvicorn 只能单 worker：`--workers 4` 会直接报
"You already accessed the storage from same OS process"，
或者更糟——其他 worker 起来后检索悄悄全空。
演示机单进程够用，但这是明确的规模上限，所以：
    QDRANT_URL=http://127.0.0.1:6333  → 走服务，多 worker / 多进程共享
    不设 → 本地文件，零依赖，断网可跑

保持与 BM25 共用同一份 chunk_id，这是混合检索能融合的前提。
"""

from __future__ import annotations

import json
import os
import shutil
import threading
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.companies import company_of
from src.llm import EMBED_BACKEND, EMBED_MODEL, embed

ROOT = Path(__file__).resolve().parents[2]  # 项目根，随文件位置推导
STORE = ROOT / "data" / "qdrant"
COLLECTION = "chunks"
# 记录「这份索引是谁建的」。换了 embedding 模型但忘了重建时，doctor 靠它发现。
META = STORE / "embed_meta.json"

# 服务模式：给了 URL 就直连，否则本地文件。
URL = os.environ.get("QDRANT_URL", "").strip().rstrip("/")
API_KEY = os.environ.get("QDRANT_API_KEY") or None

_client_obj: QdrantClient | None = None
_client_lock = threading.Lock()


def backend() -> str:
    """当前向量后端，给 /api/stats 和 doctor 显示。"""
    return f"server:{URL}" if URL else f"local:{STORE}"


def _client() -> QdrantClient:
    """全局单例。

    原来每次 `search()` 都 `QdrantClient(path=...)`：
    在本地模式下这等于每次查询重新开库、重新抢文件锁、再关掉——
    实测单次检索要多花 30~60 ms，而且并发请求会互相撞锁。
    服务模式下更明显：每次查询新建一个 HTTP 客户端，连接池白建。
    """
    global _client_obj
    if _client_obj is not None:
        return _client_obj
    with _client_lock:
        if _client_obj is None:
            try:
                if URL:
                    c = QdrantClient(url=URL, api_key=API_KEY, timeout=15)
                    c.get_collections()      # 握手：连不上在这里失败，而不是等到检索
                else:
                    c = QdrantClient(path=str(STORE))
            except Exception as e:
                raise RuntimeError(_explain(e)) from e
            _client_obj = c
    return _client_obj


def _explain(e: Exception) -> str:
    """把 qdrant-client 的原始报错翻译成「下一步该做什么」。"""
    msg = str(e)
    if "already accessed" in msg or "lock" in msg.lower():
        return (f"向量索引 {STORE} 正被另一个进程占用（本地文件模式是独占锁）。"
                f"要么停掉那个进程，要么改用服务模式："
                f"先启动 qdrant，再设 QDRANT_URL=http://127.0.0.1:6333 并重建索引。"
                f"原始错误: {msg}")
    if URL:
        return (f"连不上 Qdrant 服务 {URL}（QDRANT_URL 配了但服务没起来？）。"
                f"不想用服务就去掉这个环境变量，回到本地文件模式。"
                f"原始错误: {msg}")
    return msg


def build() -> None:
    chunks = [json.loads(l) for l in
              (ROOT / "data" / "chunks.jsonl").open(encoding="utf-8")]
    texts = [c["text"] for c in chunks]
    print(f"待向量化 {len(texts)} 条 -> {backend()} | "
          f"{EMBED_BACKEND}/{EMBED_MODEL}")
    vecs = embed(texts)
    dim = len(vecs[0])
    print(f"dim={dim}")

    client = _client()
    old_dim = None
    existed = client.collection_exists(COLLECTION)
    if existed:
        old_dim = client.get_collection(COLLECTION).config.params.vectors.size

    if existed and old_dim == dim:
        # 维度一致就直接复用旧 collection：点 id 是顺序号，全量 upsert 就是覆盖写。
        # 不 delete_collection 的理由不只是快——本机安全软件会把 unlink 重定向到
        # 回收站，qdrant 删自己的目录时 fail-closed（实测 SAFE_DELETE_FAIL_CLOSED），
        # 而这一步在 embedding 之后，等于白跑一遍最贵的部分。
        print("复用现有 collection（维度一致），直接覆盖写入")
    else:
        if existed:
            print(f"注意：向量维度从 {old_dim} 变为 {dim}，旧索引必须作废")
            try:
                client.delete_collection(COLLECTION)
            except Exception as e:        # noqa: BLE001
                # 删不掉时的兜底：关客户端释放文件锁，直接删目录再重开。
                client.close()
                shutil.rmtree(STORE, ignore_errors=True)
                if STORE.exists():
                    raise RuntimeError(
                        f"旧向量索引删不掉：{STORE}（{e}）。"
                        f"手工 rm -rf 该目录后重跑 python -m src.index.vector。")
                client = _client()
        client.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

    points = []
    for i, (c, v) in enumerate(zip(chunks, vecs)):
        points.append(PointStruct(
            id=i,
            vector=v,
            payload={
                "chunk_id": c["chunk_id"],
                "doc_id": c["doc_id"],
                # company 字段是按公司过滤检索的唯一依据（跨公司对比要按 doc 分别召回）。
                # 走 src.companies.company_of()：39 家全覆盖，绝不返回空串。
                # 旧实现遍历写死的 7 家，32 家公司会静默落空串，payload filter
                # 返回 0 条，而报错信息是"没结果"不是"字段为空"，极难排查。
                "company": company_of(c["doc_id"]),
                "source": c["source"],
                "page": c["page"],
                "section": c["section"],
                "kind": c["kind"],
                "text": c["text"],
                "raw_text": c["raw_text"],
            },
        ))
    # 逐批 client.upsert 在本地 LMDB 模式下会实时重建 HNSW 图，实测 6 万条
    # 只有 ~500 条/分钟（约 2 小时），而且越写越慢。upload_points 是同一批
    # PointStruct 的并行批量写入，基准实测 78 条/秒（约 4700 条/分钟），
    # 6 万条约 13 分钟，快 9 倍。按 4096 条一段调用，既保留进度打印，
    # 也避免一次性把 6 万个点全喂进线程池；wait=True 保证落盘后再写 meta。
    step = 4096
    for s in range(0, len(points), step):
        client.upload_points(COLLECTION, points=points[s:s + step],
                             batch_size=256, parallel=4, wait=True)
        print(f"  写入 {min(s + step, len(points))}/{len(points)}", flush=True)

    # 兜底清理：点 id 是顺序号，切片变少时上一轮多出来的点会残留成幽灵数据。
    # （delete_collection 在某些环境会被文件操作拦截，不能只依赖它）
    total = client.count(COLLECTION).count
    if total > len(points):
        client.delete(COLLECTION, points_selector=list(range(len(points), total)))
        print(f"清理残留点 {total - len(points)} 个")

    print(f"向量索引完成: {client.count(COLLECTION).count} 条 -> {backend()}")

    import time
    META.parent.mkdir(parents=True, exist_ok=True)   # 服务模式下本地可能还没有这个目录
    META.write_text(json.dumps({
        "backend": EMBED_BACKEND,
        "model": EMBED_MODEL,
        "dim": dim,
        "chunks": len(points),
        # 索引建在哪种存储上。建在服务上却用本地模式查（或反过来），
        # 症状是「索引明明重建了，检索还是老结果」，属于最难归因的一类。
        "storage": backend(),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"索引来源已记录: {EMBED_MODEL} ({EMBED_BACKEND}, dim={dim})")


def search(query: str, top_k: int = 50, doc_filter: str | None = None,
           company: str | None = None) -> list[dict]:
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    client = _client()
    qv = embed([query])[0]
    flt = None
    if company:
        flt = Filter(must=[FieldCondition(key="company",
                                          match=MatchValue(value=company))])
    elif doc_filter:
        flt = Filter(must=[FieldCondition(key="doc_id",
                                          match=MatchValue(value=doc_filter))])
    try:
        hits = client.query_points(
            COLLECTION, query=qv, limit=top_k, query_filter=flt
        ).points
    except Exception as e:
        # 换 embedding 模型后最容易踩的坑：query 向量和索引维度对不上。
        # 原生报错是一句 "expected dim: 1024, got 1536"，不说原因，
        # 这里翻译成可执行的结论。
        try:
            idx_dim = client.get_collection(COLLECTION).config.params.vectors.size
        except Exception:
            idx_dim = "未知"
        raise RuntimeError(
            f"查询向量维度 {len(qv)} 与索引维度 {idx_dim} 不一致："
            f"换了 embedding 模型但索引没重建。"
            f"先跑 python -m src.index.vector 重建向量索引。原始错误: {e}"
        ) from e
    return [
        {"chunk_id": h.payload["chunk_id"], "score": float(h.score),
         "rank": r + 1, "chunk": h.payload}
        for r, h in enumerate(hits)
    ]


if __name__ == "__main__":
    build()
