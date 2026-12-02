"""ChromaDB 后端实现（RAG_VECTOR_BACKEND=chroma）。

与 vector_qdrant.py 保持同一套对外契约：build / search / backend，
以及 STORE / META 常量（供 doctor.py 与路由层读取）。

【硬约束：不启用任何本地 embedding 模型】
Chroma 默认会给 collection 绑定一个本地 ONNX MiniLM embedding function
（all-MiniLM-L6-v2，384 维）。本项目所有向量必须由 src.llm.embed() 在线算出，
因此：
  1. get_or_create_collection(embedding_function=None) 显式禁用默认 EF；
  2. add() / query() 一律显式传 embeddings / query_embeddings；
  3. build() 与 search() 都断言 1024 维，非 1024 直接 fail fast；
  4. onnxruntime 只是 chromadb 的库依赖，绝不做推理后端。
一旦看到 384 维或模型下载，说明约束被破坏，属严重故障。

【与 Qdrant 的语义差异（适配层要抹平）】
- Qdrant 点 id 是 int，Chroma 必须是 str；
- Qdrant 返回 score（余弦相似度，越大越好），Chroma 返回 cosine distance
  （= 1 - 相似度，越小越好），这里统一转成 score = 1 - distance；
- Qdrant payload 可存任意结构，Chroma metadata 只收标量（str/int/float/bool）
  且不接受 None，空值统一写 ""；
- Qdrant 的 payload filter 有索引，Chroma 的 where 是 metadata 扫描，
  按公司过滤在大规模下更慢（阶段 5.5 规模压测要量这一项）。
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from src.companies import company_of
from src.llm import EMBED_BACKEND, EMBED_MODEL, embed

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "data" / "chroma"
COLLECTION = "chunks"
META = STORE / "embed_meta.json"
# 当前在线 embedding 模型 Qwen3-Embedding-0.6B 的维度。
# 换 embedding 模型时同步改这里；它同时是「本地 EF 是否被误启用」的探针。
EXPECTED_DIM = int(os.environ.get("RAG_EMBED_DIM", "1024"))

_client_obj = None
_collection_obj = None
_lock = threading.Lock()


def backend() -> str:
    return f"chroma-local:{STORE}"


def _client():
    """PersistentClient 单例。import 放在函数里，默认 qdrant 后端不需要 chromadb。"""
    global _client_obj
    if _client_obj is not None:
        return _client_obj
    with _lock:
        if _client_obj is None:
            import chromadb
            from chromadb.config import Settings
            STORE.mkdir(parents=True, exist_ok=True)
            _client_obj = chromadb.PersistentClient(
                path=str(STORE),
                settings=Settings(anonymized_telemetry=False),
            )
    return _client_obj


def _scalar(v):
    """Chroma metadata 只收标量且不接受 None，统一清洗。"""
    if v is None:
        return ""
    if isinstance(v, (str, int, float, bool)):
        return v
    return str(v)


def _metadata(c: dict) -> dict:
    """把 Qdrant payload 的字段原样搬过来，下游 h["chunk"] 的结构不能变。"""
    return {
        "chunk_id": _scalar(c["chunk_id"]),
        "doc_id": _scalar(c["doc_id"]),
        # company 是按公司过滤检索的唯一依据，字段名和取值必须和 Qdrant 一致。
        # 走 src.companies.company_of()：39 家全覆盖，且绝不返回空串。
        # 旧实现遍历写死的 7 家 CORE_COMPANIES，32 家公司会静默落空串，
        # 导致 where 过滤返回 0 条、角标回溯找不到来源。
        "company": _scalar(company_of(c["doc_id"])),
        "source": _scalar(c.get("source", "")),
        "page": int(c.get("page", 0)),
        "section": _scalar(c.get("section", "")),
        "kind": _scalar(c.get("kind", "")),
        "text": _scalar(c.get("text", "")),
        "raw_text": _scalar(c.get("raw_text", "")),
    }


def _get_collection(dim: int | None = None, create: bool = False):
    """取 collection；create=True 时先删旧 collection 再按 cosine 空间重建。

    全量 build 直接重建，比「复用 + 清理幽灵点」更简单可靠：
    Chroma 没有 Qdrant 本地目录删不掉的问题，也不需要按序号补删残留点。
    """
    global _collection_obj
    client = _client()
    need = create or _collection_obj is None
    if not need:
        return _collection_obj
    with _lock:
        if create:
            try:
                client.delete_collection(COLLECTION)
            except Exception:
                pass
        kwargs = {
            "name": COLLECTION,
            "embedding_function": None,          # 禁用本地 ONNX MiniLM
            "metadata": {"hnsw:space": "cosine", "dim": dim or EXPECTED_DIM},
        }
        _collection_obj = client.get_or_create_collection(**kwargs)
    return _collection_obj


def build() -> None:
    chunks = [json.loads(l) for l in
              (ROOT / "data" / "chunks.jsonl").open(encoding="utf-8")]
    texts = [c["text"] for c in chunks]
    print(f"待向量化 {len(texts)} 条 -> {backend()} | "
          f"{EMBED_BACKEND}/{EMBED_MODEL}")
    vecs = embed(texts)
    dim = len(vecs[0])
    if dim != EXPECTED_DIM:
        raise RuntimeError(
            f"在线 embedding 维度 {dim} != 期望 {EXPECTED_DIM}。"
            f"若看到 384，说明 Chroma 默认本地 ONNX MiniLM EF 被触发（严格禁止）；"
            f"若换了 embedding 模型，改 RAG_EMBED_DIM 并重建索引。")
    print(f"dim={dim}（在线计算，未启用本地模型）")

    col = _get_collection(dim=dim, create=True)
    ids = [str(i) for i in range(len(chunks))]      # Chroma 的 id 必须是 str
    metas = [_metadata(c) for c in chunks]
    # 单次 add 有批大小上限，256 一批稳妥；显式传 embeddings 是硬约束，
    # 绝不能让 Chroma 自己调用 embedding_function 去算。
    for s in range(0, len(ids), 256):
        col.add(ids=ids[s:s + 256],
                embeddings=vecs[s:s + 256],
                metadatas=metas[s:s + 256])
        if (s // 256) % 4 == 0:
            print(f"  写入 {min(s + 256, len(ids))}/{len(ids)}", flush=True)

    total = col.count()
    if total != len(ids):
        raise RuntimeError(f"Chroma 写入后点数 {total} != {len(ids)}，索引不完整")
    print(f"向量索引完成: {total} 条 -> {backend()}")

    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps({
        "backend": EMBED_BACKEND,
        "model": EMBED_MODEL,
        "dim": dim,
        "chunks": total,
        "storage": backend(),
        "vector_backend": "chroma",
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"索引来源已记录: {EMBED_MODEL} ({EMBED_BACKEND}, dim={dim})")


def search(query: str, top_k: int = 50, doc_filter: str | None = None,
           company: str | None = None) -> list[dict]:
    if not META.exists():
        raise RuntimeError(
            f"Chroma 索引未建（缺 {META}），先跑 python -m src.index.vector 重建。")

    col = _get_collection()
    qv = embed([query])[0]
    if len(qv) != EXPECTED_DIM:
        raise RuntimeError(
            f"查询向量维度 {len(qv)} != 期望 {EXPECTED_DIM}："
            f"换了 embedding 模型但索引没重建。先跑 python -m src.index.vector。")

    where = None
    if company:
        where = {"company": {"$eq": company}}
    elif doc_filter:
        where = {"doc_id": {"$eq": doc_filter}}

    try:
        res = col.query(
            query_embeddings=[qv],          # 显式传在线向量，不触发本地 EF
            n_results=top_k,
            where=where,
            include=["metadatas", "distances"],
        )
    except Exception as e:
        raise RuntimeError(
            f"Chroma 查询失败（{backend()}）：{e}。"
            f"若报维度不一致，先跑 python -m src.index.vector 重建索引。") from e

    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]
    out: list[dict] = []
    for r, (m, d) in enumerate(zip(metas, dists)):
        chunk = dict(m) if m else {}
        # cosine distance = 1 - cosine similarity，转回「越大越好」的 score。
        # feature_rerank 用 _norm 做 min-max、retrieve_by_doc 用 -score 排序，
        # 方向反了会把整个重排掀翻，且不报错。
        score = 1.0 - float(d)
        out.append({"chunk_id": chunk.get("chunk_id", ""),
                    "score": score, "rank": r + 1, "chunk": chunk})
    return out


if __name__ == "__main__":
    build()
