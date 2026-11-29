"""embedding 模型 A/B：不建索引，直接在内存里算召回。

为什么要有这个脚本：换 embedding 模型的代价不是调用费，是**重建向量索引**
（本机 Qdrant 本地模式写入约 13ms/点，4500 个点十几分钟）。为了比较两个模型的
召回就重跑一遍索引，试三次就是半个多小时——而且失败了你连为什么都不知道。

这里把「向量化」和「检索」拆开：只算 embedding（缓存可复用），
余弦相似度直接用 numpy 算。这和 Qdrant 的 COSINE 是同一件事，
所以排出来的名次和线上一致（同一个模型、同一批切片）。

用法：
    python tools/embed_ab.py BAAI/bge-m3 Qwen/Qwen3-Embedding-0.6B
    python tools/embed_ab.py --all        # 跑内置的几个候选
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import llm                      # noqa: E402
from src.eval.run_eval import load_set   # noqa: E402

CANDIDATES = [
    "BAAI/bge-m3",
    "Qwen/Qwen3-Embedding-0.6B",
    "Qwen/Qwen3-Embedding-4B",
]


def _switch(model: str) -> float:
    """切到指定模型（只改内存里的配置，不动 .env）。返回耗时秒数。"""
    llm.EMBED_MODEL = model
    llm.CACHE_TAG = hashlib.md5(
        f"{llm.EMBED_BACKEND}|{model}".encode()).hexdigest()[:8]
    return 0.0


def _vectors(model: str, texts: list[str]) -> tuple[np.ndarray, float]:
    _switch(model)
    t = time.perf_counter()
    vecs = np.asarray(llm.embed(texts, batch=llm.EMBED_BATCH), dtype=np.float32)
    return vecs, time.perf_counter() - t


def _evaluate(model: str, texts: list[str], rows: list[dict],
              items: list[dict], k: int = 5) -> dict:
    V, secs = _vectors(model, texts)
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
    dim = V.shape[1]

    hits, mrrs = 0, []
    by_type: dict[str, list[int]] = {}
    misses = []
    for it in items:
        q = np.asarray(llm.embed([it["q"]], batch=1)[0], dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-9
        sims = V @ q
        top = np.argpartition(-sims, k)[:k]
        top = top[np.argsort(-sims[top])]

        want = {(e[0], int(e[1])) for e in it["evidence"]}
        rank = 0
        for i, idx in enumerate(top, 1):
            r = rows[idx]
            if (r["doc_id"], int(r["page"])) in want:
                rank = i
                break
        ok = bool(rank) or not want
        hits += int(ok)
        mrrs.append(1.0 / rank if rank else 0.0)
        by_type.setdefault(it["type"], []).append(int(ok))
        if not ok:
            misses.append(it["q"])

    return {
        "model": model, "dim": dim, "embed_s": round(secs, 1),
        "recall": round(hits / len(items), 3),
        "mrr": round(sum(mrrs) / len(mrrs), 3),
        "by_type": {t: round(sum(v) / len(v), 2) for t, v in by_type.items()},
        "misses": misses,
    }


def main(argv: list[str]) -> int:
    models = CANDIDATES if not argv or argv[0] == "--all" else argv
    rows = [json.loads(l) for l in
            (ROOT / "data" / "chunks.jsonl").open(encoding="utf-8")]
    texts = [r["text"] for r in rows]
    items = load_set("all")
    print(f"{len(texts)} 个切片 / {len(items)} 道题\n")

    out = []
    for m in models:
        try:
            r = _evaluate(m, texts, rows, items)
        except Exception as e:               # noqa: BLE001
            print(f"{m}: 失败 {type(e).__name__}: {e}")
            continue
        out.append(r)
        print(f"{r['model']:28s} dim={r['dim']:<5} "
              f"recall@5={r['recall']:.3f} mrr={r['mrr']:.3f} "
              f"({r['embed_s']}s)")
        print(f"    by_type {r['by_type']}")
        if r["misses"]:
            print(f"    未命中 {len(r['misses'])} 题: {r['misses'][:3]}")

    if len(out) > 1:
        print("\n按 recall@5 / mrr 排序：")
        for r in sorted(out, key=lambda x: (-x["recall"], -x["mrr"])):
            print(f"  {r['recall']:.3f} / {r['mrr']:.3f}  {r['model']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
