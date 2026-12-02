"""ChromaDB 后端冒烟探测：验证 API 契约与「不启用本地 embedding 模型」硬约束。

    python tools/chroma_probe.py

用临时目录跑，不碰 data/chroma，也不调用在线 API（向量用随机数构造，
只验证存储/查询层的语义）。真正的在线向量由 src.llm.embed() 提供。

要验证的 5 件事：
1. chromadb 可 import，PersistentClient 可用；
2. get_or_create_collection(embedding_function=None) 被接受且默认 EF 被禁用；
3. add/query 显式传 1024 维向量能落盘并查回；
4. cosine distance → score 的换算方向正确；
5. where 过滤、delete_collection 语义正确。
"""

from __future__ import annotations

import random
import shutil
import sys
import tempfile
from pathlib import Path


def main() -> int:
    import chromadb
    from chromadb.config import Settings

    print(f"chromadb {chromadb.__version__} / python {sys.version.split()[0]}")
    tmp = Path(tempfile.mkdtemp(prefix="chroma_probe_"))
    ok = True
    try:
        client = chromadb.PersistentClient(
            path=str(tmp), settings=Settings(anonymized_telemetry=False))

        # 1. 显式禁用默认 ONNX MiniLM EF（384 维），否则会偷偷用本地模型。
        try:
            col = client.get_or_create_collection(
                name="probe",
                embedding_function=None,
                metadata={"hnsw:space": "cosine"},
            )
            print("[OK]   embedding_function=None，cosine 空间")
        except Exception as e:
            print(f"[FAIL] get_or_create_collection: {type(e).__name__}: {e}")
            return 1

        # collection 上不应挂任何可调用的 embedding function。
        ef = getattr(col, "_embedding_function", None)
        print(f"       collection._embedding_function = {ef!r}")
        if ef is not None and callable(ef):
            print("[WARN] 仍绑定了 embedding function，add 时必须显式传 embeddings")

        # 2. 显式传在线算好的 1024 维向量，metadata 只收标量。
        rnd = random.Random(42)
        v1 = [rnd.random() for _ in range(1024)]
        v2 = [rnd.random() for _ in range(1024)]
        try:
            col.add(
                ids=["0", "1"],
                embeddings=[v1, v2],
                metadatas=[
                    {"company": "大全能源", "page": 9, "text": "净利润为负"},
                    {"company": "天合光能", "page": 10, "text": "扣非净利润"},
                ],
            )
            print(f"[OK]   add 2 条 1024 维，count={col.count()}")
        except Exception as e:
            print(f"[FAIL] add: {type(e).__name__}: {e}")
            return 1

        # 3. query 显式传 query_embeddings + where 过滤。
        try:
            res = col.query(
                query_embeddings=[v1], n_results=2,
                where={"company": {"$eq": "大全能源"}},
                include=["metadatas", "distances"],
            )
            ids = res["ids"][0]
            dists = res["distances"][0]
            metas = res["metadatas"][0]
            print(f"[OK]   query(where company=大全能源) ids={ids}")
        except Exception as e:
            print(f"[FAIL] query: {type(e).__name__}: {e}")
            return 1

        if list(ids) != ["0"]:
            print(f"[WARN] where 过滤返回 {ids}，期望只含 '0'（Chroma 版本差异需确认）")
            ok = False

        # 4. distance 越小越像；score = 1 - distance 必须越大越好。
        if dists:
            score = 1.0 - float(dists[0])
            print(f"[OK]   distance={dists[0]:.6f} -> score={score:.6f}（自查询应接近 1）")
            if not 0.0 < score <= 1.0001:
                print("[WARN] score 不在 (0,1]，需确认 hnsw:space 是否为 cosine")
                ok = False
        if metas and metas[0].get("company") != "大全能源":
            print("[FAIL] metadata 往返丢失")
            return 1

        # 5. 无过滤查询 + 删除 collection。
        allres = col.query(query_embeddings=[v1], n_results=2,
                           include=["metadatas", "distances"])
        print(f"[OK]   无过滤 query ids={allres['ids'][0]}")
        client.delete_collection("probe")
        print("[OK]   delete_collection")

        # 6. 副作用检查：本地 ONNX EF 不应触发模型下载。
        cache = Path.home() / ".cache" / "chroma" / "onnx_models"
        print(f"[OK]   本地 ONNX 模型缓存存在: {cache.exists()}（存在即属异常，需排查）")
        if cache.exists():
            ok = False
        print(f"[OK]   onnxruntime 已加载进进程: {'onnxruntime' in sys.modules}"
              f"（仅作为库依赖允许，不得作为推理后端）")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n结论:", "PASS" if ok else "有 WARN，见上")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
