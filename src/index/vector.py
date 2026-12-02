"""向量检索统一入口：按 RAG_VECTOR_BACKEND 在 Qdrant / ChromaDB 之间路由。

    RAG_VECTOR_BACKEND=qdrant   （默认，零回归，无需额外依赖）
    RAG_VECTOR_BACKEND=chroma   （需先 pip install -r requirements-chroma.txt）

两种后端共用同一份 chunk_id 与同一套对外契约（build / search / backend），
下游 hybrid.py、run_eval.py、app.py、doctor.py 完全不感知后端差异。

为什么用延迟导入：默认后端是 qdrant，此时 import 本模块不应要求装 chromadb；
只有真正切到 chroma 时才加载 vector_chroma（以及它的依赖）。

硬约束（项目约定）：向量一律由 src.llm.embed() 在线计算，1024 维，
不启用任何本地 embedding 模型。Chroma 后端的 embedding_function 必须为 None。
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

BACKEND = os.environ.get("RAG_VECTOR_BACKEND", "qdrant").strip().lower()
if BACKEND not in ("qdrant", "chroma"):
    raise ValueError(
        f"RAG_VECTOR_BACKEND 只能是 qdrant 或 chroma，当前是 {BACKEND!r}")


def _impl():
    """按需加载后端实现。模块缓存保证多次调用只有一次 import 开销。"""
    if BACKEND == "chroma":
        from . import vector_chroma as m
    else:
        from . import vector_qdrant as m
    return m


def name() -> str:
    """当前后端名，给 doctor / stats 显示。"""
    return BACKEND


def build() -> None:
    return _impl().build()


def search(query: str, top_k: int = 50, doc_filter: str | None = None,
           company: str | None = None) -> list[dict]:
    return _impl().search(query, top_k=top_k, doc_filter=doc_filter,
                          company=company)


def backend() -> str:
    """当前后端的存储位置，写进 embed_meta.json 的 storage 字段。"""
    return _impl().backend()


def store_path() -> Path:
    """当前后端的索引目录，供 doctor.py 检查产物是否存在。"""
    return _impl().STORE


def meta_path() -> Path:
    """当前后端的 embed_meta.json 路径（两后端各自独立，避免串读）。"""
    return _impl().META


if __name__ == "__main__":
    build()
