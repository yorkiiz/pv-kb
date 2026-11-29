"""建索引前的第一步：先花 3 秒确认 embedding 接口真的通。

45 分钟的重建跑到第 400 个请求才发现 Key 是错的，是没有意义的浪费。
这个脚本只做四件事：读配置 → 打一个 3 条的小批量 → 报维度 → 报耗时。

用法：
    python tools/embed_smoke.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import llm  # noqa: E402


def main() -> int:
    print(f"后端      {llm.EMBED_BACKEND}")
    print(f"模型      {llm.EMBED_MODEL}")
    print(f"地址      {llm.EMBED_BASE if llm.EMBED_BACKEND == 'openai' else llm.HOST}")
    print(f"批量/并发 {llm.EMBED_BATCH} / {llm.EMBED_WORKERS}")

    if llm.EMBED_BACKEND == "openai" and not llm.EMBED_KEY:
        print("\n[FAIL] 没读到 API Key。检查 .env 里的 RAG_EMBED_KEY。")
        return 1

    probe = ["隆基绿能 2025 年组件出货量",
             "多晶硅致密料市场均价",
             "天合光能分季度主要财务数据"]

    t = time.perf_counter()
    try:
        vecs = llm.embed(probe)
    except Exception as e:                      # noqa: BLE001
        print(f"\n[FAIL] {type(e).__name__}: {e}")
        return 1
    ms = (time.perf_counter() - t) * 1000

    dim = len(vecs[0])
    print(f"\n[OK] {len(vecs)} 条 / {dim} 维 / {ms:.0f} ms")
    print(f"     首条前 4 维 {[round(x, 4) for x in vecs[0][:4]]}")
    if dim != 1024:
        print(f"     注意：维度是 {dim}，与旧索引的 1024 不同，"
              f"整份向量索引都必须重建（本来也在重建）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
