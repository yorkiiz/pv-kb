"""项目自检：一条命令看清楚「环境对不对、索引在不在、链路通不通」。

用法：
    python doctor.py            # 环境 + 产物检查，不加载模型，几秒出结果
    python doctor.py --full     # 额外做在线冒烟测试（需在线模型 API 可达，约 1 分钟）

任何一项 MISS 都意味着整条链路会在某处崩掉，按提示修即可。
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

OK, MISS, WARN = " OK ", "MISS ", "WARN "
rows: list[tuple[str, str, str]] = []


def add(name: str, status: str, detail: str) -> None:
    rows.append((name, status, detail))


def check_env() -> None:
    v = sys.version_info
    add("Python 版本", OK if v >= (3, 10) else MISS, f"{v.major}.{v.minor}.{v.micro}")

    missing = []
    mods = ["pymupdf4llm", "docx", "openpyxl", "jieba", "numpy",
            "networkx", "fastapi", "uvicorn", "requests"]
    # 向量后端是可选的：默认 qdrant 只需 qdrant_client，切到 chroma 才需要 chromadb。
    # 路由层本身延迟导入，这里 import 不会触发未安装后端的依赖。
    try:
        from src.index import vector
        mods.append("chromadb" if vector.name() == "chroma" else "qdrant_client")
    except Exception:
        mods.append("qdrant_client")
    for mod in mods:
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    add("Python 依赖", OK if not missing else MISS,
        "全部就绪" if not missing else "缺少: " + ", ".join(missing))

    in_venv = sys.prefix != sys.base_prefix
    add("运行环境", OK if in_venv else WARN,
        "项目 .venv" if in_venv else f"非虚拟环境 ({sys.executable})")


def check_products() -> dict:
    stat: dict = {}

    blocks_dir = DATA / "blocks"
    parts = sorted(blocks_dir.glob("*/*.jsonl")) if blocks_dir.exists() else []
    blocks = DATA / "blocks.jsonl"
    if parts:
        n = sum(1 for p in parts for l in p.open(encoding="utf-8") if l.strip())
        stat["blocks"] = n
        stat["block_shards"] = len(parts)
        add("解析产物 blocks", OK, f"{len(parts)} 个分片 / {n} 个块")
    elif blocks.exists():
        n = sum(1 for _ in blocks.open(encoding="utf-8"))
        stat["blocks"] = n
        add("解析产物 blocks", WARN,
            f"{n} 个块（旧单文件；重跑 python -m src.ingest.parse 迁移到分片）")
    else:
        add("解析产物 blocks", MISS, "缺 data/blocks/，先跑 python -m src.ingest.parse")

    chunks = DATA / "chunks.jsonl"
    if chunks.exists():
        items = [json.loads(l) for l in chunks.open(encoding="utf-8")]
        stat["chunks"] = len(items)
        stat["docs"] = len({c["doc_id"] for c in items})
        stat["table_chunks"] = sum(1 for c in items if c["kind"] == "table")
        add("切片产物 chunks", OK,
            f"{len(items)} 个切片 / {stat['docs']} 份文档 / {stat['table_chunks']} 个表格块")
    else:
        add("切片产物 chunks", MISS, "缺 data/chunks.jsonl，先跑 python -m src.ingest.chunk")

    db = DATA / "pv.db"
    if db.exists():
        from src.index import store
        st = store.stats()
        sync = store.sync_state()
        add("切片库 pv.db", OK if sync["ok"] else MISS,
            f"sqlite {st['size_MB']}MB / {st['chunks']} 切片 / {st['docs']} 文档"
            + ("" if sync["ok"] else
               f"；与 chunks.jsonl({sync['jsonl']}) 不同步，跑 python -m src.index.store"))
    else:
        add("切片库 pv.db", MISS, "缺 data/pv.db，先跑 python -m src.index.store")

    bm = DATA / "bm25.pkl"
    add("BM25 索引", OK if bm.exists() else MISS,
        f"{bm.stat().st_size // 1024} KB" if bm.exists() else "先跑 python -m src.index.bm25")

    # 索引目录随后端走：qdrant → data/qdrant，chroma → data/chroma。
    # 不能写死路径，否则切后端后 doctor 会盯着另一份目录误报"索引已建"。
    try:
        from src.index import vector
        vdir, mode, vname = vector.store_path(), vector.backend(), vector.name()
    except Exception:
        vdir, mode, vname = None, "未知", "未知"
    if vdir is not None and vdir.exists():
        add(f"向量索引 {vname}", OK, f"{mode} 已建")
    else:
        add(f"向量索引 {vname}", MISS, f"{mode} 缺索引，先跑 python -m src.index.vector")

    kg = DATA / "kg.pkl"
    if kg.exists():
        try:
            g = pickle.load(kg.open("rb"))
            stat["nodes"], stat["edges"] = g.number_of_nodes(), g.number_of_edges()
            add("知识图谱", OK, f"{stat['nodes']} 节点 / {stat['edges']} 边")
        except Exception as e:
            add("知识图谱", WARN, f"读取失败: {e}")
    else:
        add("知识图谱", MISS, "先跑 python -m src.index.kg_pv")

    cache = DATA / "embed_cache"
    n = len(list(cache.iterdir())) if cache.exists() else 0
    total = stat.get("chunks", 2586)
    add("向量缓存", OK if n else WARN, f"{n} / {total} 条已缓存（缺失会重新调模型）")

    ev = DATA / "eval_set.jsonl"
    if ev.exists():
        n = sum(1 for _ in ev.open(encoding="utf-8"))
        add("评测集", OK, f"{n} 题")
    else:
        add("评测集", MISS, "缺 data/eval_set.jsonl")

    return stat


def check_llm() -> None:
    from src import llm

    # ---- 本地 ollama：只有后端真的用，才检查 ----
    if llm.EMBED_BACKEND == "ollama" or llm.CHAT_BACKEND == "ollama":
        import requests
        have: list[str] | None = None
        try:
            r = requests.get(f"{llm.HOST}/api/tags", timeout=5)
            r.raise_for_status()
            have = [m["name"] for m in r.json().get("models", [])]
            add("Ollama 服务", OK, llm.HOST)
        except Exception:
            add("Ollama 服务", MISS,
                "未启动。Windows 下先执行: OLLAMA_MODELS=\"E:\\ollama\" ollama serve")

        if have is not None:
            need = []
            if llm.EMBED_BACKEND == "ollama":
                need.append(("embedding 模型", llm.EMBED_MODEL))
            if llm.CHAT_BACKEND == "ollama":
                need.append(("生成模型", llm.CHAT_MODEL))
            for label, model in need:
                # ollama 的 name 可能带 tag，做前缀匹配
                hit = any(m == model or m.startswith(model.split(":")[0] + ":")
                          for m in have)
                exact = any(m == model for m in have)
                if exact:
                    add(label, OK, model)
                elif hit:
                    add(label, WARN,
                        f"期望 {model}，实际有同类: "
                        f"{', '.join(h for h in have if h.startswith(model.split(':')[0]))}")
                else:
                    add(label, MISS, f"缺 {model}，先 ollama pull {model}")
    else:
        add("Ollama 服务", OK, "未使用（embedding 与 chat 都走在线）")

    # ---- 在线后端（OpenAI 兼容）----
    pairs = []
    if llm.EMBED_BACKEND == "openai":
        pairs.append(("在线 embedding", "RAG_EMBED_KEY",
                      llm.EMBED_BASE, llm.EMBED_KEY, llm.EMBED_MODEL))
    if llm.CHAT_BACKEND == "openai":
        pairs.append(("在线生成", "RAG_CHAT_KEY",
                      llm.CHAT_BASE, llm.CHAT_KEY, llm.CHAT_MODEL))

    if pairs:
        import requests
    for label, keyenv, base, key, model in pairs:
        if not key:
            add(label, MISS, f"缺 {keyenv}，没有它调不动 {base}")
            continue
        try:
            r = requests.get(f"{base}/models",
                             headers={"Authorization": f"Bearer {key}"},
                             timeout=8)
            if r.status_code >= 400:
                add(label, MISS, f"鉴权失败 HTTP {r.status_code}: {r.text[:80]}")
            else:
                add(label, OK, f"{model} @ {base}")
        except Exception as e:
            add(label, MISS, f"{type(e).__name__}: {e}")


def check_embed_meta() -> None:
    """索引是用哪个 embedding 模型建的 —— 和后端不一致就是检索错乱的前兆。"""
    from src import llm

    # 两个后端各写各的 meta，避免「建在 chroma、却读到 qdrant 的旧模型记录」。
    try:
        from src.index import vector
        meta_path = vector.meta_path()
    except Exception:
        meta_path = DATA / "qdrant" / "embed_meta.json"
    if not meta_path.exists():
        add("索引来源", WARN, "无 embed_meta.json（旧索引），无法确认建索引用的是哪个模型")
        return
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as e:
        add("索引来源", WARN, f"读取失败: {e}")
        return

    same = (meta.get("backend") == llm.EMBED_BACKEND
            and meta.get("model") == llm.EMBED_MODEL)
    desc = (f"{meta.get('model')} ({meta.get('backend')}, dim={meta.get('dim')})")
    # 索引建在哪、现在查哪，必须一致：建在服务上却用本地模式查，
    # 会读到一份根本没更新过的旧索引（本地目录里那份），且不报错。
    try:
        from src.index import vector
        now = vector.backend()
    except Exception:
        now = "未知"
    built_on = meta.get("storage") or "local（旧索引没记录）"
    storage_ok = built_on == now or built_on.startswith("local（旧索引")
    if same and not storage_ok:
        add("索引来源", WARN,
            f"索引建在 {built_on}，当前查的是 {now}，"
            f"先跑 python -m src.index.vector 在目标存储上重建")
    elif same:
        add("索引来源", OK, f"与当前 embedding 一致: {desc} @ {now}")
    else:
        add("索引来源", MISS,
            f"索引由 {desc} 建，当前是 {llm.EMBED_MODEL} ({llm.EMBED_BACKEND})，"
            f"必须先跑 python -m src.index.vector 重建")


def smoke() -> None:
    """在线冒烟：真的调一次检索和生成。"""
    try:
        from src.retrieve import hybrid
        r = hybrid.retrieve("劳动法规定每月延长工作时间不得超过多少小时？", top_k=3)
        top = r["results"][0]
        add("双路检索", OK,
            f"召回 bm25={r['stats']['bm25_recall']} vec={r['stats']['vec_recall']} "
            f"→ {top['doc_id'][:12]} P{top['page']}")
    except Exception as e:
        add("双路检索", MISS, f"{type(e).__name__}: {e}")
        return

    try:
        from src.retrieve import graph_rag
        g = graph_rag.retrieve("硅料价格下跌会传导到哪些环节？")
        add("图谱产业链", OK if g["facts"] else WARN,
            f"mode={g['mode']} 命中 {len(g['facts'])} 条事实")
    except Exception as e:
        add("图谱产业链", WARN, f"{type(e).__name__}: {e}")

    try:
        import time
        from src.pipeline import ask
        t = time.time()
        out = ask("隆基绿能2025年的营业收入是多少？")
        add("端到端问答", OK, f"{time.time() - t:.0f}s，引用 {out['answer']['citations']}")
    except Exception as e:
        add("端到端问答", MISS, f"{type(e).__name__}: {e}")


def main() -> int:
    full = "--full" in sys.argv
    print("\n项目自检  " + str(ROOT))
    print("=" * 78)

    check_env()
    stat = check_products()
    check_embed_meta()
    check_llm()
    if full:
        print("—— 在线冒烟测试（会真的调模型，稍慢）——")
        smoke()

    # 中文按两个字符宽度算，否则列会对不齐
    def width(s: str) -> int:
        return sum(2 if ord(ch) > 0x2E80 else 1 for ch in s)

    w = max(width(r[0]) for r in rows) + 2
    for name, status, detail in rows:
        print(f"[{status}] {name}{' ' * (w - width(name))}{detail}")

    bad = [r for r in rows if r[1] == MISS]
    warn = [r for r in rows if r[1] == WARN]
    print("-" * 78)
    print(f"通过 {len(rows) - len(bad) - len(warn)} / 警告 {len(warn)} / 失败 {len(bad)}")
    if bad:
        print("\n阻塞项：")
        for name, _, detail in bad:
            print(f"  · {name}: {detail}")
    if not full:
        print("\n提示：加 --full 可做在线冒烟测试（需在线模型 API 可达）")
    print()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
