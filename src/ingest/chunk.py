"""结构感知切片。

设计要点（面试可讲）：
1. 切片不跨章节 —— 年报里"营业收入构成"和"关联交易"在同一页也是两个语义单元，
   混在一个 chunk 里会让检索命中的内容有一半是噪音。
2. 表格独立成 chunk —— 表格被切断就废了，宁可超长也不切。
3. 每个 chunk 头部注入上下文头 `【文档 · 章节 · 页码】`。
   这一步对中文长文档的召回提升非常明显，因为 embedding 模型看到
   "归属于上市公司股东的净利润" 这种孤立短语时无法判断它属于哪家公司哪一年，
   而 BM25 也需要这些词参与词频统计。
4. 保留 raw_text 与 parent_section，供生成阶段做父块扩展。
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # 项目根，随文件位置推导
BLOCKS_DIR = ROOT / "data" / "blocks"        # 新：按 doc_id 分片
BLOCKS = ROOT / "data" / "blocks.jsonl"      # 旧：单文件，仅迁移期回退
OUT = ROOT / "data" / "chunks.jsonl"

CHUNK_SIZE = 520
OVERLAP = 80
MAX_SIZE = 900


def iter_blocks() -> list[dict]:
    """读 blocks：优先按 doc_id 分片，回退旧的单文件（迁移期兼容）。

    分片路径排过序，再按 doc_id 排序消费：不管解析完成的先后、也不管
    sha1 目录名，每次重建得到的 chunk 顺序都一致。顺序不稳会让 pv.db
    的 rowid 漂移，diff 时全是噪音，演示时引用位置也会变。

    `_manifest.jsonl` 在 blocks/ 根目录，不匹配 `*/*.jsonl`，不会被误读。
    """
    out: list[dict] = []
    parts = sorted(BLOCKS_DIR.glob("*/*.jsonl")) if BLOCKS_DIR.exists() else []
    if parts:
        for p in parts:
            with p.open(encoding="utf-8") as fp:
                for line in fp:
                    line = line.strip()
                    if line:
                        out.append(json.loads(line))
        return out
    if BLOCKS.exists():
        print(f"[warn] 未找到分片目录 {BLOCKS_DIR}，回退读 {BLOCKS}（旧格式）")
        with BLOCKS.open(encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
    return out


def make_header(b: dict) -> str:
    sec = b.get("section") or "正文"
    return f"【{b['doc_id']} · {sec} · P{b['page']}】"


def split_long(text: str, size: int, overlap: int) -> list[str]:
    """按句号/换行切，避免在句子中间断开。"""
    if len(text) <= size:
        return [text]
    seps = ["\n", "。", "；", "！", "？", "，"]
    parts, buf = [], ""
    for line in text.split("\n"):
        while len(line) > size:
            cut = -1
            for sep in seps:
                pos = line.rfind(sep, 0, size)
                if pos > cut:
                    cut = pos
            if cut <= 0:
                cut = size
            piece, line = line[: cut + 1], line[cut + 1:]
            if buf:
                parts.append(buf)
                buf = ""
            parts.append(piece)
        buf = (buf + "\n" + line).strip() if buf else line
        if len(buf) >= size:
            parts.append(buf)
            buf = buf[-overlap:] if overlap else ""
    if buf.strip():
        parts.append(buf)
    return [p for p in parts if p.strip()]


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="只统计切片，不写 chunks.jsonl、不重建 pv.db")
    ap.add_argument("--yes", action="store_true",
                    help="blocks 覆盖不全时仍然重建（会缩小现有索引）")
    args = ap.parse_args()

    blocks = iter_blocks()
    if not blocks:
        print("没有读到任何 block，先跑 python -m src.ingest.parse")
        return
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for b in blocks:
        by_doc[b["doc_id"]].append(b)

    # 防呆：分片是增量构建的，随时可能只解析了一部分。此时直接切片会把
    # chunks.jsonl 从全量缩成已解析的那几篇，pv.db 跟着重建，线上检索质量骤降。
    doc_dir = ROOT / "文档"
    total_docs = len([f for f in doc_dir.iterdir() if f.is_file()]) if doc_dir.exists() else 0
    if not args.dry_run and total_docs and len(by_doc) < total_docs:
        print(f"[warn] blocks 只覆盖 {len(by_doc)}/{total_docs} 份文档，"
              f"直接切片会把索引缩到 {len(by_doc)} 篇。")
        if not args.yes:
            print("       先把 parse 跑完；确认就是要重建，加 --yes。")
            return

    chunks: list[dict] = []
    for doc_id in sorted(by_doc):
        blks = by_doc[doc_id]
        buf: list[str] = []
        buf_meta: dict = {}

        def flush() -> None:
            nonlocal buf, buf_meta
            if not buf:
                return
            raw = "\n".join(buf).strip()
            if len(raw) < 25:  # 丢弃纯标题残片
                buf = []
                return
            # 哈希必须覆盖完整文本和 kind。
            # 只用 raw[:80] 会撞 id：同一页上表头相同、正文不同的两个表格
            # （年报里极常见，都以 |||期末余额|||期初余额|| 开头）会算出同一个
            # chunk_id，而 RRF 是按 chunk_id 合并两路结果的 —— 撞了就有一个
            # 表会在融合时静默消失，且评测的 evidence 只看到页码，查不出来。
            key = f"{doc_id}|{buf_meta['page']}|{buf_meta['section']}|text|{raw}"
            cid = hashlib.md5(key.encode()).hexdigest()[:16]
            chunks.append({
                "chunk_id": cid,
                "doc_id": doc_id,
                "source": buf_meta["source"],
                "page": buf_meta["page"],
                "section": buf_meta["section"],
                "kind": "text",
                "text": f"{make_header(buf_meta)}\n{raw}",
                "raw_text": raw,
            })
            buf = []

        for b in blks:
            if b["kind"] == "table":
                flush()
                raw = b["text"].strip()
                key = f"{doc_id}|{b['page']}|{b['section']}|table|{raw}"
                cid = hashlib.md5(key.encode()).hexdigest()[:16]
                chunks.append({
                    "chunk_id": cid,
                    "doc_id": doc_id,
                    "source": b["source"],
                    "page": b["page"],
                    "section": b["section"],
                    "kind": "table",
                    "text": f"{make_header(b)}\n{raw}",
                    "raw_text": raw,
                })
                continue

            if not buf:
                buf_meta = dict(doc_id=doc_id, source=b["source"],
                                page=b["page"], section=b["section"])
            elif b["section"] != buf_meta["section"] or b["page"] != buf_meta["page"]:
                flush()
                buf_meta = dict(doc_id=doc_id, source=b["source"],
                                page=b["page"], section=b["section"])

            text = b["text"].strip()
            if len("\n".join(buf)) + len(text) > MAX_SIZE:
                flush()
                buf_meta = dict(doc_id=doc_id, source=b["source"],
                                page=b["page"], section=b["section"])
            buf.append(text)
            if len("\n".join(buf)) >= CHUNK_SIZE:
                flush()
        flush()

    # 出口去重：保证「行数 == 唯一 chunk_id 数」这个不变量成立。
    # 下游全部按 chunk_id 索引（RRF 融合、chunk_store、图谱引用），
    # 一旦有重复 id，有的块会在字典里被后写的覆盖掉，静默丢失。
    uniq: dict[str, dict] = {}
    for c in chunks:
        uniq.setdefault(c["chunk_id"], c)
    dup = len(chunks) - len(uniq)
    chunks = list(uniq.values())

    by_doc_cnt: dict[str, int] = defaultdict(int)
    for c in chunks:
        by_doc_cnt[c["doc_id"]] += 1
    print(f"总计 {len(blocks)} blocks / {len(by_doc)} 文档 -> {len(chunks)} chunks, "
          f"平均 {sum(len(c['text']) for c in chunks)//len(chunks)} 字符"
          + (f"（去掉 {dup} 个内容完全相同的重复块）" if dup else ""))
    for k, v in sorted(by_doc_cnt.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")

    if args.dry_run:
        print("[dry-run] 未写 chunks.jsonl、未重建 pv.db")
        return

    with OUT.open("w", encoding="utf-8") as fp:
        for c in chunks:
            fp.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"-> {OUT}")

    # 落库。切片库是下游唯一的权威副本：切片一改就必须同步，
    # 否则会出现「检索命中了新块、/api/source 却查不到」这种半新半旧的状态。
    # 放在这里而不是让使用者记得手动跑第二条命令——记不住的那一步迟早会漏。
    from src.index.store import rebuild as rebuild_store
    rebuild_store()


if __name__ == "__main__":
    main()
