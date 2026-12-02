"""文档解析层：把 PDF / DOCX / XLSX 统一解析成带结构元数据的 block 流。

设计要点（面试可讲）：
1. PDF 用 pymupdf4llm 转 markdown，而不是 get_text() 裸取。
   年报的核心信息一半在表格里，裸文本提取会把表格压成一串数字，
   既无法回答"非经常性损益金额是多少"，也无法做后续的结构化抽取。
2. 表格与正文分离成不同 kind 的 block：切片时表格不可切断，
   检索时可以给表格单独加权。
3. 页眉页脚按"跨页重复行"统计剔除。不清理的话，
   每页重复的公司名会进入 BM25 词频，把所有 chunk 的打分拉平。
4. 每个 block 都带 doc_id / page / section，后面引用溯源全靠这三个字段。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pymupdf4llm
from docx import Document
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]  # 项目根，随文件位置推导
DOC_DIR = ROOT / "文档"
OUT_DIR = ROOT / "data"

# 按 doc_id 分片落盘，而不是全部汇成一个 blocks.jsonl。三个直接收益：
#   1. 可续跑：一篇解析完立刻写盘，中断只丢当前这一篇（旧实现跑完才覆盖写，取消就全丢）
#   2. 可增量：改一篇只重写那一个分片，不用动其余 199 篇
#   3. 试跑安全：带 filter 的试跑只碰命中的分片，不会再把全量冲掉
# 文件名用 sha1 而不是 doc_id 原文：doc_id 是「TCL中环：2026年半年度业绩预告」这种
# 中文 + 全角标点的串，Windows 开发 / Linux 容器 / tar 打包三处编码不一致时容易翻车；
# 前两位做子目录把 2000 个文件摊到 256 个目录，避开单目录大数量和杀软实时扫描。
BLOCKS_DIR = OUT_DIR / "blocks"
MANIFEST = BLOCKS_DIR / "_manifest.jsonl"
LEGACY_BLOCKS = OUT_DIR / "blocks.jsonl"   # 旧的单文件，只读兼容，不再写

# 解析逻辑版本。改了 parse_pdf / segment / clean_title / SECTION_PATTERNS /
# 表格策略中的任何一个，就把这个数 +1：manifest 里版本不符的分片会在下次
# 构建时自动全部失效，不需要人记「这次改动要不要全量重跑」。
PARSE_VERSION = "2"

SECTION_PATTERNS = [
    re.compile(r"^第[一二三四五六七八九十]+节\s*\S+"),
    re.compile(r"^第[一二三四五六七八九十]+章\s*\S+"),
    re.compile(r"^[一二三四五六七八九十]+、\s*\S+"),
    re.compile(r"^第[一二三四五六七八九十百零]+条\s*\S*"),
]
PAGE_NO = re.compile(r"^\s*[-—–]?[\s\d]{1,6}[-—–]?\s*$|^\s*第\s*\d+\s*页\s*$")
TABLE_SEP = re.compile(r"^\|[\s:|-]+\|$")


def norm(s: str) -> str:
    s = s.replace("\u3000", " ").replace("\xa0", " ").replace("<br>", "")
    s = s.replace("\u2028", " ").replace("\uf0b7", " ")
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def is_section(line: str) -> bool:
    line = line.strip().lstrip("#").strip()
    if not line or len(line) > 60:
        return False
    return any(p.match(line) for p in SECTION_PATTERNS)


_BARE_TAIL = re.compile(r"[。！？；：，,、]$")


def is_bare_section(line: str) -> bool:
    """没有 `#` 前缀、但确实是章节标题的行。

    pymupdf4llm 按字体层级决定给不给 `#`：字号明显更大的标题有，跟正文同级的没有。
    年报里这两种混着出现——天合 P10 的「七、」「九、」都是 `###`，
    夹在中间的「八、2025 年分季度主要财务数据」却是裸行。
    只认 `#` 的话，那一节的表和正文就会挂到上一节名下（实测八被吞进七）。

    判据必须收紧。误判的代价是**整行文字丢失**（标题行不进正文），
    比 section 标错严重得多。全量扫一遍确认过的假阳性有：
      · 「一、营业总收入」「二、营业总成本」——利润表的行项目
      · 「一、经营活动产生的现金流量：」——现金流量表行
      · 「七、78」——「七、」后面跟了个页码
    三者的共同点是**嵌在表格里**：要么以「：」收尾（表格行而不是标题），
    要么前后紧挨着别的行（不是独立段落）。
    所以除了短、无句末标点，还要求调用方确认这一行**前后都是空行**。
    """
    if len(line) > 30 or _BARE_TAIL.search(line):
        return False
    if re.search(r"[。！？]", line):
        return False
    return is_section(line)


def _isolated(lines: list[str], i: int) -> bool:
    """第 i 行前后是否都是空行 —— 独立成段，不是表格里的行项目。"""
    prev = lines[i - 1] if i > 0 else ""
    nxt = lines[i + 1] if i + 1 < len(lines) else ""
    return not norm(prev) and not norm(nxt)


def table_to_md(rows: list[list]) -> str:
    cleaned = []
    for r in rows:
        cells = [norm(str(c)) if c is not None else "" for c in r]
        if any(cells):
            cleaned.append(cells)
    if not cleaned:
        return ""
    width = max(len(r) for r in cleaned)
    cleaned = [r + [""] * (width - len(r)) for r in cleaned]
    out = ["| " + " | ".join(cleaned[0]) + " |", "|" + "---|" * width]
    for r in cleaned[1:]:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def dedupe_furniture(page_texts: list[str]) -> set[str]:
    """跨页重复的首尾行 → 页眉页脚，返回待剔除集合。"""
    if len(page_texts) < 5:
        return set()
    counter: Counter[str] = Counter()
    for t in page_texts:
        lines = [x.strip() for x in t.split("\n") if x.strip()]
        for x in set(lines[:2] + lines[-2:]):
            if 4 <= len(x) <= 45 and not x.startswith("|"):
                counter[x] += 1
    threshold = max(3, int(len(page_texts) * 0.5))
    return {x for x, c in counter.items() if c >= threshold}


_MD_TAG = re.compile(r"</?(?:mark|u|b|i|em|strong|span|sub|sup)\s*/?>")
_MD_EMPH = re.compile(r"\*\*|__|`")
_WS = re.compile(r"\s+")


def clean_title(t: str) -> str:
    """去掉章节标题里的 markdown 标记。

    pymupdf4llm 会把 PDF 里的加粗/下划线/高亮转成 `**`、`<u>`、`<mark>`，
    于是标题会变成「九、 <mark>重大诉讼、仲裁事项</mark>」「八、 **2025** 年分季度主要财务数据」。
    这些标记会跟着 section 进切片正文前缀（make_header），既污染溯源显示，
    也混进 embedding 的输入。标题只该是标题本身。
    """
    t = _MD_TAG.sub("", t)
    t = _MD_EMPH.sub("", t)
    t = _WS.sub(" ", t).strip()
    # 去掉标签后会剩下「九、 重大诉讼」这样的空格，标题里不该有
    return re.sub(r"([、，。：])\s+", r"\1", t)


def segment(page_text: str, section: str) -> tuple[list[dict], str]:
    """把一页 markdown 切成 text / table 两类 block，并推进当前章节。

    每个 block 都带**自己那一时刻**的 section（`block["section"]`），
    而不是让调用方拿「本页最后一个 section」统一覆盖。

    这个区别在年报里不是细节：一页常同时出现好几节，比如天合 P10 依次是
    「七、境内外会计准则差异」→「八、2025 年分季度主要财务数据」→「九、非经常性损益项目」。
    整页统一覆盖会把前两节的内容全标成「九」，用户点角标看到的章节名就是错的
    （实测 1895 页里 322 页有这个问题，占 17%）。
    更糟的是 make_header 会把 section 写进切片正文前缀，错标会让这些内容
    带着错章节名去算 embedding，检索也跟着偏。

    返回值第二项是「推进后的 section」，供下一页继承。
    """
    blocks: list[dict] = []
    buf: list[str] = []
    kind = "text"
    cur = section          # 正在累积的这批内容所属的章节

    def flush() -> None:
        nonlocal buf
        if buf:
            body = "\n".join(buf).strip()
            if body:
                blocks.append({"kind": kind, "text": body, "section": cur})
            buf = []

    lines = page_text.split("\n")
    for idx, raw in enumerate(lines):
        line = norm(raw)
        if line.startswith("#"):
            title = clean_title(line.lstrip("#").strip())
            if is_section(title):
                flush()        # 先落盘已累积内容——它们属于旧章节
                cur = section = title
            continue
        if not line:
            if kind == "text":
                buf.append("")
            continue
        row = line.startswith("|")
        # 裸标题（没有 # 的章节标题）也要推进章节，理由见 is_bare_section。
        # 必须独立成段：表格里的「一、营业总收入」「一、经营活动产生的现金流量：」
        # 形状和标题一样，靠前后空行区分。
        if not row and is_bare_section(line) and _isolated(lines, idx):
            flush()
            cur = section = clean_title(line)
            continue
        if row != (kind == "table"):
            flush()
            kind = "table" if row else "text"
        buf.append(line)
    flush()
    return blocks, section


def parse_pdf(path: Path, doc_id: str) -> list[dict]:
    pages = pymupdf4llm.to_markdown(str(path), page_chunks=True, show_progress=False)
    texts = [p["text"] for p in pages]
    furniture = dedupe_furniture(texts)

    results, section = [], ""
    for i, t in enumerate(texts, start=1):
        lines = [x for x in t.split("\n")
                 if norm(x) not in furniture and not PAGE_NO.match(norm(x))]
        cleaned = "\n".join(lines)
        segs, section = segment(cleaned, section)
        for s in segs:
            # 用块自己的 section，不用本页最后的 section（见 segment 的注释）
            results.append(dict(doc_id=doc_id, page=i, section=s["section"],
                                kind=s["kind"], text=s["text"]))
    return results


def parse_docx(path: Path, doc_id: str) -> list[dict]:
    d = Document(path)
    results, buf, section = [], [], ""

    def flush() -> None:
        nonlocal buf
        if buf:
            results.append(dict(doc_id=doc_id, page=1, section=section,
                                kind="text", text="\n".join(buf)))
            buf = []

    for p in d.paragraphs:
        t = norm(p.text)
        if not t:
            continue
        if is_section(t):
            flush()
            section = clean_title(t)
            continue
        if "heading" in (p.style.name or "").lower():
            flush()
            continue
        buf.append(t)
        if len("\n".join(buf)) > 700:
            flush()
    flush()

    for i, tb in enumerate(d.tables, start=1):
        md = table_to_md([[c.text for c in row.cells] for row in tb.rows])
        if md:
            results.append(dict(doc_id=doc_id, page=1, section=section,
                                kind="table", text=f"[表{i}]\n{md}"))
    return results


def parse_xlsx(path: Path, doc_id: str) -> list[dict]:
    wb = load_workbook(path, data_only=True)
    results = []
    for ws in wb.worksheets:
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
        if not any(any(x is not None for x in r) for r in rows):
            continue
        header, body = rows[0], rows[1:]
        if len(body) > 40:
            pieces = [(header, body[i:i + 40]) for i in range(0, len(body), 40)]
        else:
            pieces = [(header, body)]
        for k, (h, b) in enumerate(pieces, start=1):
            md = table_to_md([h] + b)
            if md:
                results.append(dict(
                    doc_id=doc_id, page=1,
                    section=f"工作表「{ws.title}」第{k}块",
                    kind="table", text=md))
    return results


def _parse_file(path_str: str) -> tuple[str, list[dict], str]:
    """子进程入口：解析单个文件，返回 (文件名, blocks, 错误信息)。

    必须是模块级函数——ProcessPoolExecutor 要把函数名序列化后发给子进程，
    定义在 main() 里会 pickle 失败。
    """
    f = Path(path_str)
    doc_id, ext = f.stem, f.suffix.lower()
    try:
        if ext == ".pdf":
            blocks = parse_pdf(f, doc_id)
        elif ext == ".docx":
            blocks = parse_docx(f, doc_id)
        elif ext in (".xlsx", ".xls"):
            blocks = parse_xlsx(f, doc_id)
        else:
            return f.name, [], "skip"
    except Exception as e:                     # noqa: BLE001
        return f.name, [], f"{type(e).__name__} {e}"
    for b in blocks:
        b["source"] = f.name
    return f.name, blocks, ""


def _doc_hash(doc_id: str) -> str:
    return hashlib.sha1(doc_id.encode("utf-8")).hexdigest()


def block_path(doc_id: str) -> Path:
    h = _doc_hash(doc_id)
    return BLOCKS_DIR / h[:2] / f"{h[:16]}.jsonl"


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for blk in iter(lambda: fp.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def write_blocks(doc_id: str, blocks: list[dict]) -> Path:
    """一篇一文件，先写 .tmp 再原子 rename。

    rename 是同分区内的原子操作：要么看到旧分片，要么看到完整新分片，
    不会出现「解析到一半断电留下半个文件、却被当成已完成」的脏数据。
    """
    p = block_path(doc_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fp:
        for b in blocks:
            fp.write(json.dumps(b, ensure_ascii=False) + "\n")
        fp.flush()
        os.fsync(fp.fileno())
    tmp.replace(p)
    return p


def load_manifest() -> dict[str, dict]:
    """读 append-only 状态；后写覆盖先写，_deleted 是墓碑。

    用 jsonl 追加而不是整份 JSON 重写：2000 篇时每次只落一行，不必每解析
    一篇就重写几 MB 状态文件；中断留下的半行直接跳过，不影响已完成的记录。
    """
    if not MANIFEST.exists():
        return {}
    out: dict[str, dict] = {}
    with MANIFEST.open(encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            doc_id = rec.get("doc_id")
            if not doc_id:
                continue
            if rec.get("_deleted"):
                out.pop(doc_id, None)
            else:
                out[doc_id] = rec
    return out


def append_manifest(rec: dict) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fp.flush()
        os.fsync(fp.fileno())


def _todo_reason(f: Path, old: dict | None, force: bool) -> tuple[str, str]:
    """返回 (重解析原因, 内容 sha256)；空原因 = 命中缓存。

    两个彼此独立的失效源：内容变了看 sha256（每篇不同，没有「全局最新值」），
    逻辑变了看 PARSE_VERSION（全局一个）。合成一个 flag 解释不通。
    """
    digest = _sha256(f)
    if force:
        return "force", digest
    if not old:
        return "new", digest
    if old.get("parse_version") != PARSE_VERSION:
        return "logic", digest
    if old.get("sha256") != digest:
        return "content", digest
    if not block_path(f.stem).exists():
        return "missing", digest
    return "", digest


def _commit(f: Path, blocks: list[dict], err: str, digest: str) -> int:
    """解析成功 → 分片落盘 → 再写状态。顺序绝不能反。

    先写状态后落盘，中断后会永久跳过一篇没产物的文档，是最难查的脏数据。
    """
    if err or not blocks:
        return 0
    write_blocks(f.stem, blocks)
    append_manifest({
        "doc_id": f.stem,
        "source": f.name,
        "sha256": digest,
        "size": f.stat().st_size,
        "blocks": len(blocks),
        "parse_version": PARSE_VERSION,
        "parsed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    return len(blocks)


def _prune(orphans: list[str], do_it: bool) -> None:
    if not orphans or not do_it:
        return
    for doc_id in orphans:
        p = block_path(doc_id)
        if p.exists():
            p.unlink()
        append_manifest({"doc_id": doc_id, "_deleted": True,
                         "parsed_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    print(f"已清理 {len(orphans)} 个孤儿分片")


def import_legacy() -> int:
    """一次性迁移：把旧的单文件 blocks.jsonl 拆成 doc_id 分片。

    旧格式没记源文件 sha256，无法证明分片内容与当前 PDF 一致，所以 manifest
    里 sha256 留空 —— 下次构建会判为 content 变更并自动重新解析一次。宁可
    多跑一次，也不要把不确定来源的数据标成「已完成」。
    """
    if not LEGACY_BLOCKS.exists():
        return 0
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for line in LEGACY_BLOCKS.open(encoding="utf-8"):
        line = line.strip()
        if line:
            b = json.loads(line)
            by_doc[b["doc_id"]].append(b)
    done = load_manifest()
    for doc_id, blocks in sorted(by_doc.items()):
        if doc_id in done:
            continue          # 已经解析过的分片是权威的，别用旧数据覆盖
        write_blocks(doc_id, blocks)
        append_manifest({
            "doc_id": doc_id,
            "source": blocks[0].get("source") or f"{doc_id}.pdf",
            "sha256": "",
            "size": 0,
            "blocks": len(blocks),
            "parse_version": PARSE_VERSION,
            "parsed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "imported": True,
        })
    return len(by_doc)


def main() -> None:
    """解析 文档/ 下文件 -> 按 doc_id 分片的 blocks + append-only manifest。

    人不选「全量还是增量」，由 sha256（内容）+ PARSE_VERSION（逻辑）两个
    独立判据自动推导：改一篇 PDF 只重解析那一篇，改解析逻辑则全部失效。

    用法：
        python -m src.ingest.parse                 # 自动推导，只处理失效的
        python -m src.ingest.parse 光伏            # 只处理文件名含「光伏」的
        python -m src.ingest.parse --plan         # 只打印本次会处理哪些，不执行
        python -m src.ingest.parse --force        # 忽略指纹，全部重解析
        python -m src.ingest.parse --prune        # 清理目录里已删除文档的分片
        python -m src.ingest.parse --import-legacy  # 把旧 blocks.jsonl 拆成分片
        python -m src.ingest.parse --jobs 1       # 强制串行（排障用）
    """
    import argparse
    from concurrent.futures import ProcessPoolExecutor, as_completed

    ap = argparse.ArgumentParser()
    ap.add_argument("filter", nargs="?", default="", help="只解析文件名含该词的文件")
    ap.add_argument("--jobs", type=int, default=0, help="并行进程数，0=按 CPU 自动")
    ap.add_argument("--force", action="store_true", help="忽略指纹，全部重解析")
    ap.add_argument("--plan", action="store_true", help="只打印计划，不执行")
    ap.add_argument("--prune", action="store_true", help="清理已删除文档的分片")
    ap.add_argument("--import-legacy", action="store_true",
                    help="把旧 data/blocks.jsonl 拆成分片（一次性迁移）")
    args = ap.parse_args()

    if args.import_legacy:
        n = import_legacy()
        print(f"已从旧单文件迁移 {n} 篇到 {BLOCKS_DIR}/（sha256 留空，下次会重解析一次）")
        return

    files = sorted(x for x in DOC_DIR.iterdir() if x.is_file())
    if args.filter:
        files = [f for f in files if args.filter in f.name]
    if not files:
        print("没有待解析文件")
        return

    manifest = load_manifest()
    todo: list[tuple[Path, str, str]] = []
    skipped = 0
    for f in files:
        reason, digest = _todo_reason(f, manifest.get(f.stem), args.force)
        if reason:
            todo.append((f, reason, digest))
        else:
            skipped += 1

    live = {f.stem for f in DOC_DIR.iterdir() if f.is_file()}
    orphans = [d for d in manifest if d not in live]
    by_reason = Counter(r for _, r, _ in todo)
    print(f"共 {len(files)} 个文件：待处理 {len(todo)}"
          + ("（" + " / ".join(f"{k} {v}" for k, v in by_reason.items()) + "）" if todo else "")
          + f"，命中缓存 {skipped}")
    if orphans:
        print(f"目录中已不存在 {len(orphans)} 篇（分片仍保留"
              + ("，本次将清理" if args.prune else "，加 --prune 清理") + "）")

    if args.plan:
        for f, r, _ in todo[:20]:
            print(f"  [{r}] {f.name}")
        if len(todo) > 20:
            print(f"  ... 其余 {len(todo) - 20} 篇省略")
        return
    if not todo:
        print("没有需要解析的文件，退出")
        _prune(orphans, args.prune)
        return

    # 默认串行。实测 pymupdf4llm 内部已多线程，进程级并行只会争抢物理核：
    # 6 进程时每页 CPU 消耗从 0.29s 涨到 1.9s（6.5 倍），总耗时反而更长。
    # 单进程 23681 页约 2 小时，这是稳定值；--jobs 2 以上别再试。
    jobs = args.jobs or 1
    print(f"开始解析 {len(todo)} 个文件，并行 {jobs} 进程\n")
    t0 = time.time()
    total_blocks = total_tables = 0

    if jobs == 1:
        for i, (f, _, digest) in enumerate(todo, 1):
            name, blocks, err = _parse_file(str(f))
            n = _commit(f, blocks, err, digest)
            total_blocks += n
            total_tables += sum(1 for b in blocks if b["kind"] == "table")
            _report(name, blocks, err, i, len(todo), t0)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futures = {ex.submit(_parse_file, str(f)): (f, digest)
                       for f, _, digest in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                f, digest = futures[fut]
                name, blocks, err = fut.result()
                n = _commit(f, blocks, err, digest)
                total_blocks += n
                total_tables += sum(1 for b in blocks if b["kind"] == "table")
                _report(name, blocks, err, i, len(todo), t0)

    print(f"\n本次落盘 {total_blocks} blocks / {total_tables} 表格块 "
          f"-> {BLOCKS_DIR}/  ({time.time() - t0:.0f}s)")
    print(f"状态清单：{MANIFEST}")
    _prune(orphans, args.prune)


def _report(name: str, blocks: list[dict], err: str, done: int, total: int,
            t0: float) -> None:
    if err == "skip":
        print(f"[{done}/{total}] [skip] {name}")
        return
    if err:
        print(f"[{done}/{total}] [FAIL] {name}: {err[:80]}")
        return
    chars = sum(len(b["text"]) for b in blocks)
    tables = sum(1 for b in blocks if b["kind"] == "table")
    print(f"[{done}/{total}] [ok] {name[:52]}: {len(blocks)} 块 / {chars} 字 / "
          f"{tables} 表  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
