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

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf4llm
from docx import Document
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]  # 项目根，随文件位置推导
DOC_DIR = ROOT / "文档"
OUT_DIR = ROOT / "data"
OUT_FILE = OUT_DIR / "blocks.jsonl"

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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(x for x in DOC_DIR.iterdir() if x.is_file())
    if len(sys.argv) > 1:
        files = [f for f in files if sys.argv[1] in f.name]

    all_blocks = []
    for f in files:
        doc_id, ext = f.stem, f.suffix.lower()
        try:
            if ext == ".pdf":
                blocks = parse_pdf(f, doc_id)
            elif ext == ".docx":
                blocks = parse_docx(f, doc_id)
            elif ext in (".xlsx", ".xls"):
                blocks = parse_xlsx(f, doc_id)
            else:
                print(f"[skip] {f.name}")
                continue
        except Exception as e:
            print(f"[FAIL] {f.name}: {type(e).__name__} {e}")
            continue
        for b in blocks:
            b["source"] = f.name
        all_blocks.extend(blocks)
        chars = sum(len(b["text"]) for b in blocks)
        tables = sum(1 for b in blocks if b["kind"] == "table")
        print(f"[ok] {f.name}: {len(blocks)} blocks / {chars} 字 / {tables} 表格块")

    with OUT_FILE.open("w", encoding="utf-8") as fp:
        for b in all_blocks:
            fp.write(json.dumps(b, ensure_ascii=False) + "\n")
    print(f"\n总计 {len(all_blocks)} blocks -> {OUT_FILE}")


if __name__ == "__main__":
    main()
