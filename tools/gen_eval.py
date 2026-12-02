"""从年报汇总表自动生成评测题，把 13 题扩到百题量级。

【为什么要自动生成】
人工标注 100 题要几天，而且标注的是「我以为答案在哪一页」——和实际切片
对不上就会假失败。年报的「主要会计数据和财务指标」表结构极稳：

    ||2025 年|2024 年|本年比上年增减|2023 年|
    |营业收入（元）|29,050,247,640.35|28,418,504,235.63|2.22%|59,146,463,192.95|

按行抽取指标、按列取年份，gold evidence 精确到 (doc_id, page)，不存在
标注误差。数值本身当 must_contain，答案层也能自动判。

【三类题，各有针对性】
1. single        —— 直接问某年某指标，测基本召回
2. year_confuse  —— 语料里同一指标横跨 2023/2024/2025/2026 四份年报，
                     问 2023 年时若命中 2025 年报的同类表，就是年份混淆
3. metric_confuse —— 「净利润」与「扣非净利润」在同一张表相邻两行，
                     数值接近但不同，测的是能否精确到行而不是到表

第 2 类是本轮扩语料的核心价值：7 份年报时根本没有跨年歧义可测。

用法：
    python tools/gen_eval.py --per-type 40 --out data/eval_set_v2.jsonl
"""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "data" / "chunks.jsonl"

TARGET_SECTIONS = ("主要会计数据", "分季度主要财务")
# 只取有明确金额口径的指标，避免「加权平均净资产收益率」这类比率混进金额题
METRIC_OK = re.compile(r"营业收入|净利润|现金流量净额|总资产|净资产|每股收益")
SKIP_METRIC = ("稀释", "扣除", "调整", "其中", "小计", "合计")

# 口语问法：让一部分题走「用户不会用报表术语」的路径，
# 只有这类题能暴露 expand_intent 的覆盖面，纯术语题 BM25 直接命中。
SPOKEN = {
    "营业收入": ["赚了多少收入", "营收是多少", "做了多少生意"],
    "净利润": ["赚了多少钱", "盈利多少", "净利润多少"],
    "扣除非经常性损益的净利润": ["扣非之后赚了多少", "主业赚了多少"],
}


def parse_table(text: str):
    """把 markdown 表格块解析成 (header, rows)。首行是【doc · section · P页】。"""
    lines = [ln for ln in text.split("\n") if ln.strip().startswith("|")]
    if len(lines) < 3:
        return None, None
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    rows = []
    for ln in lines[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if len(cells) >= 2:
            rows.append(cells)
    return header, rows


def clean_metric(s: str) -> str:
    s = re.sub(r"[（(][^）)]*[）)]", "", s)
    return s.strip()


def year_of(cell: str):
    m = re.search(r"(20\d{2})", cell or "")
    return int(m.group(1)) if m else None


def looks_like_value(v: str) -> bool:
    if not v or v in ("-", "—", "不适用", "/"):
        return False
    digits = re.sub(r"[^\d]", "", v)
    return len(digits) >= 5 and sum(c.isdigit() for c in v) / max(len(v), 1) > 0.4


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-type", type=int, default=40)
    ap.add_argument("--out", default="data/eval_set_v2.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)

    # (metric, year) -> [{"doc_id","page","value","section"}]
    facts: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for line in CHUNKS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        b = json.loads(line)
        if b.get("kind") != "table":
            continue
        sec = b.get("section") or ""
        if not any(s in sec for s in TARGET_SECTIONS):
            continue
        header, rows = parse_table(b.get("text") or "")
        if not header:
            continue
        # 列 -> 年份
        col_year = {}
        for i, h in enumerate(header):
            y = year_of(h)
            if y:
                col_year[i] = y
        if not col_year:
            continue
        for r in rows:
            metric = clean_metric(r[0] if r else "")
            if not metric or not METRIC_OK.search(metric) or any(k in metric for k in SKIP_METRIC):
                continue
            for i, y in col_year.items():
                if i < len(r) and looks_like_value(r[i]):
                    facts[(metric, y)].append({
                        "doc_id": b["doc_id"], "page": b["page"],
                        "value": r[i], "metric": metric, "section": sec,
                    })

    print(f"抽取到 {len(facts)} 个 (指标,年份) 组合，"
          f"覆盖 {len({k[1] for k in facts})} 个年份")

    company = lambda d: d.split("：")[0]

    def mk(qid, typ, q, doc_id, page, value, note, must=None):
        return {"id": qid, "type": typ, "q": q,
                "evidence": [[doc_id, page]],
                "must_contain": [value] if must is None else must,
                "note": note}

    out, n = [], 0

    # ---- 1. single：直接问数值（含口语变体） ----
    singles = []
    for (metric, y), items in facts.items():
        # 同一 (指标,年份) 若有多家公司，说明这是跨公司事实，留给 multi_doc
        for it in items:
            comp = company(it["doc_id"])
            if random.random() < 0.55:
                spoken = SPOKEN.get(metric)
                if spoken and random.random() < 0.5:
                    q = f"{comp}{y}年{random.choice(spoken)}？"
                    note = "口语变体：用户不会说报表术语"
                else:
                    q = f"{comp}{y}年的{metric}是多少？"
                    note = f"{it['section']}"
                singles.append(mk("", "single", q, it["doc_id"], it["page"],
                                  it["value"], note))
    random.shuffle(singles)
    singles = singles[:args.per_type]
    for t in singles:
        n += 1
        t["id"] = f"v{n:03d}"
    out += singles

    # ---- 2. year_confuse：同一指标跨年，必须命中正确年份那份年报 ----
    cross = []
    for (metric, y), items in facts.items():
        years = {yy for (m, yy) in facts if m == metric}
        if len(years) < 2:
            continue
        for it in items:
            same_metric_other = [k for k in facts if k[0] == metric and k[1] != y]
            if not same_metric_other:
                continue
            comp = company(it["doc_id"])
            q = f"{comp}{y}年的{metric}是多少？"
            note = (f"跨年干扰：语料里该指标另有 "
                    f"{sorted({k[1] for k in same_metric_other})} 年的同名表")
            cross.append(mk("", "year_confuse", q, it["doc_id"], it["page"],
                            it["value"], note))
    random.shuffle(cross)
    cross = cross[:args.per_type]
    for t in cross:
        n += 1
        t["id"] = f"v{n:03d}"
    out += cross

    # ---- 3. metric_confuse：净利润 vs 扣非净利润，同表相邻行 ----
    mc = []
    for (metric, y), items in facts.items():
        if "扣除" in metric:
            continue
        for it in items:
            sib = [k for k in facts if k[1] == y and k[0] != metric
                   and "扣除" in k[0] and "净利润" in metric]
            if not sib:
                continue
            comp = company(it["doc_id"])
            q = f"{comp}{y}年的{metric}是多少？"
            note = "同表干扰：含扣非净利润行，数值接近但不同"
            mc.append(mk("", "metric_confuse", q, it["doc_id"], it["page"],
                         it["value"], note))
    random.shuffle(mc)
    mc = mc[: max(10, args.per_type // 2)]
    for t in mc:
        n += 1
        t["id"] = f"v{n:03d}"
    out += mc

    # ---- 4. multi_doc：同一指标同年跨公司比较（答案需覆盖多家） ----
    md = []
    for (metric, y), items in facts.items():
        comps = {company(x["doc_id"]) for x in items}
        if len(comps) < 3 or "营业收入" not in metric:
            continue
        q = f"各家公司{y}年的{metric}分别是多少？"
        md.append({"id": "", "type": "multi_doc", "q": q,
                   "evidence": [],          # 多家证据，recall 按 doc 级覆盖率判
                   "evidence_docs": [x["doc_id"] for x in items],
                   "must_contain": [],
                   "note": f"跨 {len(comps)} 家公司，按文档覆盖率评测"})
    random.shuffle(md)
    md = md[: min(10, len(md))]
    for t in md:
        n += 1
        t["id"] = f"v{n:03d}"
    out += md

    Path(ROOT / args.out).write_text(
        "\n".join(json.dumps(t, ensure_ascii=False) for t in out) + "\n",
        encoding="utf-8")

    from collections import Counter
    print("\n生成分布:", dict(Counter(t["type"] for t in out)))
    print(f"总计 {len(out)} 题 -> {ROOT / args.out}")
    print("\n样例:")
    for t in out[:3] + out[-2:]:
        print(f"  [{t['type']:14s}] {t['q'][:52]}  ev={t['evidence']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
