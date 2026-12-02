"""从年报汇总表自动生成评测题，把 13 题扩到百题量级。

【为什么要自动生成】
人工标注 100 题要几天，而且标注的是「我以为答案在哪一页」——和实际切片
对不上就会假失败。年报的「主要会计数据和财务指标」表结构极稳：

    ||2025 年|2024 年|本年比上年增减|2023 年|
    |营业收入（元）|29,050,247,640.35|28,418,504,235.63|2.22%|59,146,463,192.95|

按行抽取指标、按列取年份，gold evidence 精确到 (doc_id, page)，不存在
标注误差。数值本身当 must_contain，答案层也能自动判。

【五类题，各有针对性】
1. single         —— 直接问某年某指标，测基本召回
2. year_confuse   —— 语料里同一指标横跨 2023/2024/2025/2026 四份年报，
                      问 2023 年时若命中 2025 年报的同类表，就是年份混淆
3. metric_confuse —— 「净利润」与「扣非净利润」在同一张表相邻两行，
                      数值接近但不同，测的是能否精确到行而不是到表
4. multi_doc      —— 同年同指标跨公司对比，检索层按 evidence_docs 覆盖率判
5. abstain        —— 语料里必然没有的日频/未来数据，专测幻觉拒答

第 2 类是本轮扩语料的核心价值：7 份年报时根本没有跨年歧义可测。

用法：
    python tools/gen_eval.py --per-type 40 --out data/eval_set_v2.jsonl
"""

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.companies import company_of  # noqa: E402

CHUNKS = ROOT / "data" / "chunks.jsonl"

TARGET_SECTIONS = ("主要会计数据", "分季度主要财务")
# 只取有明确金额口径的指标，避免「加权平均净资产收益率」这类比率混进金额题
METRIC_OK = re.compile(r"营业收入|净利润|现金流量净额|总资产|净资产|每股收益")
SKIP_METRIC = ("稀释", "调整", "其中", "小计", "合计")
# 「扣除非经常性损益…的净利润」是合法科目，也是 metric_confuse 的题眼；
# 早期把它和「营业收入扣除金额」「扣除股份支付影响后的净利润」这类表格
# 解析残片一起用「扣除」关键字过滤，结果 facts 里永远没有含「扣除」的
# 指标，第 3 类题的兄弟行 sib 恒空 → metric_confuse 永远 0 题。
# 现在只放行标准扣非科目，其余含「扣除」的残片继续挡掉。
KEEP_DEDUCT = re.compile(r"扣除非经常性损益.*净利润")


def metric_allowed(m: str) -> bool:
    if not m or not METRIC_OK.search(m):
        return False
    if any(k in m for k in SKIP_METRIC):
        return False
    if "扣除" in m and not KEEP_DEDUCT.search(m):
        return False
    return True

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
    s = s.strip()
    # 表格里「本年比上年增减」这类列头会被解析进指标名，形成
    # 「影响后的归属于上市公司股东的净利润」这种不存在的科目。
    # 只保留末尾连续中文/字母/数字，掐掉前缀噪声。
    m = re.search(r"([\u4e00-\u9fa5A-Za-z0-9]{2,20})$", s)
    if m and m.group(1) != s and len(s) - len(m.group(1)) >= 2:
        s = m.group(1)
    # 明显是解析残片的直接丢弃，别让它变成一道没法回答的题
    if any(k in s for k in ("影响", "上年", "增减", "变动", "比例")):
        return ""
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
            if not metric_allowed(metric):
                continue
            for i, y in col_year.items():
                if i < len(r) and looks_like_value(r[i]):
                    facts[(metric, y)].append({
                        "doc_id": b["doc_id"], "page": b["page"],
                        "value": r[i], "metric": metric, "section": sec,
                    })

    print(f"抽取到 {len(facts)} 个 (指标,年份) 组合，"
          f"覆盖 {len({k[1] for k in facts})} 个年份")

    company = company_of  # 统一判据，不再自己硬切字符串

    # 同一 (指标,年份) 下可能有多份文档（年报 / 半年报 / 业绩快报），
    # 同一公司也可能有多份。若 evidence 只标其中一份、而答案出自另一份，
    # hit_evidence 会判成「没召回」—— 这是**假失败**，不是模型问题。
    # 所以按 (指标, 年份, 公司) 再聚合一次，evidence 覆盖该公司所有出处。
    by_comp: dict[tuple[str, int, str], list[dict]] = defaultdict(list)
    for (metric, y), items in facts.items():
        for it in items:
            by_comp[(metric, y, company(it["doc_id"]))].append(it)

    def mk(qid, typ, q, its, note, must=None, extra=None):
        ev = sorted({(x["doc_id"], int(x["page"])) for x in its})
        # 同一公司同年多份文档的数值可能不同，答案里出现任一合法值都算对
        # （must_contain 的 list 元素是 OR 语义）。
        vals = [x["value"] for x in its]
        row = {"id": qid, "type": typ, "q": q,
               "evidence": [[d, p] for d, p in ev],
               "must_contain": (must if must is not None else [vals]),
               "note": note}
        if extra:
            row.update(extra)
        return row

    out, n = [], 0

    def assign(rows):
        nonlocal n
        for t in rows:
            n += 1
            t["id"] = f"v{n:03d}"
        out.extend(rows)

    # ---- 1. single：直接问数值（含口语变体） ----
    singles = []
    for (metric, y, comp), its in by_comp.items():
        if random.random() < 0.55:
            spoken = SPOKEN.get(metric)
            # 年报里扣非科目名不统一（「归属于上市公司股东的扣除非经常性
            # 损益的净利润」/「扣除非经常性损益后净利润」…），精确 key
            # 匹配不上时用语义兜底，别让这类题永远走不到口语路径。
            if spoken is None and "扣除非经常性损益" in metric:
                spoken = SPOKEN["扣除非经常性损益的净利润"]
            if spoken and random.random() < 0.5:
                q = f"{comp}{y}年{random.choice(spoken)}？"
                note = "口语变体：用户不会说报表术语"
            else:
                q = f"{comp}{y}年的{metric}是多少？"
                note = f"{its[0]['section']}"
            singles.append(mk("", "single", q, its, note))
    random.shuffle(singles)
    assign(singles[:args.per_type])

    # ---- 2. year_confuse：同一指标跨年，必须命中正确年份那份年报 ----
    cross = []
    for (metric, y, comp), its in by_comp.items():
        years = {yy for (m, yy) in facts if m == metric}
        if len(years) < 2:
            continue
        q = f"{comp}{y}年的{metric}是多少？"
        note = (f"跨年干扰：语料里该指标另有 "
                f"{sorted(years - {y})} 年的同名表")
        cross.append(mk("", "year_confuse", q, its, note))
    random.shuffle(cross)
    assign(cross[:args.per_type])

    # ---- 3. metric_confuse：净利润 vs 扣非净利润，同表相邻行 ----
    mc = []
    for (metric, y, comp), its in by_comp.items():
        if "扣除非经常性损益" in metric:
            continue
        sib = [k for k in facts if k[1] == y and k[0] != metric
               and "扣除非经常性损益" in k[0] and "净利润" in metric]
        if not sib:
            continue
        q = f"{comp}{y}年的{metric}是多少？"
        mc.append(mk("", "metric_confuse", q, its,
                     "同表干扰：含扣非净利润行，数值接近但不同"))
    random.shuffle(mc)
    assign(mc[: max(10, args.per_type // 2)])

    # ---- 4. multi_doc：同一指标同年跨公司比较 ----
    # 旧版 evidence=[] 会让 hit_evidence 直接 return True（recall 恒 1）、
    # must_contain=[] 让 check_facts 恒 PASS，evidence_docs 全链路无人读 ——
    # 是彻头彻尾的假题。现在填真实 evidence 与真实数值，并附 evidence_docs
    # 供 run_eval 按「文档覆盖率」判召回。
    #
    # 参与公司必须截到 3 家：200 篇语料下同一个 (指标,年份) 可能覆盖 39 家，
    # 而检索层 top-5 最多来自 5 个 doc，按「覆盖 60% 的公司」判会恒 FAIL。
    # 真实用户也不会一次问 39 家，3 家才是可测的对比题。
    MAX_MD_COMPANIES = 3
    md = []
    for (metric, y), items in facts.items():
        by_c: dict[str, list[dict]] = defaultdict(list)
        for x in items:
            by_c[company(x["doc_id"])].append(x)
        comps = sorted(by_c)
        if len(comps) < MAX_MD_COMPANIES or "营业收入" not in metric:
            continue
        picked = random.sample(comps, MAX_MD_COMPANIES)
        picked_items = [x for c in picked for x in by_c[c]]
        q = f"{'、'.join(picked)}{y}年的{metric}分别是多少？"
        # must_contain 用 mk 默认的「所有数值合成一个 OR 组」：答案里出现
        # 这 3 家中任一家的数值即过答案层。不能用 AND 逐家校验——LLM 在
        # top-5 证据下不可能把 3 家全列全，那样会恒 FAIL。跨公司是否召回
        # 到多家，交给检索层 evidence_docs 覆盖率分支判（那才是主考点）。
        # 每家公司只留一个代表 doc，覆盖率口径才有明确分母。
        rep = [by_c[c][0] for c in picked]
        md.append(mk("", "multi_doc", q, picked_items,
                     f"跨 {len(picked)} 家公司，按文档覆盖率评测",
                     extra={"evidence_docs": [x["doc_id"] for x in rep]}))
    random.shuffle(md)
    assign(md[: min(10, len(md))])

    # ---- 5. abstain：语料里必然没有的日频/未来数据 ----
    # 不补这类题的话 v2 评测集 abstain_n=0，拒答正确率恒为 None，
    # 幻觉检测这一层就等于没测。
    abstain_q = [
        "2026年12月多晶硅致密料现货均价是多少？",
        "本周光伏组件出口报价是多少？",
        "2027年硅料期货主力合约收盘价是多少？",
        "今天隆基绿能的股票收盘价是多少？",
    ]
    assign([{"id": "", "type": "abstain", "q": q, "evidence": [],
             "must_contain": ["未提及"], "note": "拒答题：语料只有定期报告，无日频行情"}
            for q in abstain_q])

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
