"""口语问法覆盖率自检：验证「没进词表」的问法还能不能把汇总表顶上来。

纯本地，不调 LLM / embedding：只用 BM25 单路，检查 top-5 里是否出现该公司
「主要会计数据 / 分季度主要财务」那张表。这样验证的是**检索层**，
和生成模型无关，结果可复现、不怕 API 抖动。

同时检查现有 13 题评测集有没有被新兜底误伤（触发数应为 0）。

用法：python tools/check_intent.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.index.bm25 import BM25  # noqa: E402
from src.index.store import find_sections  # noqa: E402
from src.retrieve.rewrite import expand_intent, normalize  # noqa: E402

SUMMARY_HINTS = ("主要会计数据", "分季度主要财务")

# 全部**不在** PROFIT_WORDS / REVENUE_WORDS 里 —— 专门测兜底，不测词表
CASES = [
    ("大全能源2025年日子好过吗", "大全能源"),
    ("大全能源这年干得怎么样", "大全能源"),
    ("大全能源有钱赚吗", "大全能源"),
    ("大全能源是不是不行了", "大全能源"),
    ("大全能源是不是赚翻了", "大全能源"),
    ("晶澳科技去年赚没赚到钱", "晶澳科技"),
    ("晶澳科技进账如何", "晶澳科技"),
    ("通威股份这年收成好不好", "通威股份"),
    ("阳光电源有没有亏空", "阳光电源"),
    ("天合光能业绩还行吗", "天合光能"),
    ("隆基绿能2025年算不算好年景", "隆基绿能"),
    ("TCL中环去年会不会亏", "TCL中环"),
]


def hit_summary(bm: BM25, query: str, company: str, k: int = 5) -> tuple[bool, str]:
    """top-k 里是否出现该公司汇总表切片。

    必须先按公司过滤再取 top-k —— 线上 hybrid.retrieve(company=...) 就是这么做的，
    单主体问题会把召回池锁在这家公司自己的年报里。不过滤的话，全库 top-5
    可能被别家公司的高分块占满，测出来的结果和真实链路不一致。
    """
    hits = [h for h in bm.search(query, top_k=50)
            if h["chunk"]["doc_id"].startswith(company)]
    for h in hits[:k]:
        c = h["chunk"]
        sec = c.get("section") or ""
        if any(s in sec for s in SUMMARY_HINTS):
            return True, f"{c['doc_id']} P{c['page']} · {sec[:24]}"
    return False, ""


def main() -> int:
    bm = BM25.load()
    n = len(CASES)
    s0 = s1 = s2 = 0
    print(f"{'问法':<28} {'改前':<6} {'形态兜底':<9} {'+结构钉入':<9} 命中位置")
    print("-" * 100)
    for raw, company in CASES:
        nq = normalize(raw)["query"]
        ie = expand_intent(nq)
        ok0, _ = hit_summary(bm, nq, company)
        ok1, where = hit_summary(bm, ie["query"], company)
        # 第三列：只有形态兜底触发时，系统才会按 doc_id + section 钉入汇总表
        pinned = bool(ie.get("fallback")
                      and find_sections(company, SUMMARY_HINTS, limit=3))
        ok2 = ok1 or pinned
        s0 += ok0
        s1 += ok1
        s2 += ok2
        where = where if ok1 else ("pinned" if pinned else "")
        print(f"{raw:<28} {'PASS' if ok0 else 'FAIL':<6} "
              f"{'PASS' if ok1 else 'FAIL':<9} "
              f"{'PASS' if ok2 else 'FAIL':<9} {where}")

    print("-" * 100)
    print(f"未进词表的口语问法：改前 {s0}/{n} → 形态兜底 {s1}/{n} → +结构钉入 {s2}/{n}")

    # 现有评测集零误伤检查
    eval_path = ROOT / "data" / "eval_set.jsonl"
    triggered = []
    if eval_path.exists():
        for line in eval_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            q = o.get("query") or o.get("q") or o.get("question") or ""
            if not q:
                continue
            ie = expand_intent(normalize(q)["query"])
            if ie["fallback"]:
                triggered.append(q)
    print(f"13 题基线被兜底触发：{len(triggered)} 题"
          + (f" → {triggered}" if triggered else "（零误伤）"))

    ok = s2 == n and not triggered
    print("\n结论：" + ("PASS —— 12 种新问法全部覆盖，基线未受影响" if ok
                     else "FAIL —— 见上表，需要收紧判据"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
