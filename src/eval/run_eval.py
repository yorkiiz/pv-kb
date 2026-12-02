"""评测：检索层指标 + 答案层正确率。

设计要点（面试可讲）：
1. 检索层用 recall@k 对着「人工标注的证据位置（文档+页码）」算，
   这是客观指标，不依赖 LLM 打分，改动链路后能立刻看出是变好还是变坏。
2. 答案层用 must_contain 关键事实做校验，比 LLM-as-judge 便宜且稳定；
   对于"拒答"类问题，出现「未提及」才算对 —— 幻觉必须被单独计量。
3. 分层评测的意义：如果只测最终答案，你分不清是召回没拿到、
   还是召回到了但模型没用上。这两件事的修法完全不同。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # 项目根，随文件位置推导
EVAL = ROOT / "data" / "eval_set.jsonl"
OUT = ROOT / "data" / "eval_report.json"


def load_set(split: str = "all") -> list[dict]:
    """dev = q01-q24（用于校准权重），test = q25-q34（留出集，只看不调）。"""
    data = [json.loads(l) for l in EVAL.open(encoding="utf-8")]
    if split == "all":
        return data
    cut = 24
    return data[:cut] if split == "dev" else data[cut:]


def despace(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def check_facts(answer: str, must_contain: list) -> bool:
    """must_contain 是 AND 语义：每一项都必须出现。
    单项可以是列表，表示"或"（同一事实的多种合法写法，如 36 / 三十六、万元 / 元）。"""
    low = despace(answer)
    for m in must_contain:
        if isinstance(m, list):
            if not any(despace(x) in low for x in m):
                return False
        elif despace(m) not in low:
            return False
    return True


def hit_evidence(chunks: list[dict], evidence: list[list]) -> bool:
    if not evidence:
        return True
    got = {(c["doc_id"], int(c["page"])) for c in chunks}
    want = {(e[0], int(e[1])) for e in evidence}
    return bool(got & want)


# ---------------- 各检索配置 ----------------

def run_vector(q: str, k: int = 5) -> list[dict]:
    from src.index.vector import search
    return [h["chunk"] for h in search(q, top_k=k)]


def run_bm25(q: str, k: int = 5) -> list[dict]:
    from src.index.bm25 import BM25
    idx = BM25.load()
    return [h["chunk"] for h in idx.search(q, top_k=k)]


def run_hybrid(q: str, k: int = 5, rerank: bool = True) -> list[dict]:
    from src.retrieve.hybrid import retrieve
    r = retrieve(q, top_k=k, use_rerank=rerank)
    return r["results"]


def run_full(q: str, k: int = 5) -> dict:
    from src.pipeline import ask
    return ask(q, top_k=k)


CONFIGS = {
    "bm25": lambda q, k: run_bm25(q, k),
    "vector": lambda q, k: run_vector(q, k),
    "hybrid_rrf": lambda q, k: run_hybrid(q, k, rerank=False),
    "hybrid_rerank": lambda q, k: run_hybrid(q, k, rerank=True),
}


def eval_retrieval(k: int = 5, split: str = "all") -> dict:
    data = load_set(split)
    report = {}
    for name, fn in CONFIGS.items():
        hits, mrrs = 0, []
        per_type: dict[str, list[int]] = {}
        for item in data:
            chunks = fn(item["q"], k)
            ok = hit_evidence(chunks, item["evidence"])
            hits += int(ok)
            per_type.setdefault(item["type"], []).append(int(ok))
            # MRR：第一个命中的名次
            rank = 0
            if item["evidence"]:
                want = {(e[0], int(e[1])) for e in item["evidence"]}
                for i, c in enumerate(chunks, 1):
                    if (c["doc_id"], int(c["page"])) in want:
                        rank = i
                        break
            mrrs.append(1.0 / rank if rank else 0.0)
        report[name] = {
            "recall@k": round(hits / len(data), 3),
            "mrr": round(sum(mrrs) / len(mrrs), 3),
            "by_type": {t: round(sum(v) / len(v), 3) for t, v in per_type.items()},
        }
        print(f"{name:14s} recall@{k}={report[name]['recall@k']:.3f} "
              f"mrr={report[name]['mrr']:.3f}", flush=True)
    return report


def eval_answers(k: int = 5, limit: int | None = None, split: str = "all") -> dict:
    data = load_set(split)
    data = data[:limit] if limit else data
    ok, abst_ok, abst_n, rows = 0, 0, 0, []
    for i, item in enumerate(data, 1):
        r = run_full(item["q"], k)
        ans = r["answer"]["answer"]
        passed = check_facts(ans, item["must_contain"])
        ok += int(passed)
        if item["type"] == "abstain":
            abst_n += 1
            abst_ok += int(passed)
        rows.append({"id": item["id"], "type": item["type"], "q": item["q"],
                     "pass": passed, "answer": ans,
                     "citations": r["answer"]["citations"],
                     "route": r["route"]["strategy"]})
        flag = "PASS" if passed else "FAIL"
        print(f"[{i}/{len(data)}] {flag} {item['id']} {item['q'][:28]}", flush=True)
    return {
        "accuracy": round(ok / len(data), 3),
        "abstain_accuracy": round(abst_ok / abst_n, 3) if abst_n else None,
        "n": len(data),
        "details": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--split", default="all", choices=["all", "dev", "test"])
    args = ap.parse_args()

    # 报告必须自带后端归属：Qdrant 与 Chroma 同为 cosine 量纲时检索指标会
    # 逐项相同，没有这个字段就分不清这份报告跑在哪个库上，go/no-go 对比
    # 会失去证据意义（2026-12-02 迁移时踩过）。
    result = {"k": args.k,
              "vector_backend": os.environ.get("RAG_VECTOR_BACKEND", "qdrant").lower()}
    result["retrieval"] = eval_retrieval(args.k, args.split)
    if args.answers:
        print("\n--- 答案层（完整链路）---")
        result["answer"] = eval_answers(args.k, args.limit, args.split)
        print(f"\n答案正确率 {result['answer']['accuracy']:.3f}  "
              f"拒答正确率 {result['answer']['abstain_accuracy']}")

    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
