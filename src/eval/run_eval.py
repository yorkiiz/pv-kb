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
# 默认值保留向后兼容；扩到 200 篇后用 --eval-set / --out 指向新评测集与报告，
# 避免 gen_eval.py 生成的题永远不被读到、或不同后端的报告互相覆盖。
EVAL = ROOT / "data" / "eval_set.jsonl"
OUT = ROOT / "data" / "eval_report.json"


def load_set(split: str = "all", eval_path: str | Path | None = None) -> list[dict]:
    """加载评测集。dev 用于校准权重，test 是留出集只看不调。

    切分按**实际题数**的 70% 算，不再写死 cut=24：那是旧项目 34 题时代的值，
    在 13 题集上跑 `--split test` 会得到空列表并触发除零；在 100+ 题的
    v2 评测集上又会把绝大部分题错划进 dev。
    """
    path = ROOT / eval_path if eval_path else EVAL
    data = [json.loads(l) for l in Path(path).open(encoding="utf-8")]
    if not data:
        raise ValueError(f"评测集为空: {path}")
    if split == "all":
        return data
    cut = max(1, int(len(data) * 0.7))
    cut = min(cut, len(data) - 1)  # 保证 test 至少 1 题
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


def hit_evidence(chunks: list[dict], evidence: list[list],
                 evidence_docs: list[str] | None = None,
                 min_cover: float = 0.6) -> bool:
    """检索层是否命中 gold 证据。

    两种口径：
    - 普通题：命中任意一个 (doc_id, page) 即算命中；
    - 跨公司题（带 evidence_docs）：改判「覆盖了多少家文档」，
      至少命中 min(全部, max(2, 比例算出的家数)) 家才算过。否则 top-k
      里只要出现一家就算 recall=1，跨文档对比的翻车方式（只召回一家）
      根本测不出来。绝对下限 2 家是必需的：200 篇下 evidence_docs 可能
      几十个 doc，而 top-5 最多来自 5 个 doc，纯比例口径会恒 FAIL。

    evidence 为空且无 evidence_docs 时返回 True（拒答题不考察召回）。
    """
    got_docs = {c["doc_id"] for c in chunks}
    if evidence_docs:
        want = set(evidence_docs)
        need = min(len(want), max(2, int(len(want) * min_cover)))
        return len(got_docs & want) >= need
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


def eval_retrieval(k: int = 5, split: str = "all",
                   eval_path: str | Path | None = None) -> dict:
    data = load_set(split, eval_path)
    report = {}
    for name, fn in CONFIGS.items():
        hits, mrrs = 0, []
        per_type: dict[str, list[int]] = {}
        for item in data:
            chunks = fn(item["q"], k)
            docs = item.get("evidence_docs")
            ok = hit_evidence(chunks, item.get("evidence", []), docs)
            hits += int(ok)
            per_type.setdefault(item["type"], []).append(int(ok))
            # MRR：第一个命中的名次。跨公司题按「第几家文档被召回」算，
            # 否则它 evidence 里的页很多、rank 恒为 1，MRR 没意义。
            rank = 0
            if docs:
                want_d = set(docs)
                # 与 hit_evidence 的覆盖率口径保持一致（至少 2 家）
                need = min(len(want_d), max(2, int(len(want_d) * 0.6)))
                seen = set()
                for i, c in enumerate(chunks, 1):
                    seen.add(c["doc_id"])
                    if len(seen & want_d) >= need:
                        rank = i
                        break
            elif item.get("evidence"):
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


def eval_answers(k: int = 5, limit: int | None = None, split: str = "all",
                 eval_path: str | Path | None = None) -> dict:
    data = load_set(split, eval_path)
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
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--split", default="all", choices=["all", "dev", "test"])
    # 扩到 200 篇后评测集会换（gen_eval.py 生成 v2），报告也要能分开留档，
    # 不再把「7 份年报基线」和「200 篇全量」写进同一个文件互相覆盖。
    ap.add_argument("--eval-set", default=None,
                    help="评测集路径，默认 data/eval_set.jsonl")
    ap.add_argument("--out", default=None,
                    help="报告输出路径，默认 data/eval_report.json")
    args = ap.parse_args()
    if args.out:
        OUT = ROOT / args.out

    # 报告必须自带后端归属：Qdrant 与 Chroma 同为 cosine 量纲时检索指标会
    # 逐项相同，没有这个字段就分不清这份报告跑在哪个库上，go/no-go 对比
    # 会失去证据意义（2026-12-02 迁移时踩过）。
    result = {"k": args.k,
              "vector_backend": os.environ.get("RAG_VECTOR_BACKEND", "qdrant").lower()}
    if args.eval_set:
        result["eval_set"] = str(args.eval_set)
    result["retrieval"] = eval_retrieval(args.k, args.split, args.eval_set)
    if args.answers:
        print("\n--- 答案层（完整链路）---")
        result["answer"] = eval_answers(args.k, args.limit, args.split, args.eval_set)
        abst = result["answer"]["abstain_accuracy"]
        # 新生成的 v2 评测集可能没有 abstain 题，别打印 None 当作指标
        print(f"\n答案正确率 {result['answer']['accuracy']:.3f}  "
              f"拒答正确率 {abst if abst is not None else 'N/A(本集无拒答题)'}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
