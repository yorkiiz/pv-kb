"""参数消融实验：用与 run_eval 完全相同的口径（evidence 页命中 + MRR），
单变量扫 RRF 权重和 BLEND，验证 README 里那两个结论不是编的。

用法：
    python -m src.eval.ablation --sweep rrf
    python -m src.eval.ablation --sweep blend
    python -m src.eval.ablation --sweep rrf --split dev

注意：口径必须用 hit_evidence（文档+页码是否命中），
不要用 must_contain（答案文本里有没有这个数字）——那是答案层指标，
两者不可混用，混了就会得出"等权比加权好"这种错误结论。
"""

from __future__ import annotations

import argparse

from src.eval.run_eval import hit_evidence, load_set
from src.retrieve import hybrid


def score(split: str = "all", k: int = 5, **kwargs) -> tuple[float, float, float]:
    """返回 (recall@k, mrr, 平均耗时ms)。"""
    import time

    data = load_set(split)
    hits, mrrs, cost = 0, [], 0.0
    for item in data:
        t = time.perf_counter()
        chunks = hybrid.retrieve(item["q"], top_k=k, **kwargs)["results"]
        cost += (time.perf_counter() - t) * 1000

        hits += int(hit_evidence(chunks, item["evidence"]))
        rank = 0
        if item["evidence"]:
            want = {(e[0], int(e[1])) for e in item["evidence"]}
            for i, c in enumerate(chunks, 1):
                if (c["doc_id"], int(c["page"])) in want:
                    rank = i
                    break
        mrrs.append(1.0 / rank if rank else 0.0)
    return hits / len(data), sum(mrrs) / len(mrrs), cost / len(data)


def sweep_rrf(split: str, k: int) -> None:
    print(f"\n[RRF 权重扫描] split={split} k={k}  关掉重排，只看融合")
    print(f"{'w_bm25':>8s}{'recall@k':>12s}{'mrr':>9s}   说明")
    for w in (0.0, 0.2, 0.4, 0.6, 1.0):
        r, m, _ = score(split, k, use_rerank=False, w_bm25=w)
        note = {0.0: "只用向量", 0.4: "当前默认值", 1.0: "等权（会掉分）"}.get(w, "")
        print(f"{w:8.1f}{r:12.3f}{m:9.3f}   {note}")


def sweep_blend(split: str, k: int) -> None:
    print(f"\n[重排混合比扫描] split={split} k={k}  1.0 = 纯特征重排，0 = 纯 RRF")
    print(f"{'BLEND':>8s}{'recall@k':>12s}{'mrr':>9s}   说明")
    old = hybrid.BLEND
    for b in (0.0, 0.35, 0.5, 0.7, 1.0):
        hybrid.BLEND = b
        r, m, _ = score(split, k, use_rerank=True)
        note = {0.0: "纯 RRF 名次", 0.7: "当前默认值", 1.0: "纯特征（会崩）"}.get(b, "")
        print(f"{b:8.2f}{r:12.3f}{m:9.3f}   {note}")
    hybrid.BLEND = old


def baseline(split: str, k: int) -> None:
    print(f"\n[基线] split={split} k={k}")
    from src.eval.run_eval import run_bm25, run_vector
    for name, fn in (("bm25", run_bm25), ("vector", run_vector)):
        data = load_set(split)
        hits = sum(int(hit_evidence(fn(it["q"], k), it["evidence"])) for it in data)
        print(f"{name:8s} recall@{k}={hits / len(data):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="all", choices=["rrf", "blend", "all"])
    ap.add_argument("--split", default="all", choices=["all", "dev", "test"])
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    baseline(args.split, args.k)
    if args.sweep in ("rrf", "all"):
        sweep_rrf(args.split, args.k)
    if args.sweep in ("blend", "all"):
        sweep_blend(args.split, args.k)
    print()


if __name__ == "__main__":
    main()
