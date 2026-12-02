"""公司清单：全项目唯一真源。

【为什么要有这个模块】
原先 `CORE_COMPANIES`（7 家）写死在 `src/index/kg_pv.py`，被图谱、向量过滤、
重排、路由、查询归一、归因校验等 10 多处直接 import。语料扩到 200 篇 / 39 家后，
那 32 家公司会在这些地方**静默失效**：company 字段落空串、按公司过滤返回 0 条、
重排 doc_match 恒为 0、实体链接不上图节点 —— 全都不报错，最难排查。

所以这里做两件事：
1. `ALL_COMPANIES` 从 `data/corpus_manifest.json` 读（39 家），语料增删不用改代码；
2. `company_of(doc_id)` 提供统一的公司归属判据，替换掉各处自己的
   `startswith(CORE_COMPANIES)` / `c in head` 两套不一致逻辑。

【降级策略】
manifest 是随语料一起发布的构建期产物，正常一定存在。若运行时读不到
（比如手工裁剪过的镜像），降级到 `CORE_COMPANIES` 并打 warning —— **不静默**，
否则又会回到「32 家悄悄失效」的老问题。宁可吵，不可错。

【与 CORE_COMPANIES 的关系】
7 家是评测集、演示、跨公司对比题里用到的核心样本，保留它向后兼容；
但所有「覆盖全部语料」的语义一律改用 `ALL_COMPANIES`。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "corpus_manifest.json"

# 7 家核心样本，保留向后兼容。即使 manifest 缺失也能让核心问答跑起来。
CORE_COMPANIES = ["隆基绿能", "通威股份", "阳光电源", "TCL中环",
                  "晶澳科技", "天合光能", "大全能源"]


def _load_all() -> list[str]:
    """从 manifest 抽公司名；读不到时降级并告警。"""
    if not MANIFEST.exists():
        print(f"[companies] WARN: 缺 {MANIFEST}，降级到 {len(CORE_COMPANIES)} 家核心公司；"
              f"39 家语料的按公司过滤/图谱/归因会失效，请把 manifest 打进镜像。",
              file=sys.stderr)
        return list(CORE_COMPANIES)
    try:
        d = json.loads(MANIFEST.read_text(encoding="utf-8"))
        names = sorted({(x.get("company") or "").strip() for x in d.get("items", [])})
        names = [x for x in names if x]
        if not names:
            raise ValueError("manifest 里没有 company 字段")
        # 核心 7 家必须在语料里，否则说明 manifest 和代码版本对不上
        missing = [c for c in CORE_COMPANIES if c not in names]
        if missing:
            print(f"[companies] WARN: manifest 里缺核心公司 {missing}，"
                  f"可能语料版本不对", file=sys.stderr)
        return names
    except Exception as e:
        print(f"[companies] WARN: 读 manifest 失败（{type(e).__name__}: {e}），"
              f"降级到 {len(CORE_COMPANIES)} 家核心公司", file=sys.stderr)
        return list(CORE_COMPANIES)


ALL_COMPANIES: list[str] = _load_all()

# 按长度降序，防未来出现「隆基」/「隆基绿能」这类前缀包含时错配。
_BY_LEN: list[str] = sorted(ALL_COMPANIES, key=len, reverse=True)


def company_of(doc_id: str) -> str:
    """由 doc_id 反推公司名。全项目统一走这里，不再各处自己切。

    doc_id 形如 `隆基绿能：2025年年度报告`（文件名去扩展名）。
    先按全角/半角冒号切出头部 —— 这一步对 39 家都成立，不依赖名单；
    再用 ALL_COMPANIES 做白名单校验（按长度降序），防止头部里混进后缀或
    未来出现公司名互相包含时归错。

    关键：**绝不返回空串**。查不到就返回头部本身，至少该公司能被
    `where company=<head>` 过滤到 / 能被归因校验识别，而不是整条链路静默消失。
    """
    if not doc_id:
        return ""
    head = doc_id.split("：", 1)[0].split(":", 1)[0].strip()
    if not head:
        return ""
    for c in _BY_LEN:
        if head == c or head.startswith(c) or doc_id.startswith(c):
            return c
    return head


def is_known(company: str) -> bool:
    return company in ALL_COMPANIES


def indexed_companies() -> list[str]:
    """当前 **已建索引** 里真实存在的公司（按入库顺序）。

    和 ALL_COMPANIES 的区别很重要：manifest 是「语料清单」（39 家），
    但索引可能只建了一部分（比如现在只有 7 份年报）。跨公司对比题
    `retrieve_by_doc()` 是按公司逐个发向量检索的，若直接传 39 家，
    其中 32 家在没有索引时会各自白跑一次在线 embedding 再返回空。
    用这个函数，现状发 7 次，200 篇全量重建后自动变成 39 次，代码不用再改。

    走 SQLite 的 DISTINCT 分组，不经过 chunk_store() 全量 dict，很轻。
    """
    try:
        from src.index.store import doc_ids
        seen, out = set(), []
        for d in doc_ids():
            c = company_of(d)
            if c and c not in seen:
                seen.add(c)
                out.append(c)
        return out
    except Exception:
        # 索引还没建（doctor / 首次构建）时不要炸，退回语料清单
        return list(ALL_COMPANIES)


__all__ = ["ALL_COMPANIES", "CORE_COMPANIES", "company_of", "is_known",
           "indexed_companies"]
