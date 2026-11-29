"""抓取光伏产业链上市公司年报 PDF（东方财富公告接口）。

用法：python tools/fetch_reports.py
产物：文档/*.pdf
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "文档"
DOCS.mkdir(exist_ok=True)

# 产业链分层：硅料 → 硅片 → 电池片 → 组件 → 逆变器 → 设备/辅材
STOCKS = {
    "601012": "隆基绿能",   # 硅片 + 组件
    "600438": "通威股份",   # 硅料 + 电池片
    "300274": "阳光电源",   # 逆变器 + 储能
    "002129": "TCL中环",    # 硅片
    "002459": "晶澳科技",   # 组件
    "688599": "天合光能",   # 组件 + 分布式
    "688303": "大全能源",   # 多晶硅
    "600732": "爱旭股份",   # 电池片
}

API = "https://np-anotice-stock.eastmoney.com/api/security/ann"
HDRS = {"User-Agent": "Mozilla/5.0", "Referer": "https://data.eastmoney.com/"}


def list_anns(code: str) -> list[dict]:
    out: list[dict] = []
    for page in range(1, 6):
        params = {"sr": -1, "page_size": 100, "page_index": page,
                  "ann_type": "A", "client_source": "web",
                  "stock_list": code, "f_node": 0}
        r = requests.get(API, params=params, headers=HDRS, timeout=30)
        r.raise_for_status()
        data = r.json().get("data") or {}
        items = data.get("list") or []
        if not items:
            break
        out.extend(items)
        if len(out) >= (data.get("total_hits") or 0):
            break
        time.sleep(0.4)
    return out


def pick_annual(items: list[dict]) -> dict | None:
    """只要最新一份完整的年度报告，排除摘要、英文版、问询函回复。"""
    cands = []
    for it in items:
        t = it.get("title", "")
        if "年度报告" not in t:
            continue
        if any(x in t for x in ("半年度", "摘要", "英文", "问询", "回复", "更正",
                                "已取消", "说明", "点评", "摘 要", "（更新后）的",
                                "取消", "季度")):
            continue
        cands.append(it)
    if not cands:
        return None
    cands.sort(key=lambda x: x.get("notice_date", ""), reverse=True)
    return cands[0]


def download(url: str, dest: Path) -> int:
    """东财 PDF 走 JS 挑战，requests 会被拦成 987 字节的 script 页。
    curl 的指纹能过，所以这里直接调系统 curl。"""
    subprocess.run(["curl", "-s", "--max-time", "180", "-L", url,
                    "-H", "User-Agent: Mozilla/5.0", "-o", str(dest)],
                   check=True)
    return dest.stat().st_size if dest.exists() else 0


def main() -> None:
    for code, name in STOCKS.items():
        dest = DOCS / f"{name}：年度报告.pdf"
        if dest.exists() and dest.stat().st_size > 500_000:
            print(f"[skip] {name} 已存在 {dest.stat().st_size // 1024} KB")
            continue
        try:
            items = list_anns(code)
            it = pick_annual(items)
            if not it:
                print(f"[warn] {name}({code}) 未找到年度报告，共 {len(items)} 条公告")
                continue
            url = f"https://pdf.dfcfw.com/pdf/H2_{it['art_code']}_1.pdf"
            size = download(url, dest)
            if size < 100_000:
                print(f"[warn] {name} 下载失败 {size} B  {url}")
                dest.unlink(missing_ok=True)
                continue
            print(f"[ok] {name} {it['title']} -> {size // 1024} KB")
            time.sleep(0.5)
        except Exception as e:
            print(f"[err] {name}: {e}")

    print("\n下载汇总：")
    for p in sorted(DOCS.glob("*.pdf")):
        print(f"  {p.name}  {p.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
