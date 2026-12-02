"""补抓历史年报（默认 2023 年），用于「同指标跨年比较」类评测题。

为什么用历史年报补量，而不是继续抓公告：
    1. 公告里能构成「知识」的比例本来就低——首轮 193 篇里有 30 篇是
       「募集资金专户监管协议」这类纯流程模板，正文通篇是套话。
    2. 年报信息密度最高（分产品收入、分季度数据、产销量、研发投入），
       且每家公司每年必发，供给稳定。
    3. 跨年份是真实的评测维度：问「2023 年毛利率」时，检索必须区分
       同公司不同年份的同名表——这正是 7 份年报时测不出来的东西。

用法：
    python tools/fetch_history.py --year 2023 --target 37
"""

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fetch_corpus as fc  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", default="2023")
    ap.add_argument("--target", type=int, default=37)
    ap.add_argument("--pause", type=float, default=0.5)
    args = ap.parse_args()

    fc.DOC_DIR.mkdir(parents=True, exist_ok=True)
    used = {p.stem for p in fc.DOC_DIR.glob("*.pdf")}
    # 磁盘上已有该公司该年份年报的，跳过——否则重跑会下一堆「（2）」
    have = {p.stem.split("：")[0] for p in fc.DOC_DIR.glob("*.pdf")
            if f"{args.year}年年度报告" in p.stem and "英文" not in p.stem
            and "Annual" not in p.stem}
    s = fc.new_session()
    want = f"{args.year}年年度报告"
    picked = []

    for idx, (code, name) in enumerate(fc.COMPANIES, 1):
        if len(picked) >= args.target:
            break
        if name in have:
            continue
        try:
            oid = fc.org_id(s, code, name)
            if not oid:
                continue
            column = "sse" if code.startswith("6") else "szse"
            d = fc.query(s, f"{code},{oid}", column, "category_ndbg_szsh", page=1, size=30)
        except Exception as e:              # noqa: BLE001
            print(f"[skip] {name}: {e}")
            continue

        for a in d.get("announcements") or []:
            t = fc.re.sub(r"</?em>", "", a.get("announcementTitle") or "")
            if want not in t or "摘要" in t or "修订" in t:
                continue
            if any(k in t for k in ("英文", "English", "Annual", "ANNUAL")):
                continue
            if a.get("adjunctType") != "PDF" or int(a.get("adjunctSize") or 0) < 500:
                continue
            if a["announcementId"] in {x["id"] for x in picked}:
                continue
            picked.append({"company": name, "code": code, "kind": want,
                           "title": fc.strip_company(t, name), "id": a["announcementId"],
                           "url": a["adjunctUrl"], "kb": int(a["adjunctSize"])})
            break
        print(f"[{idx}/{len(fc.COMPANIES)}] {name}: {len(picked)}/{args.target}")
        time.sleep(args.pause)

    print(f"\n== 下载 {len(picked)} 篇 {want} ==")
    ok, fail = [], []
    for i, it in enumerate(picked, 1):
        stem = fc.safe_name(f"{it['company']}：{it['title']}", used)
        dest = fc.DOC_DIR / (stem + ".pdf")
        try:
            n = fc.download(s, it["url"], dest)
            it.update({"doc_id": stem, "file": dest.name, "bytes": n, "ok": True})
            ok.append(it)
            print(f"  [{i}/{len(picked)}] {n/1024:6.0f}KB  {dest.name}")
        except Exception as e:              # noqa: BLE001
            it.update({"ok": False, "error": str(e)[:100]})
            fail.append(it)
            print(f"  [{i}/{len(picked)}] FAIL {stem}: {str(e)[:60]}")
        time.sleep(args.pause * 0.4)

    print(f"\n== 完成：{len(ok)} 成功 / {len(fail)} 失败 ==")
    return 0


if __name__ == "__main__":
    sys.exit(main())
