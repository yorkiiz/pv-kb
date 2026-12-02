"""从巨潮资讯网批量拉取光伏产业链上市公司公告，扩充评测语料。

【为什么不按「全抓年报」的思路扩语料】
年报高度同构：同一套章节、同一张「主要会计数据」表、同一套分季度数据。
7 份年报时已经出现「问天合答大全」的张冠李戴，200 份年报会把这个问题
放大 200 倍——向量空间里几十张几乎同构的表互相争抢，召回率反而下降。
真实知识库是**异构**的：季报只有几张表、业绩快报是单张汇总、重大合同
是一句话事实、募集说明书是长技术文。所以按类型配额抓，而不是按公司抓满。

【为什么没有「投资者关系活动记录表」】
实测巨潮按关键词只能搜到 3 条《投资者关系管理制度》，这类记录表主要走
深交所互动易/上证 e 互动，不在公告全量里。不硬凑，换异构性更强的类型。

【文件命名】
doc_id = 文件名去扩展名。pipeline 的 company 过滤靠
`doc_id.startswith(公司名)`，所以文件名必须以公司全称开头。

用法：
    python tools/fetch_corpus.py --limit 20      # 试跑
    python tools/fetch_corpus.py                 # 全量 200 篇
"""

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DOC_DIR = ROOT / "文档"
MANIFEST = ROOT / "data" / "corpus_manifest.json"

UA = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"),
    "Referer": "http://www.cninfo.com.cn/new/commonUrl?url=disclosure/list/notice",
    "Accept": "*/*",
}
QUERY_API = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
SEARCH_API = "http://www.cninfo.com.cn/new/information/topSearch/query"
PDF_BASE = "http://static.cninfo.com.cn/"

# 光伏产业链 40 家 A 股上市公司（硅料→硅片→电池→组件→逆变器→辅材→设备→电站）
COMPANIES = [
    ("600438", "通威股份"), ("688303", "大全能源"), ("002129", "TCL中环"),
    ("601012", "隆基绿能"), ("002459", "晶澳科技"), ("688599", "天合光能"),
    ("688223", "晶科能源"), ("300118", "东方日升"), ("002506", "协鑫集成"),
    ("600537", "亿晶光电"), ("002865", "钧达股份"), ("600732", "爱旭股份"),
    ("300274", "阳光电源"), ("300763", "锦浪科技"), ("688390", "固德威"),
    ("300827", "上能电气"), ("688032", "禾迈股份"), ("605117", "德业股份"),
    ("601865", "福莱特"), ("002623", "亚玛顿"), ("601636", "旗滨集团"),
    ("603806", "福斯特"), ("688680", "海优新材"), ("603212", "赛伍技术"),
    ("688408", "中信博"), ("002897", "意华股份"), ("300316", "晶盛机电"),
    ("300751", "迈为股份"), ("300724", "捷佳伟创"), ("688516", "奥特维"),
    ("688556", "高测股份"), ("601877", "正泰电器"), ("601222", "林洋能源"),
    ("000591", "太阳能"), ("603105", "芯能科技"), ("603688", "石英股份"),
    ("001269", "欧晶科技"), ("300842", "帝科股份"), ("688503", "聚和材料"),
    ("688598", "金博股份"),
]

# 这 7 家 2025 年报已在语料里，再抓一次会让同一份年报有两套切片互相竞争，
# 改抓 2024 年报——顺带测「问 2025 答成 2024」的年份混淆。
EXISTING_2025 = {"通威股份", "大全能源", "TCL中环", "隆基绿能",
                 "晶澳科技", "天合光能", "阳光电源"}

# 定期报告走 category 精确检索（年报在 4 月发，翻页抓不到）
PERIODIC = [
    ("category_ndbg_szsh", "年度报告", 28),
    ("category_bndbg_szsh", "半年度报告", 22),
    ("category_yjdbg_szsh", "第一季度报告", 12),
    ("category_sjdbg_szsh", "第三季度报告", 10),
]

# 其余类型没有稳定 category，用「全量翻页 + 标题关键词」挑
KEYWORD_TYPES = [
    ("重大合同", ("重大合同", "中标", "框架协议", "采购合同", "销售合同", "供货",
                  "签订", "中标通知书", "战略合作"), 35),
    ("募集说明书", ("募集说明书", "向特定对象发行", "向不特定对象发行"), 15),
    ("产能与技术", ("投产", "扩产", "技改", "量产", "项目", "产能", "产线"), 30),
    ("业绩预告", ("业绩预告", "业绩快报", "业绩预增", "业绩预亏"), 28),
    ("关联交易", ("关联交易", "对外投资", "收购", "增资", "设立子公司"), 20),
]

SKIP_TITLE = ("摘要", "英文", "English", "已取消", "更正公告", "补充公告",
              "监事会", "独立董事", "保荐", "审计报告", "内部控制", "社会责任",
              "ESG", "持续督导", "核查意见", "法律意见书", "会议通知", "通知",
              "管理制度", "章程", "议事规则", "工作制度",
              # 纯模板文本，通篇是「不影响公司正常经营」这类套话
              "现金管理", "受托管理",
              # 定增/重组的配套说明文件，正文常是空模板，没有语料价值
              "的说明", "不存在", "承诺", "自查报告", "专项说明")

ILLEGAL = re.compile(r'[\\/:*?"<>|\r\n\t]')


def strip_company(title: str, name: str) -> str:
    """去掉标题开头的公司名与「股份有限公司」类后缀，只留事件描述。"""
    t = re.sub(r"</?em>", "", title or "")
    if t.startswith(name):
        t = t[len(name):]
    # 「新能源科技股份有限公司2025年年度报告」→「2025年年度报告」
    t = re.sub(r"^[\u4e00-\u9fa5A-Za-z]{0,14}(?:股份)?有限公司", "", t)
    t = re.sub(r"^(?:集团)?(?:股份)?有限公司", "", t)
    t = ILLEGAL.sub("", t)
    t = re.sub(r"\s+", "", t)
    return t.strip()[:76]


def new_session() -> requests.Session:
    s = requests.Session()
    s.trust_env = False          # 绕开系统代理，巨潮是境内直连
    s.headers.update(UA)
    return s


def with_retry(fn, tries: int = 3, base: float = 0.8):
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:      # noqa: BLE001
            last = e
            time.sleep(base * (i + 1) + random.random() * 0.3)
    raise last


def org_id(s: requests.Session, code: str, name: str) -> str:
    def call():
        r = s.post(SEARCH_API, data={"keyWord": name, "maxNum": "10"}, timeout=20)
        r.raise_for_status()
        for it in r.json():
            if it.get("code") == code:
                return it["orgId"]
        return ""
    return with_retry(call)


def query(s: requests.Session, stock: str, column: str, category: str,
          page: int = 1, size: int = 30) -> dict:
    def call():
        r = s.post(QUERY_API, timeout=25, data={
            "pageNum": page, "pageSize": size, "column": column,
            "tabName": "fulltext", "plate": "", "stock": stock, "searchkey": "",
            "secid": "", "category": category, "trade": "", "seDate": "",
            "sortName": "", "sortType": "", "isHLtitle": "true",
        })
        r.raise_for_status()
        return r.json()
    return with_retry(call)


def download(s: requests.Session, url: str, dest: Path) -> int:
    def call():
        r = s.get(PDF_BASE + url, timeout=150)
        r.raise_for_status()
        body = r.content
        if not body.startswith(b"%PDF-"):
            raise ValueError("not a pdf: " + body[:16].decode("latin-1", "ignore"))
        dest.write_bytes(body)
        return len(body)
    return with_retry(call, tries=3)


def safe_name(stem: str, used: set) -> str:
    cand, n = stem, 2
    while cand in used:
        cand = f"{stem}（{n}）"
        n += 1
    used.add(cand)
    return cand


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0, help="试跑：最多下载这么多篇")
    ap.add_argument("--pause", type=float, default=0.5)
    ap.add_argument("--pages", type=int, default=8, help="每家翻几页找非定期公告")
    args = ap.parse_args()

    DOC_DIR.mkdir(parents=True, exist_ok=True)
    used = {p.stem for p in DOC_DIR.glob("*.pdf")}
    s = new_session()

    quota = {label: n for _, label, n in PERIODIC}
    quota.update({label: n for label, _, n in KEYWORD_TYPES})

    picked: list[dict] = []
    seen: set = set()
    co_taken = [0]        # 当前公司已取篇数（闭包内可变）

    # 续抓：读已有清单，扣减已完成配额并跳过已下 ID。
    # 首轮只到 145 篇（重大合同这类公告近期本身就少），续抓补齐，
    # 不重新抓一遍已下载的，避免同名去重变成「（2）」。
    resume = 0
    if MANIFEST.exists() and not args.limit:
        old = json.loads(MANIFEST.read_text(encoding="utf-8"))
        for it in old.get("items", []):
            seen.add(it["id"])
            if it.get("kind") in quota:
                quota[it["kind"]] = max(0, quota[it["kind"]] - 1)
            resume += 1
        print(f"[续抓] 已有 {resume} 篇，剩余配额 {sum(quota.values())} 篇")

    cap = args.limit or (sum(quota.values()) if resume else args.target)
    # 每家最多取几篇：200 篇 / 40 家 = 5。不加这条会变成前十几家吃满配额，
    # 公司覆盖面只有 1/3，company 过滤和跨公司混淆都测不出来。
    per_cap = max(1, math.ceil(cap / len(COMPANIES)))

    def take(company, code, kind, a) -> bool:
        if quota.get(kind, 0) <= 0 or co_taken[0] >= per_cap:
            return False
        aid = a["announcementId"]
        if aid in seen or a.get("adjunctType") != "PDF":
            return False
        if int(a.get("adjunctSize") or 0) < 60:
            return False
        if any(k in re.sub(r"</?em>", "", a["announcementTitle"]) for k in SKIP_TITLE):
            return False
        title = strip_company(a["announcementTitle"], company)
        if len(title) < 4:
            return False
        seen.add(aid)
        picked.append({
            "company": company, "code": code, "kind": kind, "title": title,
            "id": aid, "url": a["adjunctUrl"], "kb": int(a["adjunctSize"]),
            "date": time.strftime("%Y-%m-%d", time.localtime(
                int(a["announcementTime"]) / 1000)),
        })
        quota[kind] -= 1
        co_taken[0] += 1
        return True

    for idx, (code, name) in enumerate(COMPANIES, 1):
        if len(picked) >= cap:
            break
        try:
            oid = org_id(s, code, name)
        except Exception as e:             # noqa: BLE001
            print(f"[skip] {name} orgId: {e}")
            continue
        if not oid:
            continue
        stock = f"{code},{oid}"
        column = "sse" if code.startswith("6") else "szse"
        co_taken[0] = 0

        # 定期报告：每家每类只取 1 篇，保证覆盖分散
        for cat, label, _ in PERIODIC:
            if quota.get(label, 0) <= 0 or co_taken[0] >= per_cap:
                continue
            try:
                d = query(s, stock, column, cat, page=1, size=10)
            except Exception:
                continue
            anns = d.get("announcements") or []
            if label == "年度报告" and name in EXISTING_2025:
                # 挑 2024 年报，避免和已有语料重复
                anns = [a for a in anns
                        if "2024年年度报告" in re.sub(r"</?em>", "", a["announcementTitle"])]
            elif label == "年度报告":
                # 修订版放后面，优先原版
                anns = ([a for a in anns if "修订" not in a["announcementTitle"]]
                        + [a for a in anns if "修订" in a["announcementTitle"]])
            for a in anns:
                if take(name, code, label, a):
                    break
            time.sleep(args.pause * 0.5)

        # 非定期公告：翻页后按标题关键词归类，每家每类只取 1 篇
        got_kinds = set()
        for page in range(1, args.pages + 1):
            if co_taken[0] >= per_cap:
                break
            live = [k for k, v in quota.items() if v > 0
                    and k not in {p[1] for p in PERIODIC} and k not in got_kinds]
            if not live:
                break
            try:
                d = query(s, stock, column, "", page=page, size=30)
            except Exception:
                continue
            for a in d.get("announcements") or []:
                t = re.sub(r"</?em>", "", a.get("announcementTitle") or "")
                for label, kws, _ in KEYWORD_TYPES:
                    if quota.get(label, 0) <= 0 or label in got_kinds:
                        continue
                    if not any(k in t for k in kws):
                        continue
                    if take(name, code, label, a):
                        got_kinds.add(label)
                        break
            time.sleep(args.pause)

        print(f"[{idx}/{len(COMPANIES)}] {name}: 累计 {len(picked)}/{cap}")
        if len(picked) >= cap:
            break

    print(f"\n== 计划下载 {len(picked)} 篇 ==")
    ok, fail = [], []
    for i, item in enumerate(picked, 1):
        stem = safe_name(f"{item['company']}：{item['title']}", used)
        dest = DOC_DIR / (stem + ".pdf")
        try:
            n = download(s, item["url"], dest)
            item.update({"doc_id": stem, "file": dest.name, "bytes": n, "ok": True})
            ok.append(item)
            print(f"  [{i}/{len(picked)}] {n/1024:6.0f}KB  {dest.name}")
        except Exception as e:             # noqa: BLE001
            item.update({"doc_id": None, "ok": False, "error": str(e)[:120]})
            fail.append(item)
            print(f"  [{i}/{len(picked)}] FAIL {stem}: {str(e)[:70]}")
        time.sleep(args.pause * 0.4 + random.random() * 0.2)

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({
        "total": len(ok), "failed": len(fail),
        "by_kind": {k: sum(1 for x in ok if x["kind"] == k) for k in quota},
        "total_mb": round(sum(x["bytes"] for x in ok) / 1048576, 1),
        "items": ok, "errors": fail,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n== 完成：成功 {len(ok)}，失败 {len(fail)}，"
          f"合计 {sum(x['bytes'] for x in ok)/1048576:.0f}MB ==")
    print("清单 ->", MANIFEST)
    return 0 if len(ok) >= cap * 0.9 else 1


if __name__ == "__main__":
    sys.exit(main())
