"""联网检索：给需求二里「大模型查到的*新*数据」一个真实落点。

【为什么必须有这一路】
年报是截止日的快照（2025 年报 ≈ 2026 年 4 月发布）。问「本周多晶硅什么价」
「最新的产能政策怎么定」，本地语料一个字都没有，只能拒答。
一个产业知识库如果只能回答「过去」，它就只是个离线档案库，不是产业库。

【为什么不让「大模型自己去查」】
模型没有联网能力。所谓「大模型查到的数据」，在工程上就是：
给它一个检索工具 → 把返回的网页当证据喂回上下文 → 仍然要求它按编号引用。
本质还是 RAG，变的只是证据来源从本地 pdf 换成了网页。
把这句话讲清楚，比假装模型能上网重要得多——不给检索工具，它只会把训练期
记忆当事实编出来，而且编得像真的。

【网页证据和 pdf 证据的三个本质差别，这决定了下面每一处设计】
1. **没有版本**。同一个 URL 的内容明天会变，所以引用必须带「发布时间」。
   只有 URL 没有日期的引用，等于没有引用。
2. **没有页码**。回不到「第 37 页」，只能回到那篇文章本身。
3. **量纲是市场口径**。网页里的「多晶硅 34080 元/吨」不会出现在任何年报里，
   所以公司-数字一致性校验（check_company_attribution）必须跳过网页来源，
   否则每一句都误报。

【降级原则】
搜索接口挂了、超时了、返回格式变了——一律返回空列表并记下原因，
不能让整条问答链路抛异常。宁可这一个问题没有网络来源，
也不能因为外部接口抖动让整个服务 500。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_PATH = ROOT / "data" / "web_cache.json"

# 联网开关。三档，默认 auto：
#   off    完全不联网（离线演示、内网评审用）
#   auto   只在「路由判定为时效性问题」时联网（年报里根本没有日频价格）
#   always 每条问题都尝试联网（排障用，正常别开：会拖慢 2-5 秒）
MODE = os.environ.get("RAG_WEB", "auto").strip().lower()
_OFF = ("0", "off", "false", "no", "none")
_ALWAYS = ("1", "always", "on", "true", "yes")


def enabled(route: dict, force: bool | None = None) -> bool:
    """是否该为这条问题联网。

    `force` 来自 API 请求（用户在界面上勾不勾「联网补充」），优先级最高：
    使用者显式要求的事，不该被一个环境变量的默认值否掉。
    """
    if force is True:
        return True
    if force is False:
        return False
    if MODE in _OFF:
        return False
    if MODE in _ALWAYS:
        return True
    return bool(route.get("web"))


def status() -> dict:
    """给 /api/stats 和 doctor 看：模式是什么、curl 在不在。

    这个项目对外部接口一律走 curl（见 `_curl` 的注释），所以 curl 缺失
    等于「联网这一路静默失效」——必须在启动时就能看出来。
    """
    import shutil
    return {"mode": MODE, "curl": bool(shutil.which("curl")),
            "cache": CACHE_PATH.exists()}
CACHE_TTL = 6 * 3600  # 6 小时：够覆盖一次演示，又不至于把昨天的行情当今天

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36")
TIMEOUT = 10

# 搜索关键词要先把问句外壳剥掉。「本周多晶硅价格是多少？」直接丢给搜索接口，
# 命中率明显低于「多晶硅价格」——搜索引擎不擅长处理中文疑问句。
_STRIP = re.compile(r"[？?。！!，,、\s]+$")
_QWORDS = ("请问", "帮我查一下", "帮我查", "查一下", "是多少", "大概多少",
           "多少钱", "怎么样", "如何", "什么", "多少", "呢", "吗")


def clean_query(q: str) -> str:
    s = _STRIP.sub("", q.strip())
    for w in _QWORDS:
        s = s.replace(w, "")
    return s.strip() or q.strip()


# ---------------------------------------------------------------- 缓存
def _cache_read() -> dict:
    if not CACHE_PATH.exists():
        return {}
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _cache_get(key: str):
    hit = _cache_read().get(key)
    if not hit:
        return None
    if time.time() - hit.get("ts", 0) > CACHE_TTL:
        return None
    return hit.get("value")


def _cache_put(key: str, value) -> None:
    data = _cache_read()
    data[key] = {"ts": time.time(), "value": value}
    # 只留最近 200 条，避免缓存文件无限长
    if len(data) > 200:
        for k in sorted(data, key=lambda k: data[k].get("ts", 0))[:len(data) - 200]:
            data.pop(k, None)
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(data, ensure_ascii=False),
                              encoding="utf-8")
    except OSError:
        pass


# ---------------------------------------------------------------- providers
def _strip_em(s: str) -> str:
    return re.sub(r"</?em>", "", s or "").replace("&nbsp;", " ").strip()


def _curl(url: str, timeout: int = 12, referer: str | None = None) -> str:
    """走 curl 而不是 requests。

    这不是洁癖：同一个 URL、同一组 header，requests 拿回来的是 698 字节的
    降级结果（hitsTotal=1，一条达利食品的无关数据），curl 拿回来才是正常的
    搜索结果。差别在 TLS 指纹和 HTTP/1.1 头序，服务端按指纹区分了返回内容。
    抓 PDF 时踩过一次同样的坑（requests 拿到 987 字节的 JS 挑战页），
    所以这个项目对外部接口一律用 curl 通道。

    用 bytes 捕获再显式解码：text=True 会按系统代码页（cp936）解码，
    中文标题会变乱码。
    """
    cmd = ["curl", "-sS", "-m", str(timeout), "-A", UA, "-L"]
    if referer:
        cmd += ["-H", f"Referer: {referer}"]
    cmd.append(url)
    try:
        r = subprocess.run(cmd, capture_output=True)
    except Exception:
        return ""
    raw = r.stdout or b""
    for enc in ("utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def _eastmoney(q: str, n: int) -> list[dict]:
    """东方财富资讯搜索。免 Key，中文财经源，返回带发布时间和原文链接。

    选它做默认源的理由：光伏的价格/政策/扩产消息，国内财经媒体是第一落点，
    而且它给的是结构化 JSON，不用解析搜索结果的 HTML（那玩意儿三天两头改版）。
    """
    param = json.dumps({
        "uid": "", "keyword": q, "type": ["cmsArticleWebOld"],
        "client": "web", "clientType": "web", "clientVersion": "curr",
        "param": {"cmsArticleWebOld": {
            # sort 必须是 default（相关度），不能是 time。
            # 传 time 时这个接口会把 keyword 当装饰、直接按时间倒序返回全网最新，
            # 结果就是问「本周多晶硅价格」返回美联储加息和金价——实测确认过。
            # 时效性由下面的 `_recency` 加权处理，不靠接口排序。
            "searchScope": "default", "sort": "default",
            "pageIndex": 1, "pageSize": max(n, 5),
            "preTag": "<em>", "postTag": "</em>"}},
    }, ensure_ascii=False)
    url = ("https://search-api-web.eastmoney.com/search/jsonp?cb=cb&param="
           + urllib.parse.quote(param))
    body = _curl(url, referer="https://so.eastmoney.com/").strip()
    if not body or "cmsArticleWebOld" not in body:
        return []
    body = body[body.find("(") + 1: body.rfind(")")]
    rows = (json.loads(body).get("result") or {}).get("cmsArticleWebOld") or []
    out = []
    for x in rows:
        if not x.get("url"):
            continue
        out.append({
            "title": _strip_em(x.get("title")),
            "content": _strip_em(x.get("content")),
            "date": (x.get("date") or "")[:10],
            "media": x.get("mediaName") or "东方财富",
            "url": x["url"],
        })
    return out[:n]


def _post_json(url: str, payload: dict, headers: dict | None = None,
               timeout: int = 20) -> dict:
    """POST + JSON，同样走 curl 通道，避免 requests 被指纹识别。"""
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                     encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
        tmp = f.name
    cmd = ["curl", "-sS", "-m", str(timeout), "-A", UA, "-X", "POST",
           "-H", "Content-Type: application/json", "--data-binary", f"@{tmp}", url]
    for k, v in (headers or {}).items():
        cmd += ["-H", f"{k}: {v}"]
    try:
        r = subprocess.run(cmd, capture_output=True)
        return json.loads((r.stdout or b"{}").decode("utf-8", errors="ignore") or "{}")
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _tavily(q: str, n: int) -> list[dict]:
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        return []
    data = _post_json("https://api.tavily.com/search",
                      {"api_key": key, "query": q, "max_results": n,
                       "search_depth": "basic"})
    return [{"title": x.get("title", ""), "content": (x.get("content") or "")[:600],
             "date": (x.get("published_date") or "")[:10],
             "media": "网页", "url": x.get("url", "")}
            for x in (data.get("results") or []) if x.get("url")]


def _bocha(q: str, n: int) -> list[dict]:
    key = os.environ.get("BOCHA_API_KEY")
    if not key:
        return []
    data = _post_json("https://api.bochaai.com/v1/web-search",
                      {"query": q, "count": n, "summary": True},
                      headers={"Authorization": f"Bearer {key}"})
    pages = (((data.get("data") or {}).get("webPages") or {}).get("value")) or []
    return [{"title": x.get("name", ""),
             "content": x.get("summary") or x.get("snippet") or "",
             "date": (x.get("datePublished") or "")[:10],
             "media": (x.get("siteName") or "网页"), "url": x.get("url", "")}
            for x in pages if x.get("url")]


# 判断相关性时要忽略的词：时间词和「问价」类词几乎出现在每条财经新闻里，
# 拿它们做匹配等于不过滤（「本周国内生猪均价」既含「本周」也含「价格」）。
_WEAK = {"本周", "本周内", "今日", "今天", "最新", "现在", "当前", "目前",
         "最近", "近期", "本月", "上月", "上个月", "今年", "实时", "刚刚",
         "价格", "报价", "均价", "行情", "消息", "新闻", "动态", "情况", "是多少"}


def _terms(kw: str) -> list[str]:
    from src.index.text_utils import tokenize
    return [t for t in tokenize(kw) if t not in _WEAK and len(t) >= 2]


def _relevant(hit: dict, kw: str) -> bool:
    """标题+摘要里至少要出现一个**实体词**，否则丢掉。

    搜索引擎对模糊查询会"尽力而为"：搜「本周多晶硅价格」时它可能给你
    最近的财经要闻（实测返回过美联储加息、金价、生猪均价）。这些内容
    喂进上下文只会把模型带偏——宁可这一问没有网络来源，也不能给一条错的。
    """
    body = f"{hit.get('title', '')}{hit.get('content', '')}"
    terms = _terms(kw)
    return any(t in body for t in terms) if terms else True


def search(q: str, n: int = 6) -> dict:
    """返回 {"hits": [...], "provider": str, "error": str}。永不抛异常。"""
    kw = clean_query(q)
    ck = f"{kw}|{n}"
    cached = _cache_get(ck)
    if cached is not None:
        return {**cached, "cached": True}

    for name, fn in (("tavily", _tavily), ("bocha", _bocha), ("eastmoney", _eastmoney)):
        try:
            hits = fn(kw, n)
        except Exception as e:  # 外部接口任何异常都不该冒泡到 pipeline
            res = {"hits": [], "provider": name, "error": f"{type(e).__name__}: {e}"[:160]}
            continue
        hits = [h for h in hits if _relevant(h, kw)]
        if hits:
            res = {"hits": hits, "provider": name, "error": ""}
            _cache_put(ck, res)
            return res

    return {"hits": [], "provider": "", "error": "所有来源均无结果"}


# ---------------------------------------------------------------- 正文抓取
def fetch_text(url: str, limit: int = 1100) -> str:
    """抓正文。搜索引擎给的 content 常常只有一两百字摘要，
    对「引用到具体数字」不够用，所以前两条要回原页取全文。

    取不到就返回空串，调用方退回去用摘要——绝不因为一篇文章打不开就没结果。
    """
    html = _curl(url, timeout=8, referer="https://so.eastmoney.com/")
    if not html:
        return ""
    try:
        import lxml.html as LH
        doc = LH.fromstring(html)
        for bad in doc.xpath("//script|//style|//nav|//footer|//header"):
            bad.drop_tree()
        parts = [t.strip() for t in doc.xpath("//p//text()")]
        text = " ".join(p for p in parts if len(p) > 10)
        return re.sub(r"\s+", " ", text)[:limit]
    except Exception:
        return ""


# ---------------------------------------------------------------- 转成证据块
def label(c: dict) -> str:
    """证据出处的一行标签。报告和问答共用，保证前端/提示词口径一致。"""
    if c.get("kind") == "web":
        return f"网络来源·{c.get('media') or '网页'} · {c.get('date') or '日期不详'}"
    return f"《{c['doc_id']}》P{c['page']}"


def _recency(date: str) -> float:
    """越新的来源越靠前。产业数据的价值随天数掉得很快：
    三个月前的多晶硅报价，对「现在多少钱」这个问题的参考价值接近零。"""
    try:
        t = time.mktime(time.strptime(date, "%Y-%m-%d"))
    except (ValueError, TypeError):
        return 0.82
    days = max(0, (time.time() - t) / 86400)
    if days <= 7:
        return 1.20
    if days <= 30:
        return 1.10
    if days <= 90:
        return 1.00
    return 0.86


def as_chunks(hits: list[dict], max_n: int = 4, fetch_pages: int = 1,
              min_summary: int = 400) -> list[dict]:
    """搜索结果 → 与本地切片同构的 dict，这样 pipeline / 生成 / 前端
    不用为网页来源写第二套逻辑。差别只体现在 kind="web" 和 url/date 字段上。
    """
    # 先按发布日期倒序：接口按相关度返回，最新的常常排在第 3 条，
    # 而「本周什么价」问的是当下——旧闻进上下文会让答案慢半拍。
    hits = sorted(hits, key=lambda h: h.get("date") or "", reverse=True)
    out: list[dict] = []
    for i, h in enumerate(hits[:max_n]):
        body = h.get("content") or ""
        # 只在摘要短到不够用时才回原页抓全文。搜索接口给的 content 常常已经
        # 有三四百字、带着关键数字，为了再补两百字多付一次 HTTP（8 秒超时 ×2 条）
        # 完全不值——这是实测出来的：整条问答 65 秒里有 16 秒花在这里。
        if i < fetch_pages and h.get("url") and len(body) < min_summary:
            page = fetch_text(h["url"])
            if len(page) > len(body):
                body = page
        if len(body) < 20:
            continue
        text = f"{h.get('title', '')}（{h.get('date', '')}）\n{body}"
        out.append({
            "chunk_id": "web:" + hashlib.md5(h["url"].encode()).hexdigest()[:12],
            "doc_id": "网络来源",
            "page": 0,
            "section": f"{h.get('date') or ''} · {h.get('media') or ''}",
            "kind": "web",
            "text": text,
            "raw_text": text,
            "url": h.get("url", ""),
            "date": h.get("date", ""),
            "media": h.get("media", ""),
            "final": _recency(h.get("date", "")) - i * 0.04,
            "features": {},
        })
    return out


def retrieve(query: str, n: int = 6, max_chunks: int = 4) -> dict:
    """pipeline 调这一个函数就够。"""
    t0 = time.time()
    res = search(query, n=n)
    chunks = as_chunks(res["hits"], max_n=max_chunks)
    return {"chunks": chunks, "provider": res.get("provider", ""),
            "error": res.get("error", ""), "cached": res.get("cached", False),
            "elapsed_ms": int((time.time() - t0) * 1000)}


if __name__ == "__main__":
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "本周多晶硅价格"
    r = retrieve(q)
    print(f"provider={r['provider']} cached={r['cached']} "
          f"{r['elapsed_ms']}ms err={r['error']}")
    for c in r["chunks"]:
        print(f"\n--- {c['section']} {c['url']}\n{c['text'][:220]}")
