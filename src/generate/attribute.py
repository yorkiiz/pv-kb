"""句子级证据归因：模型没标引用时，用内容重合度补一条可验证的来源。

【为什么需要这一层】
实测 7B 模型的行为：无论 prompt 怎么要求「每句末尾标引用」，它倾向于把
[3][4][5][6] 全部堆在最后一句。结果整段话只有末尾可溯源，读者无法判断
「这句话」出自哪里——那就只是装饰，不是溯源。

【这一层解决什么】
对没有模型自标引用的句子，计算它与每个证据块的词覆盖率，取最高者作为
「系统推断来源」，并在前端用虚线角标区分。三个原则：

1. **必须区分「模型自标」和「系统推断」**。前者是模型声称的依据，
   后者是事后算出来的相似度，可信度不同，视觉上不能混为一谈。
2. **只补不漏**：模型标了就不覆盖。模型的自标即使错，也比相似度更贴近语义。
3. **覆盖率而非 Jaccard**：证据块通常 500 字、句子 30 字，
   Jaccard 会被长文本稀释到接近 0，用「句子词有多少比例出现在块里」才有区分度。

这一层不需要 GPU、不需要额外模型调用，纯 CPU 几十毫秒。
"""

from __future__ import annotations

import re
from collections import OrderedDict

from src.index.text_utils import tokenize

SENT_SPLIT = re.compile(r"(?<=[。；！？\n])")


def split_citations(text: str) -> list[dict]:
    """把答案切成句，每句带上它引用的编号。

    这是 HTML 角标的落点：前端拿到 [{text, cites}] 后，在每句末尾渲染一组
    角标，每个角标知道自己该指回哪条证据。不切到句级的话，角标只能挂在
    整段末尾，读者无法判断「这句话」到底出自哪里——那就只是装饰，不是溯源。
    """
    out: list[dict] = []
    LEAD = re.compile(r"^((?:\[(?:\d+|G)\])+)\s*(.*)$", re.S)
    for raw in SENT_SPLIT.split(text):
        s = raw.strip()
        if not s:
            continue
        # 模型把引用堆在句号后面时，切分会让角标落到**下一句开头**
        # （"…增长。[1][2] 毛利下滑。[3]"）。开头的这一串属于上一句，
        # 挂回去，否则整段只有最后一句能被溯源——那还是装饰，不是溯源。
        m = LEAD.match(s)
        if m and out:
            lead = [int(x) for x in re.findall(r"\[(\d+)\]", m.group(1))]
            out[-1]["cites"] = list(dict.fromkeys(out[-1]["cites"] + lead))
            out[-1]["graph"] = bool(out[-1].get("graph") or "[G]" in m.group(1))
            s = m.group(2).strip()
            if not s:
                continue
        cites = [int(x) for x in re.findall(r"\[(\d+)\]", s)]
        clean = re.sub(r"\[(\d+|G)\]", "", s).strip()
        graph = "[G]" in s
        if not clean:
            # 纯角标片段：模型常把引用写在句号**后面**（"…80,314,069,269.50元。[2]"），
            # 按句号切完 "[2]" 成了独立一段，文字为空。早先这里直接丢弃，
            # 于是引用静默消失，前端只剩下系统推断的虚线角标——
            # 用户看到的是"≈1"，而模型其实标了 [2]。标了什么都得留痕。
            if out and (cites or graph):
                out[-1]["cites"] = list(dict.fromkeys(out[-1]["cites"] + cites))
                out[-1]["graph"] = bool(out[-1].get("graph") or graph)
            continue
        out.append({"text": clean, "cites": cites, "graph": graph})
    return out


_COMPANY_CORPUS: OrderedDict[str, str] = OrderedDict()
_COMPANY_CORPUS_KEY: tuple | None = None
_COMPANY_CAP = 6          # 校验一次只看句子命中的一两家公司，6 家足够


def _corpus_sync() -> None:
    """库重建后丢弃所有按公司拼的语料，否则会拿旧内容判新答案。"""
    global _COMPANY_CORPUS_KEY
    from src.index import store as db
    gen = db.generation()
    if gen != _COMPANY_CORPUS_KEY:
        _COMPANY_CORPUS.clear()
        _COMPANY_CORPUS_KEY = gen


def company_corpus(company: str) -> str:
    """按公司名按需拼全文（SQL 侧过滤），LRU 只留最近 6 家。

    旧实现把 39 家正文全拼进内存（实测 40.6 MB），但一次校验只看
    句子命中的那一两家——其余几十家纯属白驻留。现在派生数据仍必须
    覆盖该公司**全部**切片（不能只看证据池），只是加载范围缩到一家。
    """
    _corpus_sync()
    hit = _COMPANY_CORPUS.get(company)
    if hit is not None:
        _COMPANY_CORPUS.move_to_end(company)
        return hit
    from src.index import store as db
    text = "\n".join(c.get("raw_text") or c.get("text") or ""
                     for c in db.iter_chunks(company))
    _COMPANY_CORPUS[company] = text
    while len(_COMPANY_CORPUS) > _COMPANY_CAP:
        _COMPANY_CORPUS.popitem(last=False)
    return text


def doc_corpus() -> dict[str, str]:
    """兼容入口：只有显式要全量时才调用，结果不缓存、不常驻。

    热路径（check_company_attribution）已改成 company_corpus() 按需取，
    不要在问答链路里再调这个函数。
    """
    from src.index import store as db
    buf: dict[str, list[str]] = {}
    for c in db.iter_chunks():
        buf.setdefault(c["doc_id"], []).append(
            c.get("raw_text") or c.get("text") or "")
    return {k: "\n".join(v) for k, v in buf.items()}


def _converted_match(v: float, own_nums: list[float]) -> bool:
    """答案里的数字是不是原文数字的单位换算形式。

    原文 59,920,375,950.77 元，答案写 599.20 亿元 —— 这是正确的换算，
    但字符串在原文里查不到，纯子串比对会把它当成"查无此数"误报成张冠李戴。
    实测就踩了这个：问组件收入排行，隆基 599.20 亿元被标红。
    所以除了子串匹配，还要往下比一层：原文数字除以 1e8 / 1e4 后是否等于答案数字。
    """
    if v <= 0:
        return False
    tol = max(0.02 * v, 0.02)
    for d in own_nums:
        for scale in (1e8, 1e4, 1e12):
            if abs(d / scale - v) <= tol:
                return True
    return False


_OWN_NUMS: dict[str, list[float]] = {}
_OWN_NUMS_KEY: tuple | None = None


def _tofloat(x: str) -> float:
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return 0.0


def check_company_attribution(sentences: list[dict],
                              docs: list[tuple[str, str]] | None = None,
                              web_texts: list[str] | None = None) -> list[dict]:
    """校验「公司名」与「数字」是否来自同一份证据。

    【为什么必须单独做这一层】
    实测 7B 模型会把隆基的营业收入写成大全能源的营业收入——两个数字都在
    证据池里，模型只是绑错了主体。这种错误比编造数字更隐蔽：
    数字本身真实存在、能通过"数字是否在上下文里"的校验，
    但结论完全错误，而且读者很难一眼看出来。

    判据很朴素：句子只提到一家公司时，句中的金额级数字必须出现在
    这家公司自己的文档里。跨公司对比句（提到两家以上）跳过，
    因为数字归属本身就复杂，硬判会误伤。

    命中后在句子上打 mismatch 标记，前端用红色下划线标出，
    而不是悄悄改数字——使用者需要知道哪句话不可信。

    `web_texts` 是本次证据池里的网页正文。网页给的是**市场口径**数字
    （「多晶硅致密料 34,080 元/吨」），它本来就不出现在任何一家公司的年报里。
    不把网页正文也算进「合法出处」，这类句子会被全部标红；
    一整屏红色等于把校验机制废掉——误报比漏报更伤可信度。
    """
    global _OWN_NUMS, _OWN_NUMS_KEY
    from src.companies import ALL_COMPANIES
    from src.index import store as db

    gen = db.generation()
    if gen != _OWN_NUMS_KEY:            # 重建库后旧数字表必须作废
        _OWN_NUMS.clear()
        _OWN_NUMS_KEY = gen

    # 不再预拼 39 家全文：一次问答一般只命中一两家公司，
    # 按公司名在下面按需取即可（另有 6 家 LRU 挡重复查询）。
    if docs is None:
        docs = []
    web = re.sub(r"\s+", "", " ".join(web_texts or ()))

    for s in sentences:
        # 39 家全覆盖：旧名单只认 7 家，其余公司的句子 hit 为空会
        # 直接跳过校验，张冠李戴的数字不会被标红。
        hit = [c for c in ALL_COMPANIES if c in s.get("text", "")]
        if len(hit) != 1:
            continue
        comp = hit[0]
        nums = [n for n in re.findall(r"\d[\d,\.]*", s["text"])
                if len(n.strip(".,")) >= 6]
        if not nums:
            continue
        own = ("".join(t for d, t in docs if comp in (d or ""))
               if docs else company_corpus(comp))
        # PDF 解析出来的长数字常被换行切断（"83,775,934,838.\n98"），
        # 直接子串匹配会判成"查无此数"，把正确引用误报成错配。
        # 两边都去掉空白再比。
        own = re.sub(r"\s+", "", own)
        if not own:
            continue
        if comp not in _OWN_NUMS:
            vals: list[float] = []
            # 原文去空白后相邻数字会粘成一串（"180000.00 855,399.46 3,072.65"
            # 变成 "180000.00855399.4630726.54"），直接 float() 会抛异常，
            # 所以逐个试，转不动的丢弃。
            for x in re.findall(r"\d[\d,\.]{5,}", own):
                try:
                    vals.append(float(x.rstrip(".,").replace(",", "")))
                except ValueError:
                    continue
            _OWN_NUMS[comp] = vals
        bad = [n for n in nums
               if re.sub(r"\s+", "", n) not in own
               and not _converted_match(_tofloat(n), _OWN_NUMS[comp])
               and re.sub(r"\s+", "", n) not in web]
        if bad:
            s["mismatch"] = {"company": comp, "numbers": bad[:3]}
    return sentences


def check_citation_support(sentences: list[dict], chunks: list[str],
                           ids: list[int] | None = None) -> list[dict]:
    """校验「模型标的编号」里到底有没有这句话的数字，标错就按证据改正。

    【为什么必须做，以及它推翻了哪条旧结论】
    原设计有一条原则：「模型自标即使错，也比相似度更贴近语义，所以只补不漏」。
    实测这条是错的。问「天合光能2024年营业收入」，模型答对了
    80,314,069,269.50 元，却标了 [2]——P9 的「主要财务指标」表（EPS/ROE），
    而数字真正出自 P8 的「主要会计数据」表。两张表同属第「六」节、在上下文里
    相邻，模型错了一位。用户照着 P9 去翻原文，翻不到，于是开始怀疑整套溯源。

    这类错误比编造数字更伤：数字真、页码假、校验全绿（数字确实在上下文里，
    所以 unsupported_numbers 为空，grounded=True）。**看起来最可信的时候最危险。**

    判据是确定性的：句中的金额级数字（>=6 位）必须出现在被引用的那块证据里。
    不在，就去其他证据里找；找到唯一覆盖全部数字的那块，改标过去。
    只做全覆盖才改——覆盖一半的块不能替，否则等于用一个新错换旧错。

    修正不是静默的：写进 cited_fix，前端角标换成琥珀色并标出原编号，
    使用者能看到「系统改过」。悄悄改数字归属是另一种不诚实。
    """
    ids = ids or list(range(1, len(chunks) + 1))
    norm = {i: re.sub(r"\s+", "", t or "") for i, t in zip(ids, chunks)}
    vals: dict[int, list[float]] = {}
    for i, t in zip(ids, chunks):
        out = []
        for x in re.findall(r"\d[\d,\.]{5,}", norm[i]):
            try:
                out.append(float(x.rstrip(".,").replace(",", "")))
            except ValueError:
                continue
        vals[i] = out

    def covers(i: int, nums: list[str]) -> int:
        s = norm.get(i, "")
        if not s:
            return 0
        n = 0
        for x in nums:
            if x in s or _converted_match(_tofloat(x), vals.get(i, [])):
                n += 1
        return n

    for s in sentences:
        nums = [x for x in re.findall(r"\d[\d,\.]{5,}", s.get("text", ""))
                if len(x.rstrip(".,")) >= 6]
        if not nums:
            continue
        cited = list(s.get("cites") or [])
        if not cited and s.get("inferred"):
            cited = [s["inferred"]]
        if not cited:
            continue
        # 这条句子的数字，有没有落在它引用的证据里
        if any(covers(i, nums) == len(nums) for i in cited):
            continue
        best, best_cov = None, 0
        for i in ids:
            if i in cited:
                continue
            c = covers(i, nums)
            if c > best_cov:
                best, best_cov = i, c
        if best is None or best_cov < len(nums):
            # 没有任何一块能完整覆盖：不猜，只标记，交给人工看
            s["cite_weak"] = {"cited": cited, "numbers": nums[:3]}
            continue
        s["cited_fix"] = {"from": cited, "to": best}
        s["cites"] = [best]
        s.pop("inferred", None)
    return sentences


def attribute(sentences: list[dict], texts: list[str],
              ids: list[int] | None = None,
              threshold: float = 0.22) -> list[dict]:
    """给没有 cites 的句子补 inferred 字段（证据编号）。原地修改并返回。"""
    ids = ids or list(range(1, len(texts) + 1))
    corpus: list[tuple[int, set[str]]] = []
    for i, t in zip(ids, texts):
        toks = set(tokenize(t or ""))
        if toks:
            corpus.append((i, toks))
    if not corpus:
        return sentences

    for s in sentences:
        if s.get("cites") or s.get("graph"):
            continue
        words = set(tokenize(s.get("text", "")))
        if len(words) < 3:
            continue
        best, best_score = None, 0.0
        for idx, cw in corpus:
            cov = len(words & cw) / len(words)
            if cov > best_score:
                best, best_score = idx, cov
        if best is not None and best_score >= threshold:
            s["inferred"] = best
            s["score"] = round(best_score, 2)
    return sentences


if __name__ == "__main__":
    sents = [{"text": "隆基绿能2025年硅片业务收入下降", "cites": []},
             {"text": "今天天气不错", "cites": []}]
    docs = ["隆基绿能硅片及硅棒业务营业收入同比下降，毛利率承压。",
            "通威股份多晶硅料产能扩张。"]
    for s in attribute(sents, docs):
        print(s)
