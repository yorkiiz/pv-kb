"""光伏产业知识图谱：产业链骨架 + 年报表格抽取 + 正文技术路线识别。

与原项目（影视）的 kg.py 并列，互不影响。三点差异：
1. **先建产业链骨架，再挂事实**。硅料→硅片→电池片→组件→逆变器→电站
   这条链是行业常识，手工硬编码 6 个节点 5 条边，成本几分钟，
   但它是回答「硅料涨价会传导到谁」「某公司在产业链哪个位置」的唯一依据。
   只靠年报抽边永远抽不出这条链——年报里没人写「硅片是电池片的上游」。
2. **产品节点必须挂到环节上**。年报的「分产品」表里写的是「单晶硅片」「光伏组件」，
   不映射到环节，就没法沿链做上下游推理。
3. **不用 LLM 抽关系**。7 份年报 × 数百个 chunk，4B 模型跑一遍要几小时，
   而表格里的「分产品/营收/毛利率」是结构化的，规则精度更高。

每条边都挂 source_chunk + doc_id + page，保证图谱事实能回到原文——
这是需求一（来源标注）在图谱侧的落点。
"""

from __future__ import annotations

import json
import pickle
import re
from collections import defaultdict
from pathlib import Path

import networkx as nx

# 公司清单唯一真源（从 corpus_manifest.json 读 39 家）。这里 import 后
# 在模块内可直接用，也顺带 re-export：既有代码里的
# `from src.index.kg_pv import CORE_COMPANIES` 全部不用改。
from src.companies import ALL_COMPANIES, CORE_COMPANIES, company_of

ROOT = Path(__file__).resolve().parents[2]
CHUNKS = ROOT / "data" / "chunks.jsonl"
GRAPH = ROOT / "data" / "kg.pkl"
GRAPH_JSON = ROOT / "data" / "kg.json"

# ---------------- 产业链骨架 ----------------
# 顺序即上下游关系。这是整个图谱的脊梁，手写而非抽取。
CHAIN = ["多晶硅料", "硅片", "电池片", "组件", "逆变器", "光伏电站"]

# 公司主营环节（用于实体链接和「这家公司在产业链什么位置」类问题）
MAIN_SEGMENT = {
    "大全能源": ["多晶硅料"],
    "通威股份": ["多晶硅料", "电池片"],
    "TCL中环": ["硅片"],
    "隆基绿能": ["硅片", "组件"],
    "晶澳科技": ["电池片", "组件"],
    "天合光能": ["组件", "光伏电站"],
    "阳光电源": ["逆变器"],
}

# 产品名 → 环节。年报「分产品」表里写的是产品名，必须归一才能挂上链。
PRODUCT_SEGMENT = [
    ("多晶硅", "多晶硅料"), ("硅料", "多晶硅料"),
    ("硅片", "硅片"), ("单晶硅", "硅片"),
    ("电池", "电池片"), ("组件", "组件"), ("模组", "组件"),
    ("逆变器", "逆变器"), ("储能", "逆变器"),
    ("电站", "光伏电站"), ("发电", "光伏电站"), ("EPC", "光伏电站"),
]

# 合并口径的产品名必须手工指定环节，不能靠上一张表的关键词顺序碰运气。
# 隆基叫「组件及电池」、通威叫「太阳能电池、组件及相关业务」，都是电池+组件合并披露；
# 天合压根不叫组件，叫「光伏产品」。按关键词顺序，"组件及电池" 会先命中"电池"
# 被判成电池片——问「谁的组件收入最高」时隆基直接消失，答案就错了。
# 这里统一归到「组件」（合并口径里组件是营收主体），并在答案里显式提示口径差异。
PRODUCT_SEGMENT_OVERRIDE = {
    "组件及电池": "组件",
    "太阳能电池、组件及相关业务": "组件",
    "光伏产品": "组件",
    "光伏组件": "组件",
    "硅片及硅棒": "硅片",
    "单晶硅棒": "硅片",
    "高纯晶硅、化工及相关业务": "多晶硅料",
    "光伏电力及相关业务": "光伏电站",
    "光伏电站运营": "光伏电站",
}

# 年报表格的计量单位不统一，这是跨公司比数字时最隐蔽的坑：
# 隆基/阳光/通威/晶澳/中环/天合的分产品表是「元」，大全能源是「万元」。
# 把 477,780.55（万元）当成 477,780.55 元，就比真实值小 10000 倍，
# 排行里大全会被排到最后一名。所以金额入图时必须归一化成元。
UNIT_RE = re.compile(r"单位[：:]\s*(亿元|万元|千元|元)")
UNIT_MUL = {"元": 1.0, "千元": 1e3, "万元": 1e4, "亿元": 1e8}

# 用户口语 → 环节。没有这张表，「硅料价格跌了传导到谁」会匹配不到「多晶硅料」，
# 整条产业链问答直接失效。这是本域最容易漏的一环。
SEG_ALIAS = {
    "多晶硅料": ["硅料", "多晶硅", "高纯晶硅", "多晶硅料"],
    "硅片": ["硅片", "单晶硅片", "晶硅片"],
    "电池片": ["电池片", "电池"],
    "组件": ["组件", "模组", "光伏组件"],
    "逆变器": ["逆变器", "储能"],
    "光伏电站": ["电站", "光伏电站", "EPC", "集中式", "分布式"],
}


def segments_in(query: str) -> list[str]:
    """从问句里识别产业链环节，含口语别名。返回标准环节名。"""
    hits: list[str] = []
    for seg, aliases in SEG_ALIAS.items():
        if any(a in query for a in aliases):
            hits.append(seg)
    return hits

# 技术路线。年报正文里高频出现，是区分公司技术押注的关键。
TECHS = ["TOPCon", "HJT", "BC", "钙钛矿", "PERC", "IBC", "异质结", "叠层"]
TECH_ALIAS = {"异质结": "HJT", "IBC": "BC", "叠层": "钙钛矿"}

COL_PRODUCT = ["分产品", "产品名称", "产品类别", "业务板块", "主营产品"]
COL_REVENUE = ["营业收入", "收入", "销售收入"]
COL_GROSS = ["毛利率"]
COL_PARTY = ["关联方", "关联交易方", "关联人"]
COL_AMOUNT = ["金额", "交易金额"]
COL_SUB = ["公司名称", "企业名称", "子公司名称", "被投资单位"]
COL_RATIO = ["持股比例", "直接持股", "间接持股"]

AMOUNT_RE = re.compile(r"([\d,]+(?:\.\d+)?)")
CAPACITY_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(GW|MW|万吨|万吨/年|吨)")


def node_id(kind: str, name: str) -> str:
    return f"{kind}:{name}"


def clean_cell(s: str) -> str:
    s = re.sub(r"</?sup>", "", s)
    s = s.replace("<br>", "").replace("\u3000", " ")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def despace(s: str) -> str:
    return re.sub(r"\s+", "", s)


def parse_md_table(text: str) -> tuple[list[str], list[list[str]]]:
    lines = [l for l in text.split("\n") if l.strip().startswith("|")]
    if len(lines) < 2:
        return [], []
    rows = []
    for l in lines:
        if re.fullmatch(r"\|[\s:|-]+\|", l.strip()):
            continue
        rows.append([clean_cell(c) for c in l.strip().strip("|").split("|")])
    if not rows:
        return [], []
    return rows[0], rows[1:]


def col(header: list[str], keys: list[str]) -> int | None:
    for i, h in enumerate(header):
        if any(k in h for k in keys):
            return i
    return None


def cell(row: list[str], i: int | None) -> str:
    if i is None or i >= len(row):
        return ""
    return row[i]


def doc_company(doc_id: str) -> str | None:
    """统一走 src.companies.company_of()，与两个向量后端的 company 字段
    保持同一判据。旧实现用 `for c in CORE_COMPANIES: if c in head`，
    只认 7 家且是包含匹配，和 vector_*.py 的前缀匹配两套口径。"""
    return company_of(doc_id) or None


BAD_PRODUCT = ("合计", "小计", "其他", "总计", "其中", "减：", "分部间", "抵销")
# 成本构成表里「分产品」也是行分隔符，后面跟的是成本项而不是产品。
# 这些词永远不是收入表里的产品名，加进来防一手误抽（见 extract_products 注释）。
COST_ITEMS = ("原材料", "直接材料", "直接人工", "制造费用", "燃料动力",
              "合同履约成本", "折旧", "能源动力", "外购", "运费", "运输费",
              "包装物", "辅助材料", "其他直接费用")
# 成本构成表的列名特征。用来把「分产品」分隔的成本表从收入表里剔除。
COST_HEAD = ("成本构成", "本期金额", "成本项目", "占总成本")
NAME_OK = re.compile(r"^[\u4e00-\u9fa5A-Za-z（(][\u4e00-\u9fa5A-Za-z0-9（）()·.,\-& ]{1,29}$")


def valid_name(s: str, need_corp: bool = True) -> bool:
    """过滤表格错位抽出来的垃圾名：'2,500.00'、'/'、'限公司'、'TCL科技集'。"""
    if not s or len(s) < 2 or len(s) > 30:
        return False
    if not NAME_OK.match(s):
        return False
    if s[0].isdigit() or s in ("/", "-", "—", "无", "不适用"):
        return False
    if s.startswith(("限公司", "有限公司", "股份有限")):
        return False
    if need_corp and not any(k in s for k in ("公司", "集团", "厂", "研究院", "大学")):
        return False
    return True


def norm_product(name: str) -> str:
    n = despace(clean_cell(name)).strip(":-—　 ")
    n = re.sub(r"^[（(]?\d+[）)、.]", "", n)
    return n[:24]


def segment_of(product: str) -> str | None:
    if product in PRODUCT_SEGMENT_OVERRIDE:
        return PRODUCT_SEGMENT_OVERRIDE[product]
    for kw, seg in PRODUCT_SEGMENT:
        if kw in product:
            return seg
    return None


# 「单位：万元」经常印在表格上一页、或者表头外的独立说明行里，
# 表格块自己身上往往没有。所以按 (doc_id, page) 建一张就近查询表。
_PAGE_UNITS: dict[tuple[str, int], str] | None = None


def _page_units() -> dict[tuple[str, int], str]:
    global _PAGE_UNITS
    if _PAGE_UNITS is None:
        _PAGE_UNITS = {}
        p = CHUNKS
        if p.exists():
            with p.open(encoding="utf-8") as f:
                for line in f:
                    c = json.loads(line)
                    m = UNIT_RE.search(c.get("text") or "")
                    if m:
                        # 同页多个标注时以先出现的为准（通常是表前的说明行）
                        _PAGE_UNITS.setdefault((c["doc_id"], c["page"]), m.group(1))
    return _PAGE_UNITS


def unit_of(doc_id: str, page: int, raw_text: str = "") -> str:
    m = UNIT_RE.search(raw_text or "")
    if m:
        return m.group(1)
    units = _page_units()
    for d in (0, -1, 1):
        u = units.get((doc_id, page + d))
        if u:
            return u
    return "元"


def to_yuan(amount: str, unit: str) -> float:
    """把表内数值换算成元。amount 是原文写法（带千分位）。"""
    try:
        v = float(str(amount).replace(",", "").strip())
    except (TypeError, ValueError):
        return 0.0
    return v * UNIT_MUL.get(unit, 1.0)


# ---------------- 表格抽取 ----------------
def pick_header(rows: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    """年报表格的第一行常常是「单位：元」或合并单元格残留，不是真表头。
    在前 3 行里选一个命中关键词最多的当表头。

    **同分时取非空单元格更多的行**。这一点很关键：PDF 抽出来的碎行
    「主营业 | 务分行业 | 情况营业收入比 | 营业成本比 | 毛利率比」
    和真表头「分行业 | 营业收入 | 营业成本 | 毛利率（%） | ...」
    关键词命中数完全一样（都是 2），只比关键词就会选中碎行，
    渲染出来列名糊成一团、列还错位（实测大全能源的分产品表就是这样）。
    真表头的列切分更细，非空单元格通常更多，用列数做 tie-break 就够。
    """
    KEYS = COL_PRODUCT + COL_REVENUE + COL_GROSS + COL_PARTY + COL_SUB + COL_RATIO

    def kw(r: list[str]) -> int:
        return sum(1 for c in r if any(k in c for k in KEYS))

    best, best_i, best_n = [], 0, -1
    for i in range(min(3, len(rows))):
        s = kw(rows[i])
        n = sum(1 for c in rows[i] if (c or "").strip())
        if s > kw(best) or (s == kw(best) and n > best_n):
            best, best_i, best_n = rows[i], i, n
    return best, rows[best_i + 1:]


REGION_WORDS = ("境内", "境外", "国内", "海外", "亚太", "欧洲", "美洲", "非洲",
                "中国", "亚洲", "北美洲", "南美洲", "大洋洲", "其他地区", "外销", "内销")
CATE_MARK = ("分产品", "分行业", "分地区", "分销售模式", "分客户", "分渠道")


def _has_rev(cells: list[str]) -> bool:
    return any(k in c for c in cells for k in COL_REVENUE)


def extract_products(raw_text: str) -> list[dict]:
    """年报的收入构成表不是标准三线表：一张 chunk 里拼了分行业/分产品/分地区三张表，
    「分产品」本身占一整行作为分隔符，不是列名。

    所以不能用「表头匹配」的方式抽，必须按行扫描 + 状态机：
    遇到「分产品」行切换模式，后续行归入产品，直到遇到下一个分类行。
    """
    lines = [l.strip() for l in raw_text.split("\n") if l.strip().startswith("|")]
    out: list[dict] = []
    mode = None
    i_r, i_g = 1, None

    def cells_of(s: str) -> list[str]:
        return [clean_cell(c) for c in s.strip().strip("|").split("|")]

    for idx, ln in enumerate(lines):
        cells = cells_of(ln)
        if not cells:
            continue
        if re.fullmatch(r"[\s:|-]*", "".join(cells)):
            continue
        first = cells[0]

        if first.startswith(CATE_MARK):
            if not first.startswith("分产品"):
                mode = first
            elif _has_rev(cells):
                # 「分产品」这一行本身就是表头（大全/通威/隆基）
                mode = "product"
                i_r = col(cells, COL_REVENUE) or 1
                i_g = col(cells, COL_GROSS)
            elif any(k in "".join(cells) for k in COST_HEAD):
                # 「分产品」后面跟的是成本构成项目/本期金额——这是成本表（天合 P47）
                mode = "cost"
            else:
                # 「分产品」行既没列名也不像成本表：往后看一行再定。
                # 晶澳/中环/阳光的分产品表完全没有列名行，标记行之后直接是数据行，
                # 列序固定为 产品名|金额|占比|上年金额|占比|同比，猜 i_r=1 是对的；
                # 但同样的位置在天合的成本表上，第 1 列是「本期金额」即成本。
                # 这两种结构肉眼几乎一样，只能靠后一行是否出现列名来区分。
                nxt = next((cells_of(x) for x in lines[idx + 1:idx + 3]
                            if x.strip().strip("|")), [])
                if _has_rev(nxt):
                    mode = "product"
                    i_r = col(nxt, COL_REVENUE) or 1
                    i_g = col(nxt, COL_GROSS)
                elif any(k in "".join(nxt) for k in COST_HEAD):
                    mode = "cost"
                else:
                    mode, i_r, i_g = "product", 1, None
            continue

        if mode != "product":
            continue
        name = norm_product(first)
        if not name or len(name) < 2 or any(b in name for b in BAD_PRODUCT):
            continue
        if any(w in name for w in COST_ITEMS):
            continue
        if any(w in name for w in REGION_WORDS):
            continue
        if not re.search(r"[\u4e00-\u9fa5]{2,}", name):
            continue
        rev = cell(cells, i_r)
        m = AMOUNT_RE.search(rev.replace("—", "").replace("-", ""))
        if not m:
            continue
        out.append({"product": name, "amount": m.group(1),
                    "gross": cell(cells, i_g) if i_g is not None else "",
                    "evidence": "|".join(cells)[:200]})
    return out


def table_relations(chunk: dict, company: str | None) -> list[dict]:
    header, rows = parse_md_table(chunk["raw_text"])
    if not header or not rows:
        return []
    header, rows = pick_header([header] + rows)
    if not header or not rows:
        return []
    h = "|".join(header)
    cid, doc, page = chunk["chunk_id"], chunk["doc_id"], chunk["page"]
    out: list[dict] = []

    def add(*, s_type, s, r, o_type, o, amount="", ratio="", evidence=""):
        unit = unit_of(doc, page, chunk.get("raw_text", "")) if amount else ""
        out.append(dict(s=node_id(s_type, s), s_type=s_type, r=r,
                        o=node_id(o_type, o), o_type=o_type,
                        amount=amount, ratio=ratio, evidence=evidence[:200],
                        unit=unit, amount_yuan=to_yuan(amount, unit) if amount else 0.0,
                        source_chunk=cid, doc_id=doc, page=page, by="table"))

    # 1) 主营业务分产品表：公司 → 产品（营收/毛利率）
    if company:
        for p in extract_products(chunk["raw_text"]):
            add(s_type="Company", s=company, r="REVENUE_FROM", o_type="Product",
                o=p["product"], amount=p["amount"], ratio=p["gross"],
                evidence=p["evidence"])
            seg = segment_of(p["product"])
            if seg:
                add(s_type="Product", s=p["product"], r="BELONGS_TO",
                    o_type="Segment", o=seg, evidence=p["evidence"][:120])

    # 2) 关联交易表
    if company and any(k in h for k in COL_PARTY) and any(k in h for k in COL_AMOUNT):
        i_p = col(header, COL_PARTY)
        i_a = col(header, COL_AMOUNT)
        for r in rows:
            party = despace(clean_cell(cell(r, i_p)))
            amt = clean_cell(cell(r, i_a))
            if not valid_name(party) or any(b in party for b in BAD_PRODUCT):
                continue
            m = AMOUNT_RE.search(amt.replace("—", "").replace("-", ""))
            if not m:
                continue
            add(s_type="Company", s=company, r="RELATED_TXN", o_type="Company",
                o=party, amount=m.group(1) + "万元",
                evidence="|".join(r)[:200])

    # 3) 子公司持股表
    if company and any(k in h for k in COL_RATIO) and any(k in h for k in COL_SUB):
        i_n = col(header, COL_SUB)
        i_r = col(header, COL_RATIO)
        for r in rows:
            nm = despace(clean_cell(cell(r, i_n)))
            rt = clean_cell(cell(r, i_r))
            m = re.search(r"(\d+(?:\.\d+)?)\s*%", rt)
            if not nm or not m or not valid_name(nm):
                continue
            if company in nm:
                continue
            add(s_type="Company", s=company, r="SUBSIDIARY", o_type="Company",
                o=nm, ratio=m.group(1) + "%", evidence="|".join(r)[:200])

    return out


# ---------------- 正文抽取 ----------------
def text_relations(chunk: dict, company: str | None) -> list[dict]:
    """正文只做两件低风险的事：技术路线共现、产能数字。

    不做「投资/合作」这类泛化关系——正文里的叙述性关系噪声太大，
    这是原项目 kg.py 已经验证过的结论，直接沿用。
    """
    if not company:
        return []
    out: list[dict] = []
    text = chunk["raw_text"]
    cid, doc, page = chunk["chunk_id"], chunk["doc_id"], chunk["page"]

    for t in TECHS:
        canon = TECH_ALIAS.get(t, t)
        if t in text or canon in text:
            hit = t if t in text else canon
            for sent in re.split(r"[。；\n]", text):
                if t in sent or canon in sent:
                    out.append(dict(
                        s=node_id("Company", company), s_type="Company",
                        r="USES_TECH", o=node_id("Tech", canon), o_type="Tech",
                        amount="", ratio="", evidence=sent[:200],
                        source_chunk=cid, doc_id=doc, page=page, by="text"))
                    break

    for sent in re.split(r"[。；\n]", text):
        if "产能" not in sent and "出货" not in sent:
            continue
        m = CAPACITY_RE.search(sent)
        if m:
            seg = None
            for kw, s in PRODUCT_SEGMENT:
                if kw in sent:
                    seg = s
                    break
            if seg:
                out.append(dict(
                    s=node_id("Company", company), s_type="Company",
                    r="HAS_CAPACITY", o=node_id("Segment", seg), o_type="Segment",
                    amount=m.group(1) + m.group(2), ratio="", evidence=sent[:200],
                    source_chunk=cid, doc_id=doc, page=page, by="text"))
    return out


def extract_mentions(chunk: dict) -> list[tuple[str, str]]:
    text, doc = chunk["raw_text"], chunk["doc_id"]
    found: list[tuple[str, str]] = []
    # 39 家全覆盖：漏掉的公司不会产生 Company 提及，图谱里就查不到它。
    for c in ALL_COMPANIES:
        if c in doc or c in text:
            found.append(("Company", c))
    for seg in CHAIN:
        if seg in text:
            found.append(("Segment", seg))
    seen, out = set(), []
    for k, n in found:
        if (k, n) not in seen and n:
            seen.add((k, n))
            out.append((k, n))
    return out


# ---------------- 构图 ----------------
def build() -> nx.MultiDiGraph:
    chunks = [json.loads(l) for l in CHUNKS.open(encoding="utf-8")]
    g = nx.MultiDiGraph()

    # 产业链骨架：这 6 个节点先建，保证任何查询都能找到链的位置
    for seg in CHAIN:
        g.add_node(node_id("Segment", seg), name=seg, type="Segment",
                   layer=CHAIN.index(seg))
    for a, b in zip(CHAIN, CHAIN[1:]):
        g.add_edge(node_id("Segment", a), node_id("Segment", b),
                   relation="UPSTREAM_OF", source_chunk="", doc_id="行业常识",
                   page=0, amount="", ratio="", evidence=f"{a}是{b}的上游")

    # 39 家全部建节点。MAIN_SEGMENT 只标了 7 家的主营环节，其余 32 家
    # 暂时没有 BELONGS_TO 边 —— 不编造行业知识，下面的剪枝对 Company
    # 放行即可（否则这 32 个节点会被当成孤立节点直接删掉）。
    for c in ALL_COMPANIES:
        g.add_node(node_id("Company", c), name=c, type="Company")
        for seg in MAIN_SEGMENT.get(c, []):
            g.add_edge(node_id("Company", c), node_id("Segment", seg),
                       relation="BELONGS_TO", source_chunk="", doc_id="行业常识",
                       page=0, amount="", ratio="", evidence=f"{c}主营{seg}")
    for t in set(TECH_ALIAS.get(x, x) for x in TECHS):
        g.add_node(node_id("Tech", t), name=t, type="Tech")

    stats: dict[str, int] = defaultdict(int)
    # 同一对公司-技术会出现在几十个 chunk 里（年报反复提同一条路线），
    # 直接 add_edge 会在 MultiDiGraph 里堆成几十条平行边，子图扩展时
    # 同一事实被重复喂给模型。按 (s,o) 聚合成一条，出现次数记为 weight——
    # 提得越多说明这家公司在该路线上投入越深，这个频次本身就是信号。
    tech_edges: dict[tuple[str, str], dict] = {}

    for ch in chunks:
        comp = doc_company(ch["doc_id"])
        rels = []
        if ch.get("kind") == "table":
            rels += table_relations(ch, comp)
        rels += text_relations(ch, comp)
        for r in rels:
            if r["r"] == "USES_TECH":
                key = (r["s"], r["o"])
                if key in tech_edges:
                    tech_edges[key]["weight"] += 1
                    continue
                tech_edges[key] = dict(r, weight=1)
                continue
            for kind, nm in ((r["s_type"], r["s"].split(":", 1)[1]),
                             (r["o_type"], r["o"].split(":", 1)[1])):
                nid = node_id(kind, nm)
                if not g.has_node(nid):
                    g.add_node(nid, name=nm, type=kind)
            g.add_edge(r["s"], r["o"], relation=r["r"], source_chunk=r["source_chunk"],
                       doc_id=r["doc_id"], page=r["page"], amount=r["amount"],
                       unit=r.get("unit", ""), amount_yuan=r.get("amount_yuan", 0.0),
                       ratio=r["ratio"], evidence=r["evidence"], by=r["by"])
            stats[r["r"]] += 1

    for r in tech_edges.values():
        g.add_edge(r["s"], r["o"], relation="USES_TECH",
                   source_chunk=r["source_chunk"], doc_id=r["doc_id"],
                   page=r["page"], amount="", ratio="",
                   evidence=r["evidence"], by="text", weight=r["weight"])
        stats["USES_TECH"] += 1

    # 剪掉没有任何边的实体节点，否则子图扩展会被噪声污染。
    # 例外：Company 节点必须保留。39 家里只有 7 家标了 MAIN_SEGMENT，
    # 其余 32 家若还没从正文抽到关系就会是孤立点；删掉它们等于
    # 让 graph_rag.link() 永远链不上这 32 家，扩库就白扩了。
    iso = [n for n in g.nodes
           if g.degree(n) == 0
           and g.nodes[n].get("type") != "Company"]
    g.remove_nodes_from(iso)

    with GRAPH.open("wb") as f:
        pickle.dump(g, f)
    json.dump({"nodes": [{"id": n, **d} for n, d in g.nodes(data=True)],
               "edges": [{"s": u, "t": v, **d} for u, v, d in g.edges(data=True)]},
              GRAPH_JSON.open("w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return g


_CACHE: dict = {"key": None, "graph": None}


def load() -> nx.MultiDiGraph:
    """带缓存的加载（单次反序列化约 0.6 秒，每轮问答都会走到图检索）。

    缓存键含 mtime/size，重建图谱后无需重启服务即可生效——
    这台机器上重建图谱很频繁（每次改抽取规则都要跑一次），
    没有这个的话会出现「改了代码、重建了、问答还是旧结果」的误判。
    """
    st = GRAPH.stat()
    key = (st.st_mtime_ns, st.st_size)
    if _CACHE["key"] == key and _CACHE["graph"] is not None:
        return _CACHE["graph"]
    with GRAPH.open("rb") as f:
        g = pickle.load(f)
    _CACHE["key"], _CACHE["graph"] = key, g
    return g


def stats(g: nx.MultiDiGraph) -> dict:
    by_type: dict[str, int] = defaultdict(int)
    for _, d in g.nodes(data=True):
        by_type[d.get("type", "?")] += 1
    by_rel: dict[str, int] = defaultdict(int)
    for _, _, d in g.edges(data=True):
        by_rel[d.get("relation", "?")] += 1
    return {"nodes_by_type": dict(by_type), "edges_by_relation": dict(by_rel)}


if __name__ == "__main__":
    g = build()
    print(f"节点 {g.number_of_nodes()} / 边 {g.number_of_edges()}")
    s = stats(g)
    print("节点类型:", s["nodes_by_type"])
    print("关系类型:", s["edges_by_relation"])
    for c in ALL_COMPANIES:
        n = node_id("Company", c)
        if g.has_node(n):
            prods = [v.split(":", 1)[1] for _, v, d in g.out_edges(n, data=True)
                     if d["relation"] == "REVENUE_FROM"]
            techs = [v.split(":", 1)[1] for _, v, d in g.out_edges(n, data=True)
                     if d["relation"] == "USES_TECH"]
            print(f"  {c}: 产品 {len(prods)} 个{prods[:5]} 技术{techs}")
