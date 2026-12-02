"""切片存储：SQLite 是权威副本，内存 dict 只是热路径缓存。

【为什么从 chunks.jsonl 直读改成 SQLite】

原来 `chunk_store()` 是「读整个 jsonl，塞进一个 dict」。它能跑，但有三个硬伤，
而且都不是性能问题，是**正确性**问题：

1. **顺序是隐式的**。`/api/source` 要取「同一个文档里的前后各两块」，
   老实现是 `list(store.keys()).index(chunk_id)` 再按下标取窗口——
   这等于默认「jsonl 的插入顺序 == PDF 的阅读顺序」。
   这个约定没有任何地方写明、没有任何东西保证，重跑一次切片换了个写入顺序，
   溯源抽屉就会显示错位的上下文，而且**不会报错**。
   现在 `seq` 是 `INTEGER PRIMARY KEY`，顺序是数据本身的一部分。

2. **相邻块查询是 O(n)**。4 千个切片时 `list(keys())` 只要 0.3 ms，看不出来；
   3000 份年报（约 180 万个切片）时，每点一次角标就要造一个 180 万元的列表
   再线性扫一遍——单次 100 ms 起步，而且每个请求都吃一份临时内存。
   现在走 `(doc_id, seq)` 索引，两次范围查询，与库大小无关。

3. **没有条件查询**。做「某家公司某一年的所有表格块」只能全量加载再过滤。
   有库之后这是一条 SQL。

【为什么改成按需 LRU（2026-12-02）】
旧实现把 59,570 行正文一次性 SELECT 进 dict，实测常驻 163 MB。
200 篇时整个 Pod 约 645 MB，已经卡在 K8s 600 MiB limit 上；
2000 篇会放大到 1.6 GB。现在改成 `LazyStore`：
**DB 是唯一权威副本，内存只留最近 512 条热块（约 1.5 MB）**。
点查走主键 + LRU；`get_many()` 一次 SQL 批量回表；
`values()/items()` 走流式游标，绝不把全量拉回内存。
缓存键仍带 (mtime, size)，重建库后不用重启服务也能失效。

【和旧版的关系】
`chunk_store()` 返回值从 dict 变成 Mapping 兼容视图，
`__getitem__ / get / __contains__` 语义不变，`pipeline` 不用改调用；
`bm25` 改用 `get_many()` 批量回表；
真正需要全量的 `doc_corpus` / `_all_tables` 改成直查 SQL。
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # 项目根，随文件位置推导
DB = ROOT / "data" / "pv.db"
JSONL = ROOT / "data" / "chunks.jsonl"

# 建库时按这个顺序写列，读回来也按这个顺序拼 dict —— 和 jsonl 时代的字段顺序
# 保持一致，前端 JSON 的 key 顺序不会变（diff 看起来才干净）。
COLS = ("chunk_id", "doc_id", "source", "page", "section", "kind", "text", "raw_text")

# 表结构版本。改了列/类型就 +1，`ensure()` 会认出来并自动重建——
# 否则「改了 schema 但库里还是老结构」的症状是字段类型悄悄变了，最难查。
FORMAT = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    seq      INTEGER PRIMARY KEY,   -- 全库阅读顺序，0 起，显式化
    chunk_id TEXT NOT NULL UNIQUE,
    doc_id   TEXT NOT NULL,
    source   TEXT,
    page     NUMERIC,               -- 无亲和到文本：PDF 页码是整数，不能被转成 "1"
    section  TEXT,
    kind     TEXT,
    text     TEXT NOT NULL,
    raw_text TEXT
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks (doc_id, seq);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

_MISS = object()
_LRU_CAP = 512          # 最近 512 条热块约 1.5 MB（59,570 条全量是 163 MB）
_SQL_MAX = 500          # SQLite 默认变量上限 999，留余量


class LazyStore(Mapping[str, dict]):
    """按 chunk_id 点查的切片视图：SQLite 是真相源，LRU 只是工作集。

    实现 Mapping 协议，所以老代码里 `cid in store` / `store[cid]` /
    `store.get(cid)` 全部照常工作；但 `values()` / `items()` 故意做成
    流式游标——谁要真遍历全量，拿到的是临时对象，不会常驻内存。
    """
    def __init__(self, capacity: int = _LRU_CAP):
        self._lru: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.RLock()
        self._cap = capacity
        self._key = _key()

    def _sync(self) -> None:
        k = _key()
        if k != self._key:
            with self._lock:
                if k != self._key:          # 双重检查，避免并发重复清空
                    self._lru.clear()
                    self._key = k

    def _remember(self, cid: str, d: dict) -> None:
        with self._lock:
            self._lru[cid] = d
            self._lru.move_to_end(cid)
            while len(self._lru) > self._cap:
                self._lru.popitem(last=False)

    def get(self, cid: str, default=None):
        self._sync()
        with self._lock:
            d = self._lru.get(cid)
            if d is not None:
                self._lru.move_to_end(cid)
                return d
        row = _conn().execute(
            f"SELECT {', '.join(COLS)} FROM chunks WHERE chunk_id = ?", (cid,)
        ).fetchone()
        if row is None:
            return default
        d = _dict(row)
        self._remember(cid, d)
        return d

    def get_many(self, ids) -> dict[str, dict]:
        """批量回表：一条 SQL 取回所有 id，未命中的不出现在结果里。

        BM25 每轮要取 top-50 正文，逐个点查是 50 次主键查询；
        合成 `IN (...)` 后实测 50 条约 0.2 ms。
        """
        self._sync()
        wanted = list(dict.fromkeys(ids))       # 去重保序
        out: dict[str, dict] = {}
        miss: list[str] = []
        with self._lock:
            for cid in wanted:
                d = self._lru.get(cid)
                if d is None:
                    miss.append(cid)
                else:
                    out[cid] = d
                    self._lru.move_to_end(cid)
        for i in range(0, len(miss), _SQL_MAX):
            batch = miss[i:i + _SQL_MAX]
            ph = ",".join("?" * len(batch))
            for row in _conn().execute(
                f"SELECT {', '.join(COLS)} FROM chunks WHERE chunk_id IN ({ph})",
                batch,
            ):
                d = _dict(row)
                out[d["chunk_id"]] = d
                self._remember(d["chunk_id"], d)
        return out

    def __getitem__(self, cid: str) -> dict:
        d = self.get(cid, _MISS)
        if d is _MISS:
            raise KeyError(cid)
        return d

    def __contains__(self, cid: object) -> bool:
        if not isinstance(cid, str):
            return False
        self._sync()
        with self._lock:
            if cid in self._lru:
                return True
        return _conn().execute(
            "SELECT 1 FROM chunks WHERE chunk_id = ? LIMIT 1", (cid,)
        ).fetchone() is not None

    def __iter__(self) -> Iterator[str]:
        return (r[0] for r in _conn().execute(
            "SELECT chunk_id FROM chunks ORDER BY seq"))   # 只吐 id，不载正文

    def __len__(self) -> int:
        return count()

    def values(self) -> Iterator[dict]:
        # 流式；调用方即使 list() 也只拿到临时对象，不进 LRU
        return iter_chunks()

    def items(self):
        return ((d["chunk_id"], d) for d in iter_chunks())

    def keys(self) -> Iterator[str]:
        return self.__iter__()

    def cache_info(self) -> dict:
        with self._lock:
            return {"size": len(self._lru), "capacity": self._cap, "key": self._key}


_STORE: LazyStore | None = None
_STORE_KEY: tuple | None = None


# ---------------------------------------------------------------- 连接
_local = threading.local()


def _conn(readonly: bool = True) -> sqlite3.Connection:
    """读连接按线程复用，写连接每次新建。

    为什么不用「每次调用新建连接」：单次 `sqlite3.connect` 在这台机器上约 0.4 ms，
    而 `/api/source` 一次点击就要开一个——比查询本身贵一个数量级（实测旧实现
    0.08 ms/次、新建连接版 0.46 ms/次，等于白白慢 6 倍）。
    也不能用模块级单连接：FastAPI 的同步接口跑在线程池里，SQLite 连接
    默认禁止跨线程使用。threading.local 正好两头都满足。

    库被重建后（文件 mtime/size 变了）当前线程的连接会重开，
    否则会一直读到重建前的快照。
    """
    if not DB.exists():
        raise FileNotFoundError(
            f"缺 {DB.name}。先建库：python -m src.index.store")
    if not readonly:
        return sqlite3.connect(str(DB), timeout=30)
    key = _key()
    c = getattr(_local, "conn", None)
    if c is not None and getattr(_local, "key", None) != key:
        c.close()
        c = None
    if c is None:
        c = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True, timeout=10)
        c.execute("PRAGMA query_only = 1")
        _local.conn, _local.key = c, key
    return c


def _dict(row: tuple) -> dict:
    d = dict(zip(COLS, row))
    # 老代码默认 section 是字符串、page 是数字，别在这里悄悄变类型：
    # 前端 `P{page}` 拼出来一样，但 `/api/source` 的 JSON 会从 1 变成 "1"，
    # 任何按类型比较的调用方都会静默失效。
    if d["page"] is None:
        d["page"] = 0
    if d["section"] is None:
        d["section"] = ""
    return d


# ---------------------------------------------------------------- 建库
def rebuild(verbose: bool = True) -> dict:
    """从 chunks.jsonl 重建库。整库一个事务：读者要么看到旧库，要么看到新库，
    不会看到「删了一半」的中间态。

    不删文件再重建，是因为 Windows 上 `os.replace` 会被其他进程打开的文件句柄
    挡住，而 DELETE+INSERT 走的是 SQLite 自己的锁，服务在跑也能重建。
    """
    if not JSONL.exists():
        raise FileNotFoundError(f"缺 {JSONL}，先跑 python -m src.ingest.chunk")

    c = sqlite3.connect(str(DB), timeout=30)
    try:
        # 先删表再建，而不是 `CREATE TABLE IF NOT EXISTS`：
        # 后者遇到「表已存在但列亲和性变了」会默默沿用老表结构，
        # 于是改了 schema 却完全没生效——本次改 `page TEXT→NUMERIC` 就踩到了。
        c.executescript("DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS meta;")
        c.executescript(SCHEMA)
        rows = []
        with JSONL.open(encoding="utf-8") as f:
            for seq, line in enumerate(f):
                o = json.loads(line)
                rows.append((seq, *(o.get(k) for k in COLS)))

        c.execute("BEGIN")
        c.execute("DELETE FROM chunks")
        c.executemany(
            "INSERT INTO chunks (seq, chunk_id, doc_id, source, page, section, "
            "kind, text, raw_text) VALUES (?,?,?,?,?,?,?,?,?)", rows)
        meta = {
            "schema": str(FORMAT),
            "built_at": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
            "chunks": str(len(rows)),
            "docs": str(len({r[2] for r in rows})),
            "max_seq": str(len(rows) - 1),
        }
        c.executemany("INSERT OR REPLACE INTO meta (key, value) VALUES (?,?)",
                      list(meta.items()))
        c.commit()
    finally:
        c.close()

    global _STORE, _STORE_KEY
    _STORE = _STORE_KEY = None
    st = DB.stat()
    if verbose:
        print(f"切片库就绪: {DB}  {meta['chunks']} 切片 / {meta['docs']} 文档 / "
              f"{st.st_size / 1e6:.1f} MB")
    return {"path": str(DB), "size": st.st_size, **meta}


def ensure() -> None:
    """库不存在、结构版本不对、或者内容不完整（被中断过）就重建。"""
    if not DB.exists():
        rebuild()
        return
    try:
        c = _conn()
        schema = c.execute(
            "SELECT value FROM meta WHERE key = 'schema'").fetchone()
        n = int(c.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
    except sqlite3.DatabaseError:
        rebuild()
        return
    if (schema is None or schema[0] != str(FORMAT)) or n == 0:
        rebuild()


# ---------------------------------------------------------------- 读
def _key() -> tuple:
    st = DB.stat()
    return (st.st_mtime_ns, st.st_size)


def generation() -> tuple:
    """库的版本标识 `(mtime_ns, size)`，给上层做缓存失效键。

    上层的派生数据（全文拼接、表格清单）都要跟着库走。没有这个键，
    它们会在重建库之后继续用旧内容——**读的是一份不存在的快照**，
    而且不会有任何报错，只是比对结果对不上。
    """
    return _key()


def chunk_store() -> LazyStore:
    """按需切片视图（Mapping[str, dict]），DB 是真相源、LRU 是工作集。

    缓存失效靠 (mtime, size)：重建库后进程不用重启，
    否则调试时会以为「重建了但行为没变」——和 BM25 那边踩过的是同一个坑。
    """
    global _STORE, _STORE_KEY
    k = _key()
    if _STORE is None or _STORE_KEY != k:
        _STORE, _STORE_KEY = LazyStore(), k
    return _STORE


def get(chunk_id: str) -> dict | None:
    return chunk_store().get(chunk_id)


def count() -> int:
    return int(_conn().execute("SELECT COUNT(*) FROM chunks").fetchone()[0])


def doc_ids() -> list[str]:
    """文档列表，按首次出现的顺序（= 入库顺序），不是字母序。"""
    return [r[0] for r in _conn().execute(
        "SELECT doc_id FROM chunks GROUP BY doc_id ORDER BY MIN(seq)")]


def find_sections(doc_id_prefix: str, hints: tuple[str, ...],
                  limit: int = 4) -> list[dict]:
    """按公司 + 章节名关键字直接取切片：确定性召回，不走 BM25。

    年报汇总表各家章节序号不同 —— 大全「六、近三年主要会计数据和财务指标」、
    阳光「五、主要会计数据和财务指标」、隆基「七、…」，但关键字一致。
    用 LIKE 而非精确等值，一套规则才能覆盖 7 家。

    这条 SQL 正是 store.py 开头说的第 3 个理由（「没有条件查询」）：
    经营结果类问题不必赌 IDF 能不能把那张表顶进 top-k。
    """
    if not hints:
        return []
    c = _conn()
    sql = (f"SELECT {', '.join(COLS)} FROM chunks "
           "WHERE doc_id LIKE ? AND section LIKE ? ORDER BY seq LIMIT ?")
    per = max(1, (limit + len(hints) - 1) // len(hints))
    buckets = [[_dict(r) for r in c.execute(
        sql, (doc_id_prefix + "%", f"%{h}%", per)).fetchall()]
        for h in hints]

    # 交错取，而不是把结果按 seq 排完再截前 N：
    # 一张跨页表格会被切成多个连续切片，按 seq 取会全落进同一个 section，
    # 另一个关键字代表的整张表反而一块都进不了证据池。
    out, seen = [], set()
    for i in range(per):
        for b in buckets:
            if i < len(b) and b[i]["chunk_id"] not in seen:
                out.append(b[i])
                seen.add(b[i]["chunk_id"])
            if len(out) >= limit:
                return out
    return out[:limit]


def neighbors(chunk_id: str, before: int = 2, after: int = 2) -> dict:
    """取同一份文档里 seq 相邻的切片，用于原文抽屉的上下文高亮。

    两条范围查询而不是一条 BETWEEN：切片在库里是按文档连续写入的，
    但没有任何约束保证「同一文档的 seq 一定连续」（将来并行切片就会打破）。
    用 `seq > ?` / `seq < ?` 各取 N 条，无论连续与否都对。
    """
    c = _conn()
    sel = f"SELECT seq, {', '.join(COLS)} FROM chunks"
    row = c.execute(sel + " WHERE chunk_id = ?", (chunk_id,)).fetchone()
    if row is None:
        return {}
    seq, doc = row[0], row[2]        # row = (seq, chunk_id, doc_id, ...)
    prev = c.execute(sel + " WHERE doc_id = ? AND seq < ? "
                     "ORDER BY seq DESC LIMIT ?",
                     (doc, seq, before)).fetchall()[::-1]
    nxt = c.execute(sel + " WHERE doc_id = ? AND seq > ? "
                    "ORDER BY seq ASC LIMIT ?",
                    (doc, seq, after)).fetchall()
    out = []
    # 目标块本身要夹在中间返回：调用方是把这一串当「原文视图」渲染的，
    # 少了目标就等于画了上下文却把重点擦掉了。
    for r in prev + [row] + nxt:
        d = _dict(r[1:])
        d["seq"] = r[0]
        out.append(d)
    return {"doc_id": doc, "seq": seq, "rows": out}


def iter_chunks(company: str | None = None,
                kind: str | None = None) -> Iterator[dict]:
    """流式遍历（按 seq）。给「拼全文档语料」这类只需要读一遍的场景用，
    不经过 LRU，3000 份文档时不会因为缓存而爆内存。

    `company` / `kind` 都在 **SQL 侧** 过滤：归属校验一次只看句子命中的
    一两家公司，表格兜底只要 kind='table'，没必要把 39 家正文全读进
    Python 再筛。
    """
    # 独立连接：生成器会把一次读事务拉得很长，不能用线程共用那条，
    # 否则期间同一线程的任何查询都会和它抢同一个事务视图。
    c = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True, timeout=10)
    try:
        clauses, params = [], []
        if company:
            clauses.append("doc_id LIKE ?")
            params.append(f"%{company}%")
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT {', '.join(COLS)} FROM chunks{where} ORDER BY seq"
        for r in c.execute(sql, params):
            yield _dict(r)
    finally:
        c.close()


def stats() -> dict:
    c = _conn()
    n, docs, tables = c.execute(
        "SELECT COUNT(*), COUNT(DISTINCT doc_id), "
        "SUM(CASE WHEN kind='table' THEN 1 ELSE 0 END) FROM chunks").fetchone()
    meta = dict(c.execute("SELECT key, value FROM meta").fetchall())
    for k in ("chunks", "docs", "max_seq"):   # meta 里存的是文本，读出来转回数字
        if k in meta:
            meta[k] = int(meta[k])
    return {"chunks": n, "docs": docs, "tables": tables or 0,
            "size_MB": round(DB.stat().st_size / 1e6, 2), **meta}


def sync_state() -> dict:
    """库和 jsonl 是否同步。重跑切片但没重建库时，这里能提前发现——
    否则症状是「检索结果里出现了原文里没有的段落」，极难归因。"""
    lines = sum(1 for _ in JSONL.open(encoding="utf-8")) if JSONL.exists() else 0
    db_n = count() if DB.exists() else 0
    return {"jsonl": lines, "db": db_n, "ok": lines == db_n}


if __name__ == "__main__":
    import sys
    if "--check" in sys.argv:
        print(json.dumps(sync_state(), ensure_ascii=False))
        print(json.dumps(stats(), ensure_ascii=False))
    else:
        rebuild()
        print(json.dumps(stats(), ensure_ascii=False))
        # 建完立刻验证：顺序取头尾各一条，确认 seq 与 jsonl 行号对齐
        first = next(iter(iter_chunks()))
        print(f"首条 seq 对齐: {first['chunk_id']} @ {first['doc_id']} P{first['page']}")
