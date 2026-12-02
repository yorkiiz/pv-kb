"""FastAPI 服务：问答 / 报告 / 原文回溯 / 图谱统计 / 原始年报下载。

接口：
    POST /api/ask       单轮问答（含句级引用）
    POST /api/report    多节报告（全局证据池 + 角标）
    GET  /api/source    按 chunk_id 取原文上下文，供角标点击回溯
    GET  /api/graph     导出子图给前端画力导向图
    GET  /api/stats     索引与图谱统计
    GET  /api/documents 列出可下载的原始年报 PDF
    GET  /api/document  按 doc_id 下载单份年报原件

启动：python -m uvicorn app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src import llm
from src.index import kg_pv as kg
from src.index import store
from src.pipeline import ask, chunk_store, report
from src.retrieve import web

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
DOCS = ROOT / "文档"   # 原始年报 PDF，与索引里的 doc_id 一一对应

app = FastAPI(title="光伏产业知识库（混合检索 + 知识图谱 + 溯源角标）")
if STATIC.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

# 启动即确认切片库存在。缺库时在这里建，而不是等第一个请求进来再炸——
# 上线后第一个用户不该替我们发现「少跑了一条命令」。
store.ensure()


class Query(BaseModel):
    query: str
    top_k: int = 6
    # None=按路由自动（默认），True/False=前端「联网补充」显式指定
    use_web: bool | None = None


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC / "index.html"))


@app.get("/api/ping")
def ping() -> dict:
    """存活探针专用：不碰任何外部依赖。

    /api/health 会真的去探在线 embedding / chat API 的连通性，这在无外网的节点上
    要卡 30 秒以上——拿它当 livenessProbe，Pod 会在就绪之前就被判死。
    探针只该回答"进程还能不能处理 HTTP"，外部依赖是否可用是业务诊断，不是存活条件。
    """
    return {"ok": True}


@app.get("/api/health")
def health() -> dict:
    h = llm.health()
    # 保留 "ollama" 键兼容旧调用方；两个模型后端现在都走在线 API，
    # 语义应是「模型服务健康度」，另给一个语义准确的别名。
    return {"ollama": h, "models": h, "chunks": len(chunk_store())}


@app.get("/api/stats")
def stats() -> dict:
    g = kg.load()
    st = store.stats()
    docs = store.doc_ids()
    from src.index import vector
    return {
        "documents": st["docs"],
        "chunks": st["chunks"],
        "store": {"backend": "sqlite", **st},
        "retrieval": {"vector": vector.backend(), "web": web.status()},
        "graph": {"nodes": g.number_of_nodes(), "edges": g.number_of_edges()},
        "graph_stats": kg.stats(g),
        "doc_list": docs,
    }


@app.post("/api/ask")
def api_ask(q: Query) -> dict:
    return ask(q.query, top_k=q.top_k, use_web=q.use_web)


@app.post("/api/report")
def api_report(q: Query) -> dict:
    return report(q.query, top_k=max(q.top_k, 10), use_web=q.use_web)


@app.get("/api/source")
def api_source(chunk_id: str) -> dict:
    """角标点击后调用：返回该切片原文 + 同文档相邻切片，用于在原文视图里高亮。

    相邻块走 `store.neighbors()`（SQL 索引），不再靠「jsonl 插入顺序 == 阅读顺序」
    这个隐式约定，也不再 `list(store.keys()).index()` 线性扫一遍——
    后者在 3000 份年报（百万级切片）时每点一次角标要造一个百万元素的列表。
    """
    nb = store.neighbors(chunk_id, before=2, after=2)
    if not nb:
        return {"error": "chunk 不存在", "chunk_id": chunk_id}
    target = store.get(chunk_id)
    ctx = [{"chunk_id": c["chunk_id"], "page": c["page"],
            "section": c.get("section"), "kind": c.get("kind"),
            "text": c.get("raw_text") or c.get("text", ""),
            "target": c["chunk_id"] == chunk_id} for c in nb["rows"]]
    return {"doc_id": nb["doc_id"], "page": target["page"],
            "section": target.get("section"), "blocks": ctx}


def _doc_map() -> dict[str, Path]:
    """doc_id → 原始 PDF 路径。

    只认索引里真实存在的 doc_id，且路径由代码拼出来而不是取自请求参数，
    因此不存在 ../ 路径穿越；新增文档只要放进 文档/ 并重建索引即可自动出现。
    """
    return {d: p for d in store.doc_ids()
            if (p := DOCS / (d + ".pdf")).is_file()}


@app.get("/api/documents")
def api_documents() -> dict:
    """列出可下载的原始年报。size 用于前端提示体积，url 已做百分号编码。"""
    items = [{"doc_id": d, "filename": p.name, "size": p.stat().st_size,
              "url": "/api/document?doc_id=" + quote(d, safe="")}
             for d, p in _doc_map().items()]
    return {"count": len(items), "documents": items}


@app.get("/api/document")
def api_document(doc_id: str = "") -> Response:
    """下载单份年报原件。找不到就 404，不回退到目录列表。"""
    p = _doc_map().get(doc_id)
    if p is None:
        return JSONResponse({"error": "文档不存在", "doc_id": doc_id},
                            status_code=404)
    return FileResponse(str(p), media_type="application/pdf", filename=p.name)


@app.get("/api/graph")
def api_graph(limit: int = 300) -> dict:
    """导出子图供前端画力导向图（只取有关系的边）。"""
    g = kg.load()
    nodes, links = [], []
    for i, (n, d) in enumerate(g.nodes(data=True)):
        if i >= limit:
            break
        nodes.append({"id": n, "name": d.get("name", n),
                      "type": d.get("type", "?")})
        for _, v, ed in g.out_edges(n, data=True):
            links.append({"source": n, "target": v,
                          "relation": ed.get("relation"),
                          "doc": ed.get("doc_id"), "page": ed.get("page")})
    keep = {n["id"] for n in nodes}
    links = [l for l in links if l["target"] in keep]
    return {"nodes": nodes, "links": links[:800]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
