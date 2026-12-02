# 光伏产业知识库问答 —— 生产镜像
#
# 设计取舍：
# 1. 索引产物（qdrant / bm25 / kg / pv.db）直接打进镜像，容器起来就能服务，
#    不在集群里跑 ingest —— 4547 条切片在线 embedding 约 21s，但图谱要用 LLM 抽，
#    整套链路重跑一遍是分钟级，启动期做这件事会让健康检查直接超时。
#    代价是换文档要重新 build 镜像，对演示项目是最划算的交换。
# 2. 不带 embed_cache（460MB / 16000+ 小文件），拉镜像层慢，运行时缺了只会多花一次 API 调用。
# 3. 文档/ 原始 PDF 要带进镜像：角标能回溯到「切片原文」，但用户还需要能下载
#    整份年报原件自行核对（25MB / 7 份），这是「可溯源」闭环的最后一环。
#    不进镜像的话 /api/document 会全部 404。
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Asia/Shanghai

WORKDIR /app

# 依赖单独一层：只改业务代码时这层走缓存，构建从几分钟降到几秒
# CI（GitHub Actions）在境外，用官方源；如果在本机/国内构建，换成
#   -i https://mirrors.aliyun.com/pypi/simple/
# 装的是 requirements-runtime.txt 而不是 requirements.txt：容器里不跑 parse，
# pymupdf / openpyxl 这些离线依赖没必要进镜像（体积和构建内存都省一半）。
COPY requirements-runtime.txt ./
RUN pip install --no-cache-dir -i https://mirrors.aliyun.com/pypi/simple/ -r requirements-runtime.txt

COPY app.py doctor.py ./
COPY src/ ./src/
COPY static/ ./static/
COPY data/ ./data/
COPY 文档/ ./文档/

# 兜底清理：.dockerignore 已排除，这里再删一次防止有人绕过
RUN find . -name "__pycache__" -type d -prune -exec rm -rf {} + \
 && rm -rf data/embed_cache data/blocks.jsonl

EXPOSE 8000

# workers 必须是 1。两种本地向量后端都是单进程独占：qdrant 的 LMDB 文件锁
# （data/qdrant）、chroma 的 SQLite 单写（data/chroma）。开第二个 worker 会抛
# "already accessed by another instance" 或静默拿到空索引。
# 要扩并发只能换向量库服务模式，不是加 worker。
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
