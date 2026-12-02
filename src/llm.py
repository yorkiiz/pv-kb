"""LLM 客户端：embedding + chat，支持本地 Ollama 与 OpenAI 兼容在线服务。

关键设计：
1. embedding 和 chat 的后端**分开配置**（RAG_EMBED_BACKEND / RAG_CHAT_BACKEND）。
   换 embedding 模型等于换向量空间，已有索引全部作废必须重建；换 chat 模型
   不影响任何索引，随时可切。绑成一个开关会让人误以为两者成本一样。
2. embedding 的磁盘缓存键包含「后端 + 模型」指纹。只按文本 md5 做键是个陷阱 ——
   换了模型照样命中旧向量，检索结果静默错乱且不报错，几乎无法排查。
3. chat 支持 JSON 结构化输出 + 失败重试，图谱抽取依赖它。
4. 本地 ollama 全程内网，断网也能演示；在线模式给没有 GPU 的部署环境用。

环境变量一览：
    RAG_EMBED_BACKEND   ollama | openai，默认 ollama
    RAG_CHAT_BACKEND    ollama | openai，默认 ollama
    RAG_OLLAMA_HOST     默认 http://localhost:11434
    RAG_EMBED_MODEL     embedding 模型名（默认值随后端变化）
    RAG_CHAT_MODEL      chat 模型名（默认值随后端变化）
    RAG_EMBED_BASE      OpenAI 兼容的 embedding 地址（默认阿里云百炼）
    RAG_EMBED_KEY       embedding 的 API Key
    RAG_CHAT_BASE       OpenAI 兼容的 chat 地址（默认 DeepSeek）
    RAG_CHAT_KEY        chat 的 API Key
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]  # 项目根，随文件位置推导


def _load_dotenv(path: Path) -> None:
    """把 .env 读进 os.environ（已存在的变量不覆盖）。

    目的只有一个：**命令行跑索引和跑服务用同一套配置**。
    `python -m src.index.vector` 和 uvicorn 是两个进程，靠手工 set 环境变量
    迟早会漏一边——典型症状是「索引建在线上模型上，查询却用本地模型」，
    向量空间不同，检索结果全乱但不报任何错。
    """
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and not os.environ.get(k):
            os.environ[k] = v


_load_dotenv(ROOT / ".env")

# ---------------- 后端选择 ----------------
EMBED_BACKEND = os.environ.get("RAG_EMBED_BACKEND", "ollama").strip().lower()
CHAT_BACKEND = os.environ.get("RAG_CHAT_BACKEND", "ollama").strip().lower()

# ---------------- 本地 Ollama ----------------
# 本机开发默认 localhost；部署到 k8s 时用 RAG_OLLAMA_HOST 指向 ollama 的 Service。
# 注意：必须带 scheme，这里是自己拼 URL，不走 ollama CLI 那套 host:port 语义。
HOST = os.environ.get("RAG_OLLAMA_HOST", "http://localhost:11434").rstrip("/")

# ---------------- 在线（OpenAI 兼容）----------------
# 百炼和 DeepSeek 都实现了同一套 /v1 协议，一份代码通吃；
# 换智谱、Moonshot、vLLM、one-api 只需要改 BASE 和 KEY。
EMBED_BASE = os.environ.get(
    "RAG_EMBED_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/")
EMBED_KEY = os.environ.get("RAG_EMBED_KEY", "")
CHAT_BASE = os.environ.get(
    "RAG_CHAT_BASE", "https://api.deepseek.com/v1").rstrip("/")
# 没单独配 chat key 时复用 embedding 的 Key：本项目两边走同一个硅基流动账号，
# 写两处只会漏改。要拆成不同账号/厂商，显式设 RAG_CHAT_KEY 即可覆盖。
CHAT_KEY = os.environ.get("RAG_CHAT_KEY", "").strip() or EMBED_KEY


def _pick_model(kind: str, ollama_default: str, openai_default: str) -> str:
    """同一个 RAG_{KIND}_MODEL 变量，两个后端各给一个默认值。"""
    explicit = os.environ.get(f"RAG_{kind}_MODEL")
    if explicit:
        return explicit
    backend = EMBED_BACKEND if kind == "EMBED" else CHAT_BACKEND
    return ollama_default if backend == "ollama" else openai_default


# 本机 4GB 显存装不下 7B + embedding，所以生成前必须先卸载 embedding。
# qwen3:4b 体积更小更适合，但下载不成功时回退到本机已有的 qwen2:7b。
EMBED_MODEL = _pick_model(
    "EMBED", os.environ.get("RAG_OLLAMA_EMBED_MODEL", "qwen3-embedding:0.6b"),
    "text-embedding-v3")
CHAT_MODEL = _pick_model(
    "CHAT", os.environ.get("RAG_OLLAMA_CHAT_MODEL", "qwen2:7b"), "deepseek-chat")

# ---------------- embedding 批量与并发 ----------------
# 在线接口的耗时几乎全是网络往返，不是算力：一次塞 10 条、并发 8 路，
# 4500 个切片从「25 分钟（本地 4GB 显存）」压到「1 分钟上下」。
# 并发不是越大越好——百炼有 QPS 限制，超过就 429，退避重试反而更慢。
EMBED_BATCH = int(os.environ.get(
    "RAG_EMBED_BATCH", "10" if EMBED_BACKEND == "openai" else "16"))
EMBED_WORKERS = int(os.environ.get("RAG_EMBED_WORKERS", "8"))
# 单请求的字符预算。实测硅基流动 68k 字符仍返回 200，这里取 40k 留余量：
# 出错重试一次就是几秒，而把预算调大省下的时间只有几百毫秒，不值。
EMBED_MAX_CHARS = int(os.environ.get("RAG_EMBED_MAX_CHARS", "40000"))

CACHE_DIR = ROOT / "data" / "embed_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# 缓存指纹：后端 + 模型名。改任何一个都会自动隔离旧缓存。
CACHE_TAG = hashlib.md5(f"{EMBED_BACKEND}|{EMBED_MODEL}".encode()).hexdigest()[:8]

# 历史缓存没有指纹前缀。当初只有 ollama + qwen3-embedding:0.6b 一种组合，
# 所以只有后端恰好落回这个组合时才允许复用，避免误读成别的模型的向量。
_LEGACY_MODEL = "qwen3-embedding:0.6b"
_LEGACY_OK = EMBED_BACKEND == "ollama" and EMBED_MODEL == _LEGACY_MODEL


def _text_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def _cache_path(text: str) -> Path:
    return CACHE_DIR / f"{CACHE_TAG}_{_text_hash(text)}.json"


def _legacy_path(text: str) -> Path:
    return CACHE_DIR / f"{_text_hash(text)}.json"


# ---------------- embedding ----------------
def _save(text: str, vec: list[float]) -> None:
    _cache_path(text).write_text(json.dumps(vec), encoding="utf-8")


def _embed_ollama(texts: list[str], idxs: list[int],
                  out: list[list[float] | None], batch: int) -> None:
    for s in range(0, len(idxs), batch):
        part = idxs[s:s + batch]
        payload = {"model": EMBED_MODEL, "input": [texts[i] for i in part],
                   "keep_alive": "2h"}
        for attempt in range(3):
            try:
                r = requests.post(f"{HOST}/api/embed", json=payload, timeout=180)
                r.raise_for_status()
                for i, v in zip(part, r.json()["embeddings"]):
                    out[i] = v
                    _save(texts[i], v)
                break
            except Exception as e:
                if attempt == 2:
                    raise RuntimeError(f"embedding 失败(ollama): {e}")
                time.sleep(2)


def _embed_openai(texts: list[str], idxs: list[int],
                  out: list[list[float] | None], batch: int) -> None:
    """在线 embedding：分批 + 并发 + 指数退避。

    三条约束决定了这个函数的样子：
    1. 单次请求有上限，但各家不一样（百炼 v3 只给 10 条，硅基流动给到 64 条以上），
       所以条数上限走配置，不写死；
    2. 耗时是网络往返，必须并发，串行 455 个请求光 RTT 就要好几分钟；
    3. 会 429。并发上去以后触限流是常态，退避重试是必需项，
       不是「失败兜底」——把它当异常处理会直接让整次重建报错退出。
    """
    if not idxs:
        return
    batch = max(1, min(batch, 64))
    headers = {"Authorization": f"Bearer {EMBED_KEY}",
               "Content-Type": "application/json"}
    # 分批不能只看条数：切片长度差得很远（中位 265 字、最长 2778 字），
    # 按固定 32 条切，撞上连续的大表格就会让单个请求膨胀到几十万字符而超限。
    # 所以同时设「条数上限」和「字符预算」，谁先到就切。
    parts: list[list[int]] = []
    cur: list[int] = []
    chars = 0
    for i in idxs:
        n = len(texts[i])
        if cur and (len(cur) >= batch or chars + n > EMBED_MAX_CHARS):
            parts.append(cur)
            cur, chars = [], 0
        cur.append(i)
        chars += n
    if cur:
        parts.append(cur)
    total = len(parts)
    done = 0
    got = 0
    lock = threading.Lock()
    step = max(1, total // 20)      # 大约每 5% 打一行，4500 条时不会刷屏

    def one(part: list[int]) -> None:
        payload = {"model": EMBED_MODEL, "input": [texts[i] for i in part]}
        delay = 1.0
        last: Exception | None = None
        for attempt in range(6):
            try:
                r = requests.post(f"{EMBED_BASE}/embeddings", json=payload,
                                  headers=headers, timeout=120)
                if r.status_code in (429, 500, 502, 503, 504):
                    # 限流/抖动：读一下服务端的建议等待时间，没有就退避
                    retry_after = r.headers.get("Retry-After")
                    raise RuntimeError(
                        f"HTTP {r.status_code}"
                        + (f" Retry-After={retry_after}" if retry_after else "")
                        + f" {r.text[:160]}")
                r.raise_for_status()
                # 服务端不保证按请求顺序返回，用 index 对齐，别依赖数组顺序
                data = sorted(r.json()["data"], key=lambda d: d["index"])
                if len(data) != len(part):
                    raise RuntimeError(
                        f"返回条数不符：请求 {len(part)} 条，返回 {len(data)} 条")
                for i, d in zip(part, data):
                    out[i] = d["embedding"]
                    _save(texts[i], d["embedding"])
                return
            except Exception as e:       # noqa: BLE001 —— 网络层什么都可能抛
                last = e
                if attempt == 5:
                    break
                time.sleep(delay)
                delay = min(delay * 2, 20)
        raise RuntimeError(
            f"embedding 失败({EMBED_BASE}, model={EMBED_MODEL}, "
            f"批次 {len(part)} 条): {last}")

    with ThreadPoolExecutor(max_workers=max(1, EMBED_WORKERS)) as pool:
        futures = [pool.submit(one, p) for p in parts]
        # 不用 as_completed 的顺序做进度统计：只要有一个抛异常，
        # 在 for 循环里就会中断，剩下的 worker 还在跑、cache 还在写，
        # 状态半新半旧。先全部等完，再统一收异常。
        errors = []
        for f, part in zip(futures, parts):
            try:
                f.result()
            except Exception as e:   # noqa: BLE001
                errors.append(e)
            with lock:
                done += 1
                got += len(part)
                if done % step == 0 or done == total:
                    print(f"  embedding {done}/{total} 批 ({got}/{len(idxs)} 条)",
                          flush=True)
        if errors:
            raise RuntimeError(
                f"embedding 有 {len(errors)} 批失败，首条错误：{errors[0]}")


def embed(texts: list[str], batch: int | None = None) -> list[list[float]]:
    """批量 embedding，带磁盘缓存。返回值与入参严格一一对应。"""
    batch = EMBED_BATCH if batch is None else batch
    out: list[list[float] | None] = [None] * len(texts)
    todo: list[int] = []

    for i, t in enumerate(texts):
        p = _cache_path(t)
        if p.exists():
            out[i] = json.loads(p.read_text(encoding="utf-8"))
            continue
        leg = _legacy_path(t)
        if _LEGACY_OK and leg.exists():
            vec = json.loads(leg.read_text(encoding="utf-8"))
            out[i] = vec
            p.write_text(json.dumps(vec), encoding="utf-8")  # 顺手迁移到新键
            continue
        todo.append(i)

    if EMBED_BACKEND == "openai":
        _embed_openai(texts, todo, out, batch)
    else:
        _embed_ollama(texts, todo, out, batch)

    # 原实现用 [v for v in out if v is not None] 返回，一旦个别失败就会悄悄
    # 缩短数组、与 chunks 错位，索引从此不可信。宁可硬报错也不错位。
    missing = sum(1 for v in out if v is None)
    if missing:
        raise RuntimeError(f"embedding 不完整：{missing}/{len(out)} 条缺失")
    return out  # type: ignore[return-value]


# ---------------- chat ----------------
def unload(model: str = EMBED_MODEL) -> None:
    """把 embedding 模型从显存里踢出去（仅 ollama）。

    4GB 显存装不下 embedding + 7B 生成模型（1.1G + 4.4G），
    不显式卸载的话 ollama 会直接返回 404/内存不足。
    这是本项目最硬的硬件约束，也是选 4B 以下模型的原因。
    在线模式下没这个问题，直接跳过。
    """
    if EMBED_BACKEND != "ollama":
        return
    try:
        requests.post(f"{HOST}/api/embed",
                      json={"model": model, "input": ["x"], "keep_alive": 0},
                      timeout=15)
    except Exception:
        pass


def _chat_ollama(prompt: str, system: str, json_mode: bool,
                 temperature: float, timeout: int, max_tokens: int = 700) -> str:
    unload()  # 先腾显存
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    payload = {
        "model": CHAT_MODEL,
        "messages": msgs,
        "stream": False,
        "think": False,
        "keep_alive": "10m",
        "options": {"temperature": temperature, "num_ctx": 8192,
                    "num_predict": max_tokens},
    }
    if json_mode:
        payload["format"] = "json"
    for attempt in range(2):
        try:
            r = requests.post(f"{HOST}/api/chat", json=payload, timeout=timeout)
            r.raise_for_status()
            return r.json()["message"]["content"]
        except Exception as e:
            if attempt == 1:
                detail = ""
                if isinstance(e, requests.HTTPError) and e.response is not None:
                    detail = f" body={e.response.text[:200]}"
                raise RuntimeError(f"chat 失败(ollama): {e}{detail}")
            time.sleep(3)
    return ""


def _chat_openai(prompt: str, system: str, json_mode: bool,
                 temperature: float, timeout: int, max_tokens: int = 700) -> str:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    payload = {"model": CHAT_MODEL, "messages": msgs, "stream": False,
               "temperature": temperature, "max_tokens": max_tokens}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    headers = {"Authorization": f"Bearer {CHAT_KEY}",
               "Content-Type": "application/json"}
    for attempt in range(2):
        try:
            r = requests.post(f"{CHAT_BASE}/chat/completions", json=payload,
                              headers=headers, timeout=timeout)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            if attempt == 1:
                detail = ""
                if isinstance(e, requests.HTTPError) and e.response is not None:
                    detail = f" body={e.response.text[:200]}"
                raise RuntimeError(
                    f"chat 失败({CHAT_BASE}, model={CHAT_MODEL}): {e}{detail}")
            time.sleep(3)
    return ""


def chat(prompt: str, system: str = "", json_mode: bool = False,
         temperature: float = 0.1, timeout: int = 300,
         max_tokens: int = 700) -> str:
    """max_tokens 直接映射到 ollama 的 num_predict / OpenAI 的 max_tokens。

    4GB 显存跑 7B 时生成速度约 8-10 tok/s，不设上限的话模型会一直写到
    撞满上下文才停（实测单节能写 600+ 字，一节 90 秒）。设上限是
    控制响应时间的唯一有效手段，prompt 里要求字数模型不可靠。
    """
    if CHAT_BACKEND == "openai":
        return _chat_openai(prompt, system, json_mode, temperature, timeout, max_tokens)
    return _chat_ollama(prompt, system, json_mode, temperature, timeout, max_tokens)


# ---------------- 自检 ----------------
def health() -> dict:
    ok, detail = True, ""
    if EMBED_BACKEND == "ollama" or CHAT_BACKEND == "ollama":
        try:
            r = requests.get(f"{HOST}/api/tags", timeout=5)
            models = [m["name"] for m in r.json().get("models", [])]
            ollama: dict = {"ok": True, "models": models}
        except Exception as e:
            ok = False
            ollama = {"ok": False, "error": str(e)}
            detail = f"ollama 不可达: {e}"
    else:
        ollama = {"ok": True, "skipped": True}

    online: dict = {}
    pairs = []
    if EMBED_BACKEND == "openai":
        pairs.append(("embed", EMBED_BASE, EMBED_KEY))
    if CHAT_BACKEND == "openai":
        pairs.append(("chat", CHAT_BASE, CHAT_KEY))
    for label, base, key in pairs:
        if not key:
            ok = False
            online[label] = {"ok": False, "error": "缺少 API Key"}
            detail = detail or f"{label} 缺少 API Key"
            continue
        try:
            r = requests.get(f"{base}/models",
                             headers={"Authorization": f"Bearer {key}"},
                             timeout=8)
            online[label] = {"ok": r.status_code < 400, "status": r.status_code}
            if r.status_code >= 400:
                ok = False
                detail = detail or f"{label} 鉴权失败 HTTP {r.status_code}"
        except Exception as e:
            ok = False
            online[label] = {"ok": False, "error": str(e)}
            detail = detail or f"{label} 不可达: {e}"

    return {"ok": ok, "error": detail or None,
            "embed": {"backend": EMBED_BACKEND, "model": EMBED_MODEL},
            "chat": {"backend": CHAT_BACKEND, "model": CHAT_MODEL},
            "ollama": ollama, "online": online}


if __name__ == "__main__":
    print(json.dumps(health(), ensure_ascii=False, indent=2))
    v = embed(["光线传媒 2025 年营业收入"])
    print(f"embedding dim = {len(v[0])}")
