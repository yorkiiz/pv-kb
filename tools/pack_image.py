#!/usr/bin/env python3
"""在没有 docker / podman 的机器上，手工组装一个 OCI 镜像。

【为什么需要这个】
目标集群只装了 containerd，没有镜像仓库、没有构建工具。而 `dnf install podman`
在 Alibaba Cloud Linux 3 上会失败：

    package podman requires runc, but containerd.io obsoletes runc

用 `--allowerasing` 装等于把 containerd 卸掉——集群直接垮。buildah 同样依赖 runc。
所以走这条路：拉一个基础镜像 → 把 /app 打成一个新层 → 改 config/manifest → ctr import。
等价于 Dockerfile 里的 COPY + ENV + CMD，只是每一步手动做。

【用法】
    # 1. 准备 stage 目录，里面是 app/（代码 + 索引产物 + 依赖）
    # 2. 在目标机上执行
    python3 tools/pack_image.py --base docker.1panel.live/library/python:3.11-slim \
        --stage /root/stage --ref docker.io/library/pv-kb:0.1.6 --out /root/pv-kb-0.1.6.tar

依赖装法（没有 pip 环境时）：用一个容器把依赖装到宿主机目录，不要污染系统 Python：

    ctr -n k8s.io run --rm --net-host \\
      --mount type=bind,src=/root/stage/app,dst=/app,options=rbind:rw \\
      docker.1panel.live/library/python:3.11-slim deps-build \\
      pip install --no-cache-dir -r /app/requirements-runtime.txt -t /app/.deps \\
      -i https://mirrors.aliyun.com/pypi/simple/

【为什么必须过滤 stage/app】
Dockerfile 那条路径靠 .dockerignore 排掉构建中间产物，但本脚本是
`tf.add(app_dir)` 整目录打包，.dockerignore **完全不生效**。200 篇语料下
data/blocks/ 与 data/embed_cache/ 是几万个小文件、几百 MB，另一套向量
索引又是几十 MB，全打进 layer 会让镜像暴涨、冷启动变慢。
必须按「运行时真正会读什么」排除构建期产物，见 build_filter()。

【两个必须记住的细节】
1. 新层的 diff_id 是**未压缩 tar** 的 sha256，blob digest 是 **gz 文件**的 sha256，
   两者不能混用，否则镜像能 import、run 时报 "unexpected diff id"。
2. config 的 rootfs.diff_ids 与 history 必须同步追加，否则层数对不上。
"""
# 不用 `from __future__ import annotations`：部署机（Alibaba Cloud Linux 3）
# 自带 python3 是 3.6.8，而 `tuple[str, int]` 这类泛型注解要到 3.9 才能求值。
# 下面注解一律只用内置类型，保证 3.6 ~ 3.13 都能直接跑。
import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time


def blob_path(root: str, digest: str) -> str:
    return os.path.join(root, "blobs", "sha256", digest.split(":")[1])


def load(root: str, digest: str) -> dict:
    with open(blob_path(root, digest), encoding="utf-8") as f:
        return json.load(f)


def save_blob(root: str, data: bytes) -> tuple:
    d = "sha256:" + hashlib.sha256(data).hexdigest()
    with open(blob_path(root, d), "wb") as f:
        f.write(data)
    return d, len(data)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_filter(keep_backend):
    # type: (str) -> object
    """构造 tarfile.add 用的 filter：排除构建期中间产物与非当前后端索引。

    运行时真正要读的只有：pv.db / bm25.pkl / chunks.jsonl / kg.pkl /
    kg.json / 当前后端的向量索引目录 / 文档/*.pdf（原始报告下载）/
    data/corpus_manifest.json（src/companies.py 靠它推 39 家公司）/
    .deps / 源码。其余都是构建期产物，200 篇规模下以百 MB 计。

    embed_cache 连空目录都不用留：src/llm.py 在 import 时就执行了
    CACHE_DIR.mkdir(parents=True, exist_ok=True)，运行时会自己建。
    注意别用 3.9+ 语法：部署机 python3 是 3.6.8。
    """
    other = "chroma" if keep_backend == "qdrant" else "qdrant"
    drop_prefix = (
        "data/embed_cache", "data/blocks", "data/" + other,
    )

    def _f(ti):
        name = ti.name.replace("\\", "/")
        rel = name[4:] if name.startswith("app/") else name
        for p in drop_prefix:
            if rel == p or rel.startswith(p + "/"):
                return None
        if rel.startswith("data/_backup_"):
            return None
        if rel.endswith((".log", ".pyc", ".pyo")):
            return None
        if any(p in ("__pycache__", ".git", ".pytest_cache", ".mypy_cache")
               for p in rel.split("/")):
            return None
        return ti

    return _f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="containerd 里已存在的基础镜像引用")
    ap.add_argument("--stage", required=True, help="包含 app/ 的暂存目录")
    ap.add_argument("--ref", required=True, help="目标镜像引用，如 docker.io/library/pv-kb:0.1.6")
    ap.add_argument("--out", required=True, help="输出的 OCI tar 路径")
    ap.add_argument("--work", default="/tmp/pv-oci", help="组装工作目录")
    ap.add_argument("--vector-backend", default="qdrant",
                    choices=["qdrant", "chroma"],
                    help="只保留该后端的索引目录，另一套从镜像排除（默认 qdrant；"
                         "必须与 k8s/10-configmap.yaml 的 RAG_VECTOR_BACKEND 一致）")
    args = ap.parse_args()

    app_dir = os.path.join(args.stage, "app")
    if not os.path.isdir(app_dir):
        sys.exit("缺少 %s" % app_dir)

    work = args.work
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work)

    # 1. 导出基础镜像为 OCI layout
    base_tar = os.path.join(work, "base.tar")
    subprocess.check_call([
        "ctr", "-n", "k8s.io", "images", "export",
        "--platform", "linux/amd64", base_tar, args.base,
    ])
    subprocess.check_call(["tar", "-xf", base_tar, "-C", work])

    index = json.load(open(os.path.join(work, "index.json"), encoding="utf-8"))
    mdesc = index["manifests"][0]
    man = load(work, mdesc["digest"])

    # 多平台索引时挑 linux/amd64
    if "index" in man.get("mediaType", ""):
        pick = [m for m in man["manifests"]
                if m.get("platform", {}).get("architecture") == "amd64"
                and m.get("platform", {}).get("os") == "linux"]
        if not pick:
            sys.exit("基础镜像里没有 linux/amd64")
        mdesc = pick[0]
        man = load(work, mdesc["digest"])

    cfg = load(work, man["config"]["digest"])
    print("基础镜像层数: %d" % len(man["layers"]))

    # 2. 打新层
    layer_tar = os.path.join(work, "layer.tar")
    print("打包 layer（%s），后端=%s ..." % (app_dir, args.vector_backend))
    with tarfile.open(layer_tar, "w", format=tarfile.PAX_FORMAT) as tf:
        tf.add(app_dir, arcname="app", filter=build_filter(args.vector_backend))
    diff_id = "sha256:" + sha256_file(layer_tar)

    layer_gz = os.path.join(work, "layer.tar.gz")
    print("压缩 layer ...")
    with open(layer_tar, "rb") as src, gzip.open(layer_gz, "wb", compresslevel=3) as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    layer_digest = "sha256:" + sha256_file(layer_gz)
    layer_size = os.path.getsize(layer_gz)
    shutil.copy(layer_gz, blob_path(work, layer_digest))
    print("新层 %s (%.1fMB)" % (layer_digest, layer_size / 1048576))

    # 3. 改 config
    env = [e for e in (cfg["config"].get("Env") or []) if not e.startswith("PYTHONPATH=")]
    env.append("PYTHONPATH=/app/.deps")
    cfg["config"]["Env"] = env
    cfg["config"]["WorkingDir"] = "/app"
    cfg["config"]["Entrypoint"] = None
    cfg["config"].pop("OnBuild", None)
    cfg["config"]["Cmd"] = [
        "python", "-m", "uvicorn", "app:app",
        "--host", "0.0.0.0", "--port", "8000", "--workers", "1",
    ]
    cfg["rootfs"]["diff_ids"].append(diff_id)
    cfg["created"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    cfg["history"].append({
        "created": cfg["created"],
        "created_by": "COPY /app (代码 + 索引产物 + .deps) / CMD uvicorn :8000",
    })
    cfg_digest, cfg_size = save_blob(
        work, json.dumps(cfg, ensure_ascii=False).encode())

    # 4. 写 manifest
    layers = list(man["layers"]) + [{
        "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
        "digest": layer_digest,
        "size": layer_size,
    }]
    new_man = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": {
            "mediaType": "application/vnd.oci.image.config.v1+json",
            "digest": cfg_digest,
            "size": cfg_size,
        },
        "layers": layers,
    }
    man_digest, man_size = save_blob(work, json.dumps(new_man).encode())

    # 5. index.json 指向新 manifest
    new_index = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [{
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "digest": man_digest,
            "size": man_size,
            "platform": {"architecture": "amd64", "os": "linux"},
            "annotations": {"org.opencontainers.image.ref.name": args.ref},
        }],
    }
    with open(os.path.join(work, "index.json"), "w", encoding="utf-8") as f:
        json.dump(new_index, f, ensure_ascii=False)

    # 6. 打包成 OCI tar
    print("打包 OCI tar ...")
    subprocess.check_call([
        "tar", "-cf", args.out, "-C", work, "oci-layout", "index.json", "blobs",
    ])
    print("完成: %s (%.1fMB)" % (args.out, os.path.getsize(args.out) / 1048576))
    print("导入: ctr -n k8s.io images import --platform linux/amd64 %s" % args.out)


if __name__ == "__main__":
    main()
