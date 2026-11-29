# 部署到自建集群（3 节点，无镜像仓库）

集群现状（来自 `服务器配置.txt`）：

| 节点 | 内网 | 公网 | 角色 |
|---|---|---|---|
| master | 172.16.60.23 | 有 | control-plane |
| slave1 | 172.16.60.22 | 无 | worker |
| slave2 | 172.16.60.21 | 有 | worker |

公网入口 `47.98.20.61`，6443 对外可达。集群里**没有镜像仓库**，所以走「本机构建 → save 成 tar → 各节点 ctr import」这条离线路径（和商城那套一致）。

---

## 0. 前置：先把索引建出来

镜像里要打进索引产物，而仓库里没有（`.gitignore` 排除了，属可重建）。所以**在本机构建镜像之前**必须先跑一遍：

```bash
python tools/embed_smoke.py     # 3 秒确认 embedding 接口通
python -m src.ingest.parse
python -m src.ingest.chunk
python -m src.index.store
python -m src.index.bm25
python -m src.index.vector
python -m src.index.kg_pv
python doctor.py --full         # 15 项检查全绿再往下走
```

忘了这步的直接症状：镜像能起、`/api/health` 也是 200，但一问答就报索引不存在或检索结果为空。

## 1. 构建镜像并导出

```bash
docker build -t pv-kb:0.1.0 .
docker save -o pv-kb-0.1.0.tar pv-kb:0.1.0     # 约 400MB（含 qdrant 54MB + pv.db 10MB）
```

## 2. 分发到每个节点并导入 containerd

```bash
scp pv-kb-0.1.0.tar root@172.16.60.23:/root/
scp pv-kb-0.1.0.tar root@172.16.60.21:/root/
# slave1 没有公网：从 master scp 过去
ssh root@172.16.60.23 "scp /root/pv-kb-0.1.0.tar root@172.16.60.22:/root/"

# 三台都执行
ctr -n k8s.io images import /root/pv-kb-0.1.0.tar
ctr -n k8s.io images ls | grep pv-kb      # 确认导入
```

> 踩过的坑：清单里如果写成 `名称:标签@sha256:摘要` 的强制摘要形式，CRI 会按「名称里包含该摘要」去本地查，
> 只打了 tag 的镜像会被判缺失并回源拉取，在无外网的节点上永远 `ImagePullBackOff`。
> 所以这里 `imagePullPolicy: IfNotPresent` + 纯 tag，不要加 `@sha256:`。

## 3. 密钥与证书

```bash
kubectl apply -f k8s/00-namespace.yaml
kubectl apply -f k8s/10-configmap.yaml

# key 用命令行注入，不落文件
kubectl -n pv-kb create secret generic pv-kb-secret \
  --from-literal=RAG_EMBED_KEY=sk-xxx \
  --from-literal=RAG_CHAT_KEY=sk-xxx

# 证书：pv.zyjnck.cn 的 fullchain / privkey（跨命名空间引用不了商城的 Secret）
kubectl -n pv-kb create secret tls pv-kb-tls --cert=fullchain.pem --key=privkey.pem
```

## 4. 应用工作负载

```bash
kubectl apply -f k8s/30-deployment.yaml
kubectl apply -f k8s/40-service.yaml
kubectl apply -f k8s/50-ingress.yaml

kubectl -n pv-kb rollout status deploy/pv-kb
kubectl -n pv-kb get pods,svc,ingress
```

## 5. 验证

```bash
# 集群内先确认服务本身通
kubectl -n pv-kb run curl --rm -it --image=curlimages/curl --restart=Never -- \
  curl -s http://pv-kb-svc:8000/api/stats

# 再验入口（在能解析 pv.zyjnck.cn 的机器上，或带 host 头）
curl -s -H "Host: pv.zyjnck.cn" http://47.98.20.61/api/health
curl -sk --resolve pv.zyjnck.cn:443:47.98.20.61 https://pv.zyjnck.cn/api/stats
```

---

## 三个必须知道的约束

1. **`replicas` 只能是 1**。Qdrant 本地文件模式对 `data/qdrant` 加独占锁，第二个 Pod 会直接报
   `already accessed by another instance`，或者更糟：起来后检索静默返回空。要扩副本只能先起 Qdrant 服务
   （`QDRANT_URL`），再把索引迁过去。

2. **chat 必须切在线模型**。`k8s/10-configmap.yaml` 里已经把 `RAG_CHAT_BACKEND` 设成 `openai`——
   集群里没有 ollama，不切的话每个 `/api/ask` 都会连 `127.0.0.1:11434` 失败。

3. **Ingress 的 `proxy-read-timeout` 必须是 300**。报告生成实测 80~190 秒，默认 60 秒必然 504，
   而表现是前端"生成失败"、后端日志全绿，最容易误判成模型超时。
