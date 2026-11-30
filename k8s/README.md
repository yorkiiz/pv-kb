# 部署到自建集群（3 节点，无镜像仓库、无构建工具）

## 1. 现场条件

| 节点 | 内网 | 公网 | 角色 | 内存 | 备注 |
|---|---|---|---|---|---|
| master | 172.16.60.23 | 有 | control-plane + ingress-nginx | 3.5G | 唯一能出外网的机器 |
| slave1 | 172.16.60.22 | **无** | worker | 2G | 连不上在线模型，Pod 落上去等于废的 |
| slave2 | 172.16.60.21 | 有 | worker | 2G | 实际运行的节点 |

公网入口 `47.98.20.61`，6443 / 80 / 443 对外可达。集群里**没有镜像仓库**，也**没有 docker / podman / buildah**。

三条硬约束决定了下面每一步的做法：

1. **不能装构建工具**。`dnf install podman` 会失败：
   `package podman requires runc, but containerd.io obsoletes runc`；buildah 同样依赖 runc。
   用 `--allowerasing` 强行装等于卸掉 containerd——集群直接垮。
2. **只有 master 有外网**。镜像拉取、pip 安装都必须在 master 上完成，再离线分发到 worker。
3. **worker 只有 2G 内存且无 swap**。limit 给大了会把节点压垮（见第 6 节事故记录）。

## 2. 构建镜像（没有构建工具的做法）

用 `tools/pack_image.py` 手工组装 OCI 镜像：拉基础镜像 → 把 `/app` 打成新层 → 改 config/manifest → `ctr import`。
等价于 Dockerfile 里的 `COPY` + `ENV` + `CMD`，只是每一步手动做。

```bash
# ① 拉基础镜像（走集群已配好的加速站）
ctr -n k8s.io images pull --platform linux/amd64 \
  docker.1panel.live/library/python:3.11-slim

# ② 代码 + 索引产物 + 原始年报 PDF 放到 stage/app
#    索引产物不在仓库里（可重建），先在任何能跑 embedding 的机器上建好索引再拷过来
#    文档/ 必须一起带上（7 份 PDF / 25MB）：/api/document 从镜像内读原件，
#    少了它「原始报告下载」会全部 404。pack_image.py 打的是整个 app/ 目录。
tar xzf pv-src.tgz -C /root && mkdir -p /root/stage && cp -a /root/pv-build /root/stage/app

# ③ 装运行时依赖到 app/.deps（用容器装，不污染宿主机 Python）
ctr -n k8s.io run --rm --net-host \
  --mount type=bind,src=/root/stage/app,dst=/app,options=rbind:rw \
  docker.1panel.live/library/python:3.11-slim deps-build \
  pip install --no-cache-dir -r /app/requirements-runtime.txt -t /app/.deps \
  -i https://mirrors.aliyun.com/pypi/simple/

# ④ 组装并导入
python3 tools/pack_image.py \
  --base docker.1panel.live/library/python:3.11-slim \
  --stage /root/stage --ref docker.io/library/pv-kb:0.1.6 \
  --out /root/pv-kb-0.1.6.tar
ctr -n k8s.io images import --platform linux/amd64 /root/pv-kb-0.1.6.tar
```

镜像 131MB（运行时依赖 185MB 压到 88MB，索引产物 77MB）。

## 3. 分发到 worker

worker 无外网，只能从 master 传：

```bash
scp /root/pv-kb-0.1.6.tar root@172.16.60.21:/root/     # slave2
scp /root/pv-kb-0.1.6.tar root@172.16.60.22:/root/     # slave1
ssh root@172.16.60.21 "ctr -n k8s.io images import --platform linux/amd64 /root/pv-kb-0.1.6.tar"
```

## 4. 部署

```bash
kubectl apply -f k8s/00-namespace.yaml -f k8s/10-configmap.yaml

# key 走命令行注入，不落文件
kubectl -n pv-kb create secret generic pv-kb-secret \
  --from-literal=RAG_EMBED_KEY=sk-xxx --from-literal=RAG_CHAT_KEY=sk-xxx

# 证书：先用自签把链路跑通，再换成 Let's Encrypt（正式流程见 docs/tls.md）
openssl req -x509 -nodes -newkey rsa:2048 -days 365 \
  -keyout pv.key -out pv.crt -subj '/CN=pv.zyjnck.cn' \
  -addext 'subjectAltName=DNS:pv.zyjnck.cn'
kubectl -n pv-kb create secret tls pv-kb-tls --cert=pv.crt --key=pv.key

kubectl apply -f k8s/30-deployment.yaml -f k8s/40-service.yaml -f k8s/50-ingress.yaml

# 【必做】Pod 必须落在有外网的节点上，否则每次问答都连不上 embedding / 生成接口
kubectl -n pv-kb patch deploy pv-kb --type merge -p \
  '{"spec":{"template":{"spec":{"nodeSelector":{"kubernetes.io/hostname":"slave2"}}}}}'
```

## 5. 验证（实测数据）

```bash
curl -s https://pv.zyjnck.cn/api/ping                              # 0.03s
curl -s https://pv.zyjnck.cn/api/stats                             # 4547 切片 / 7 文档 / 56 节点图

curl -s -X POST -H "Content-Type: application/json" \
  -d '{"query":"天合光能第四季度扣除非经常性损益后的净利润是多少"}' \
  https://pv.zyjnck.cn/api/ask
```

| 项 | 结果 |
|---|---|
| 问答耗时 | 6.2 ~ 10.8 秒（在线生成，比本地 7B 的 18~30 秒快） |
| 答案 | -3,081,882,965.81 元，`grounded=true`，`mismatched=[]` |
| 角标 | 天合光能 · 八、2025 年分季度主要财务数据 · P10 |
| 容器内存 | 244MB（cgroup `memory.current`） |
| 冷启动 | 有页缓存 11 秒；冷页缓存 40~70 秒 |
| HTTPS | Let's Encrypt，`ssl_verify=0`，到期 2027-02-27 |

## 6. 事故记录：limit 1Gi 把 2G 节点压垮

第一次部署时 `limits.memory: 1Gi`，Pod 落在 slave2（当时只剩 679M 可用）。滚动重启期间新旧两个 Pod 并存，
整机内存打满、**无 swap**，结果不只是 Pod 被杀，`kubelet` 直接停止上报：

```
Ready   Unknown   Kubelet stopped posting node status.
```

节点进入"TCP 能握手、SSH 协议超时"的状态，只能等它自己缓过来（约 6 分钟）。

改进三条，都已落到清单里：

- `limits.memory` 降到 **600Mi**（实测 244MB，留 2.5 倍余量）；
- 策略用 **Recreate**，单副本，杜绝两个 Pod 并存；
- 部署前先 `kubectl scale --replicas=0` 清场，确认节点内存再拉起。

## 7. 探针用 `/api/ping`，不要用 `/api/health`

`/api/health` 会真的去探 ollama 和 embedding 服务的连通性——在无外网的节点上要卡 **32 秒**，
拿它当 `livenessProbe` 会让正常运行的 Pod 被判死。所以镜像里加了 `/api/ping`（纯本地，131ms），
所有探针都打它。外部依赖是否可用属于业务诊断，不是存活条件。

## 8. 访问入口与证书

- **DNS**：`pv.zyjnck.cn` → `A 47.98.20.61`，已验证解析生效。
- **证书**：Let's Encrypt（acme.sh + HTTP-01），2026-11-29 签发，到期 2027-02-27，
  每日 03:17 由 `tools/renew-cert.sh` 自动检查续期。完整流程与三个坑见 `docs/tls.md`。

```bash
echo | openssl s_client -connect 47.98.20.61:443 -servername pv.zyjnck.cn 2>/dev/null \
  | openssl x509 -noout -issuer -enddate
# issuer=C = US, O = Let's Encrypt, CN = YR2
```

- **待办**：`default` 命名空间有几个 Terminating 了 15~35 天的旧商城 Pod（节点异常留下的僵尸对象），
  可以清一下；集群里那 13 题答案回归还没跑（生成模型从本地 7B 换成 DeepSeek-V3.2，答案取向会变）。
