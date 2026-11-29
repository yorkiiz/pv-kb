# HTTPS 证书：Let's Encrypt + acme.sh

集群里没有 cert-manager，节点上也没有 docker/podman，master 是 CentOS 7 系
（Python 3.6.8，新版 certbot 要求 3.8+，装不上）。所以证书是手工链：

```
slave2: acme.sh（webroot 模式）  →  写入 /root/acme-web/.well-known/acme-challenge/<token>
   ↓ hostPath 挂进 pod
pv-kb 命名空间: pod/acme-web（python -m http.server 8080 -d /srv）
   ↓ Service pv-kb-acme
进站规则: ingress pv-kb-acme（host pv.zyjnck.cn，path /.well-known/acme-challenge/，ssl-redirect=false）
   ↓
Let's Encrypt 拉取 http://pv.zyjnck.cn/.well-known/acme-challenge/<token>
   ↓ 签发
master: scp 回证书 → kubectl create secret tls pv-kb-tls
```

## 三个绕不过去的坑

1. **必须有一条不跳转的 ingress**。带 TLS 的 host，ingress-nginx 对 80 端口的请求默认
   308 跳到 HTTPS；Let's Encrypt 的 HTTP-01 会跟随跳转，撞上自签证书直接判失败。
   所以 `/k8s/60-acme.yaml` 里那条 ingress 必须带 `ssl-redirect: "false"`。
   验证方式：`curl -H "Host: pv.zyjnck.cn" http://127.0.0.1/.well-known/acme-challenge/probe`
   要返回 200 且 `redirect=` 为空。

2. **挑战服务和 acme.sh 必须在同一个节点**。webroot 是 hostPath，master 带
   `node-role.kubernetes.io/control-plane: NoSchedule` 污点，所以 pod 固定到 slave2。
   而 slave2 只有 slave1 没有的外网——这点也决定了 certbot/acme.sh 的下载只能在 slave2 或 master 做。

3. **acme.sh 别用 `--install`**。它的安装脚本会 `cp acme.sh`（依赖当前目录），
   直接 `curl -o /root/.acme.sh/acme.sh` 再 `chmod +x` 最省事。

另外：镜像复用 `pv-kb:0.1.2`（里面就有 python），worker 上并没有 `python:3.11-slim`，
不用为这件事再分发一次基础镜像。

## 首次签发

```bash
# slave2（有外网）
curl -sL -o /root/.acme.sh/acme.sh https://gitee.com/neilpang/acme.sh/raw/master/acme.sh
chmod +x /root/.acme.sh/acme.sh && mkdir -p /root/acme-web
sh /root/.acme.sh/acme.sh --issue -d pv.zyjnck.cn -w /root/acme-web \
   --server letsencrypt --keylength 2048

# master
kubectl apply -f k8s/60-acme.yaml
ssh root@172.16.60.21 'sh /root/.acme.sh/acme.sh --install-cert -d pv.zyjnck.cn \
  --key-file /root/pv.key --fullchain-file /root/pv.crt --server letsencrypt'
scp root@172.16.60.21:/root/pv.crt /root/pv.crt
scp root@172.16.60.21:/root/pv.key /root/pv.key
kubectl -n pv-kb create secret tls pv-kb-tls --cert=/root/pv.crt --key=/root/pv.key \
  --dry-run=client -o yaml | kubectl apply -f -
```

Secret 一更新，ingress-nginx 自动重载，不用重启控制器。

## 自动续期

`tools/renew-cert.sh` 放在 master 的 `/root/pv-cert/renew.sh`，cron 每天 03:17 跑：

```
17 3 * * * /root/pv-cert/renew.sh >/dev/null 2>&1
```

acme.sh 自己判断是否进入续期窗口（ARI），没到期就是一次空跑。
续期的前提是**挑战 pod 一直活着**（`acme-web`，30MB 级别），删了就会续期失败，
所以它没有跟着业务一起收掉。

## 验签

```bash
echo | openssl s_client -connect 47.98.20.61:443 -servername pv.zyjnck.cn 2>/dev/null \
  | openssl x509 -noout -subject -issuer -enddate
# issuer=C = US, O = Let's Encrypt, CN = YR2

curl -s -o /dev/null -w "%{http_code} verify=%{ssl_verify_result}\n" https://pv.zyjnck.cn/
# 200 verify=0
```

## 注意

- **别把 `pv.zyjnck.cn` 的 A 记录改走 CDN 回源 80 后端**，除非同步调整挑战路径，否则续期会断。
- Let's Encrypt 对同一域名一周内重复签发有速率限制（5 次/周），调试时别反复 `--force`。
- 私钥在 `/root/pv.key`（master）与 `/root/.acme.sh/pv.zyjnck.cn/`（slave2），都只允许 root 读。
