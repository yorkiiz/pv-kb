#!/bin/bash
# 证书续期：放在 master 的 /root/pv-cert/renew.sh，由 cron 每天触发。
#
#   17 3 * * * /root/pv-cert/renew.sh >/dev/null 2>&1
#
# 由 master 驱动而不是 slave2 自己跑，是因为 kubectl 只在 master 上，
# 而 acme.sh 偏偏得跑在 slave2（挑战目录是 hostPath，pod 固定在那）。
# 脚本幂等：没到续期窗口时 acme.sh 空跑，Secret 重写同样的内容，无副作用。
set -e
S2=172.16.60.21
LOG=/root/pv-cert/renew.log

echo "=== $(date '+%F %T') 开始续期检查" >> $LOG

# 1. 让 acme.sh 判断是否进入续期窗口（ARI），需要挑战 pod 存活
ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=15 root@$S2 \
  'sh /root/.acme.sh/acme.sh --cron --server letsencrypt' >> $LOG 2>&1 \
  || echo "acme cron 返回非 0（多半天数没到，属正常）" >> $LOG

# 2. 导出证书文件（无论是否续期都重装一次，保证文件是最新的）
ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=15 root@$S2 \
  'sh /root/.acme.sh/acme.sh --install-cert -d pv.zyjnck.cn \
     --key-file /root/pv.key --fullchain-file /root/pv.crt --server letsencrypt' >> $LOG 2>&1

scp -o BatchMode=yes -o StrictHostKeyChecking=no -q root@$S2:/root/pv.crt /root/pv.crt
scp -o BatchMode=yes -o StrictHostKeyChecking=no -q root@$S2:/root/pv.key /root/pv.key

# 3. 更新 Secret：内容变了 ingress-nginx 会自动重载，不需要重启控制器
kubectl -n pv-kb create secret tls pv-kb-tls --cert=/root/pv.crt --key=/root/pv.key \
  --dry-run=client -o yaml | kubectl apply -f - >> $LOG 2>&1

echo "=== $(date '+%F %T') 完成，到期时间：$(openssl x509 -in /root/pv.crt -noout -enddate)" >> $LOG
