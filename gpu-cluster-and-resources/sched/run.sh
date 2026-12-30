#!/usr/bin/env bash
# 两个团队各 16 卡，A 交一个 32 卡任务：原生调度器、原生 PodGroup、Kueue、Volcano 各会怎样。
# GPU 数是假报的，训练用 CPU。依赖：docker、kind、kubectl、helm、jq。
set -uo pipefail   # 不用 -e：某一步超时也接着跑，最后统一报失败
FAILED=0
cd "$(dirname "$0")"
NODE_IMAGE=${NODE_IMAGE:-kindest/node:v1.38.0}
TRAINER=${TRAINER:-v2.4.0} KUEUE=${KUEUE:-v0.21.2} VOLCANO=${VOLCANO:-1.16.1}
CLUSTER=sched-lab
say() { printf '\n### %s\n' "$*"; }
run() { printf '$ %s\n' "$*"; "$@"; }
until_ok() { local n=$1; shift; for _ in $(seq "$n"); do if "$@" >/dev/null 2>&1; then return 0; fi; sleep 1; done; echo "超时：$*"; FAILED=1; return 1; }
pods() { run kubectl -n "$1" get pods -o custom-columns=NAME:.metadata.name,STATUS:.status.phase,NODE:.spec.nodeName --sort-by=.metadata.name; }
running() { [ "$(kubectl -n "$1" get pods --no-headers 2>/dev/null | grep -c Running)" = "$2" ]; }
used() { kubectl get pods -A -o json | jq -r '[.items[] | select(.spec.nodeName and .status.phase == "Running") |
  .spec.containers[].resources.limits["nvidia.com/gpu"] // "0" | tonumber] | "已占用 \(add // 0) / 32 张卡"'; }
conds() { kubectl -n "$1" get workloads.kueue.x-k8s.io -o json | jq -r '.items[] | .metadata.name as $n |
  .status.conditions[]? | "\($n)  \(.type)=\(.status)  \(.reason)  \(.message)"'; }
usage() { kubectl get clusterqueue -o json | jq -r '.items[] | .metadata.name as $n | .status.flavorsUsage[]?.resources[] |
  select(.name == "nvidia.com/gpu") | "\($n)  已用 \(.total)  其中借入 \(.borrowed // 0)"'; }
pgs() { run kubectl -n "$1" get podgroups.scheduling.volcano.sh -o custom-columns=NAME:.metadata.name,PHASE:.status.phase,MINMEMBER:.spec.minMember; }
pgwhy() { kubectl -n "$1" get podgroups.scheduling.volcano.sh -o json | jq -r '.items[].status.conditions[-1]? | "condition  \(.type)  \(.reason)  \(.message)"'
  kubectl -n "$1" get events -o json | jq -r '[.items[] | select(.involvedObject.kind == "PodGroup")] | unique_by(.message)[] | "event  \(.reason)  \(.message)"' | tail -4; }
phase() { [ "$(kubectl -n "$1" get podgroups.scheduling.volcano.sh -o jsonpath='{.items[0].status.phase}')" = "$2" ]; }
vconf() { kubectl apply --server-side --force-conflicts -f "$1" >/dev/null
  kubectl -n volcano-system rollout restart deploy/volcano-scheduler >/dev/null
  kubectl -n volcano-system rollout status deploy/volcano-scheduler --timeout=3m >/dev/null; sleep 20; }

docker build -q -t sched-lab/ddp:1 . >/dev/null || exit 1
kind create cluster --name "$CLUSTER" --image "$NODE_IMAGE" --config kind.yaml --wait 5m || exit 1
kind load docker-image sched-lab/ddp:1 --name "$CLUSTER" >/dev/null 2>&1
kubectl wait node --all --for=condition=Ready --timeout=3m >/dev/null
i=0; for n in $(kubectl get nodes -o name | grep worker | sort); do
  kubectl patch "$n" --subresource=status --type=json -p '[{"op":"add","path":"/status/capacity/nvidia.com~1gpu","value":"8"}]' >/dev/null
  kubectl label "$n" nvidia.com/gpu.present=true cloud.provider.com/topology-rack=r$((i / 2 + 1)) >/dev/null; i=$((i + 1))
done; sleep 15
say "0 4 台机器，每台 8 张（假）GPU，两台一个 rack"
run kubectl get nodes -l nvidia.com/gpu.present=true -o 'custom-columns=NAME:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu,RACK:.metadata.labels.cloud\.provider\.com/topology-rack'

say "1 原生调度器：J 要 4 × 8 卡，只有 3 台空机；K 要 1 × 8 卡，后提交"
kubectl apply -f native/fragment.yaml; kubectl wait pod/fragment --for=condition=Ready --timeout=2m >/dev/null
kubectl apply -f native/j.yaml; until_ok 60 running default 4; kubectl apply -f native/k.yaml; sleep 10
pods default; used
kubectl get events --field-selector reason=FailedScheduling -o json | jq -r '.items[-1] | .message // .note'
kubectl delete job j k --wait >/dev/null; until_ok 60 running default 1

say "2 原生 PodGroup：同样的 J 和 K"
kubectl apply -f native/j-gang.yaml; sleep 10; kubectl apply -f native/k.yaml; until_ok 60 running default 2
pods default; used
kubectl get podgroups.v1beta1.scheduling.k8s.io j-gang -o json | jq .status
say "2 删掉碎片和 K，4 台都空出来"
kubectl delete pod/fragment job/k --wait >/dev/null; until_ok 120 running default 4; pods default
kubectl delete -f native/j-gang.yaml --wait >/dev/null; until_ok 60 running default 0
say "2 拓扑约束：rack r1 里有一台不空，2 个 Pod 只能去 r2"
kubectl apply -f native/fragment.yaml; kubectl wait pod/fragment --for=condition=Ready --timeout=2m >/dev/null
kubectl apply -f native/rack-gang.yaml; until_ok 60 running default 3; pods default
kubectl delete -f native/rack-gang.yaml -f native/fragment.yaml --wait >/dev/null

say "3 Kueue：装 Trainer $TRAINER 与 Kueue $KUEUE"
kubectl apply -f namespaces.yaml >/dev/null
kubectl apply --server-side -k "https://github.com/kubeflow/trainer.git/manifests/overlays/manager?ref=$TRAINER" >/dev/null
kubectl -n kubeflow-system wait deploy --all --for=condition=Available --timeout=5m >/dev/null
until_ok 60 kubectl apply --server-side -k "https://github.com/kubeflow/trainer.git/manifests/overlays/runtimes?ref=$TRAINER"
kubectl apply --server-side -f "https://github.com/kubernetes-sigs/kueue/releases/download/$KUEUE/manifests.yaml" >/dev/null
kubectl -n kueue-system wait deploy --all --for=condition=Available --timeout=5m >/dev/null
until_ok 90 kubectl apply -f kueue/queues.yaml
say "3 A 提交 32 卡的 T：自己 16 + 借 B 的 16"
until_ok 60 kubectl apply -f kueue/t.yaml
until_ok 180 running team-a 4; sleep 15
run kubectl -n team-a get workloads.kueue.x-k8s.io
pods team-a; usage
kubectl -n team-a get trainjob t -o json | jq -c '{suspend: .spec.suspend, runtimePatches: .spec.runtimePatches}'
kubectl -n team-a logs -l batch.kubernetes.io/job-completion-index=0 -c node --tail=5
say "3 B 提交 16 卡的 b，reclaimWithinCohort 是默认的 Never：B 等"
kubectl apply -f kueue/b.yaml; sleep 15
run kubectl -n team-b get workloads.kueue.x-k8s.io
conds team-b; kubectl -n team-b get trainjob b -o jsonpath='suspend={.spec.suspend}{"\n"}'; kubectl -n team-b get pods; usage
say "3 把 B 的 reclaimWithinCohort 改成 Any：T 整个被收回"
run kubectl patch clusterqueue team-b --type=merge -p '{"spec":{"preemption":{"reclaimWithinCohort":"Any"}}}'
until_ok 180 running team-b 2; sleep 3
conds team-a; kubectl -n team-a get trainjob t -o jsonpath='suspend={.spec.suspend}{"\n"}'; kubectl -n team-a get pods; pods team-b; usage
say "3 b 跑完，T 重新准入"
until_ok 300 running team-a 4; run kubectl -n team-a get workloads.kueue.x-k8s.io; run kubectl -n team-b get workloads.kueue.x-k8s.io; usage
kubectl -n team-a delete trainjob t --wait >/dev/null; kubectl -n team-b delete trainjob b --wait >/dev/null
kubectl delete -f kueue/queues.yaml --wait --timeout=60s >/dev/null || true
kubectl delete -f "https://github.com/kubernetes-sigs/kueue/releases/download/$KUEUE/manifests.yaml" --wait=false >/dev/null || true
sleep 20

minres() { kubectl -n "$1" get podgroups.scheduling.volcano.sh -o json | jq -c '.items[].spec.minResources'; }
vreset() { kubectl -n team-a delete vcjob --all --wait >/dev/null; kubectl -n team-b delete vcjob --all --wait >/dev/null
  until_ok 90 sh -c '[ -z "$(kubectl get pods -A -l volcano.sh/job-name -o name)" ]'; }
vstart() { kubectl apply -f volcano/t.yaml >/dev/null; until_ok 180 running team-a 4; sleep 5; }

say "4 Volcano $VOLCANO：默认配置，只把 proportion 换成 capacity"
helm repo add volcano-sh https://volcano-sh.github.io/helm-charts >/dev/null
helm install volcano volcano-sh/volcano --version "$VOLCANO" -n volcano-system --create-namespace --wait --timeout 5m >/dev/null
vconf volcano/conf-1-default.yaml
until_ok 60 kubectl apply -f volcano/queues.yaml
until_ok 60 kubectl apply -f volcano/t.yaml; vstart
pgs team-a; pods team-a; kubectl -n team-a logs t-master-0 --tail=5
say "4.1 b 的模板只写 limits：minResources 里没有 GPU，入队检查放行"
grep -v 'minResources 只看' volcano/b.yaml | kubectl apply -f -; sleep 15
minres team-b; pgs team-b; pods team-b
kubectl -n team-b delete vcjob b --wait >/dev/null; sleep 5
say "4.2 requests 也写上：32 x 1.2 - 32 = 6.4 < 16，b 停在 Pending，没有 Pod"
kubectl apply -f volcano/b.yaml; sleep 20
minres team-b; pgs team-b; pgwhy team-b; kubectl -n team-b get pods
vreset
say "4.3 加 reclaim，overcommit-factor 1.5：T 被拆掉 2 个 Pod"
vconf volcano/conf-2-reclaim.yaml; vstart; kubectl apply -f volcano/b.yaml
until_ok 90 running team-b 2; pods team-b; pods team-a; used
echo "--- 40 秒后"; sleep 40; kubectl -n team-a get pods; pgs team-a
kubectl -n team-a get vcjob t -o json | jq -c '{phase: .status.state.phase, retryCount: .status.retryCount, version: .status.version}'
vreset
say "4.4 还是 reclaim，但所有插件放在同一层 tier：动不了 T，b 一直 Inqueue"
vconf volcano/conf-3-reclaim-one-tier.yaml; vstart; kubectl apply -f volcano/b.yaml; sleep 40
pgs team-b; pods team-b; pods team-a
vreset
say "4.5 换成 gangreclaim：T 整个被驱逐"
vconf volcano/conf-4-gangreclaim.yaml; vstart; kubectl apply -f volcano/b.yaml
until_ok 90 running team-b 2; pods team-b; pods team-a; used
echo "--- 40 秒后"; sleep 40; kubectl -n team-a get pods; pgs team-a

say "清理"
kind delete cluster --name "$CLUSTER"
exit $FAILED
