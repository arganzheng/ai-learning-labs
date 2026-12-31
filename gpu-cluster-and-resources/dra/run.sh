#!/usr/bin/env bash
# 在 kind 里用社区的示例驱动走一遍 DRA：选卡、切卡、GPU 与网卡成对。不需要 GPU。
# 依赖：docker、kind、kubectl、helm、jq。约需 4 GB 内存。
set -euo pipefail
cd "$(dirname "$0")"
NODE_IMAGE=${NODE_IMAGE:-kindest/node:v1.38.0}
DRIVER=${DRIVER:-v0.5.0}
CLUSTER=dra-lab
SRC=$(mktemp -d)
trap 'rm -rf "$SRC"' EXIT
say() { printf '\n### %s\n' "$*"; }
run() { printf '$ %s\n' "$*"; "$@"; }

driver() {  # driver <profile> [helm 参数…]：装或重装一个 profile，等它发布设备
  local p=$1; shift
  helm upgrade -i "dra-$p" "$SRC/deployments/helm/dra-example-driver" -n "dra-$p" --create-namespace \
    --set deviceProfile="$p" --set fullnameOverride="dra-$p" --wait --timeout 3m "$@" >/dev/null
  kubectl -n "dra-$p" rollout restart daemonset >/dev/null
  kubectl -n "dra-$p" rollout status daemonset --timeout=3m >/dev/null
  until kubectl get resourceslice -o json | jq -e --arg d "$p.example.com" \
    '[.items[] | select(.spec.driver == $d and .spec.devices)] | length > 0' >/dev/null; do sleep 1; done
  sleep 5  # 重装时等新的设备清单换掉旧的
}
slices() { kubectl get resourceslice -o json | jq -r --arg d "$1" '
  .items[] | select(.spec.driver == $d and .spec.devices) | .spec.devices[] |
  [.name, .capacity.memory.value // "-", .attributes["resource.kubernetes.io/pcieRoot"].string // "-"] | @tsv'; }
alloc() { kubectl get resourceclaim -o json | jq -r '
  .items[] | [.status.reservedFor[0].name // "-", ([.status.allocation.devices.results[]? |
  "\(.request) → \(.device)" + (if .consumedCapacity then " \(.consumedCapacity|tojson)" else "" end)] | join("; "))] | @tsv' | sort; }
ready() { kubectl wait "$@" --for=condition=Ready --timeout=2m >/dev/null; }
pending() { sleep 8; kubectl get pod "$1" --no-headers | awk '{print $1, $3}'
  kubectl get events --field-selector involvedObject.name="$1",reason=FailedScheduling -o json | jq -r '.items[-1].message // .items[-1].note'; }
clean() { kubectl delete pod --all --wait >/dev/null; kubectl delete resourceclaimtemplate --all >/dev/null; sleep 3; }

git -c advice.detachedHead=false clone -q --depth 1 -b "$DRIVER" https://github.com/kubernetes-sigs/dra-example-driver "$SRC"
kind create cluster --name "$CLUSTER" --image "$NODE_IMAGE" --config kind.yaml --wait 3m
run kubectl get nodes

say "0 驱动发布了什么：4 张模拟 GPU"
driver gpu --set kubeletPlugin.numDevices=4 --set deviceClass.extendedResourceName=example.com/gpu \
  --set gpuPublishPCIeRoot=true --set-string 'pcieRoots=pci0000:00\,pci0000:20\,pci0000:80\,pci0000:a0'
slices gpu.example.com
kubectl get resourceslice -o json | jq '[.items[]|select(.spec.driver=="gpu.example.com")][0].spec | .devices |= .[:1]'

say "1 按显存选卡：不小于 40Gi"
kubectl apply -f 1-select.yaml; ready pod/pick-40gi
alloc; kubectl logs pick-40gi
kubectl get resourceclaim -o json | jq '.items[0].status'
say "1 改成 200Gi：没有卡满足"
kubectl apply -f 1-select-200gi.yaml; pending pick-200gi; clean

say "2 firstAvailable：第一选择没有，落到第二选择"
kubectl apply -f 2-first-available.yaml; ready pod/fallback; alloc; clean

say "3 老写法 example.com/gpu: 1 走 DRA"
kubectl apply -f 3-extended-resource.yaml; ready pod/old-style
kubectl get resourceclaim; kubectl get pod old-style -o json | jq .status.extendedResourceClaimStatus
kubectl get node "$CLUSTER-worker" -o json | jq .status.allocatable; clean

say "6 GPU 与网卡：装上模拟网卡，PCIe 根的次序和 GPU 相反"
driver net --set kubeletPlugin.numDevices=4 --set netPublishPCIeRoot=true \
  --set-string 'pcieRoots=pci0000:a0\,pci0000:80\,pci0000:20\,pci0000:00'
slices gpu.example.com; slices net.example.com
kubectl apply -f 6-pair-free.yaml; ready pod/pair-free; alloc; clean
kubectl apply -f 6-pair-aligned.yaml; ready pod/pair-aligned; alloc; clean

say "4 切卡：一张 80Gi 的卡，可以整张给，也可以切成两个 40Gi"
driver gpu --set kubeletPlugin.numDevices=1 --set kubeletPlugin.gpuPartitions=2
slices gpu.example.com
kubectl get resourceslice -o json | jq '[.items[]|select(.spec.driver=="gpu.example.com")|.spec|{sharedCounters,devices:[.devices[]?|{name,consumesCounters}]}]'
kubectl apply -f 4-partition-half.yaml; ready pod/half-card; alloc
kubectl apply -f 4-partition-full.yaml; pending full-card
kubectl delete pod half-card >/dev/null; ready pod/full-card; echo "half-card 删掉之后："; alloc; clean

say "5 按容量分：一张 80Gi 的卡，三个 Pod 各要 30Gi"
driver gpu --set kubeletPlugin.numDevices=1 --set kubeletPlugin.gpuPartitions=0 --set gpuAllowMultipleAllocations=true
kubectl apply -f 5-capacity.yaml; sleep 25; kubectl get pods; alloc
p=$(kubectl get pod -o json | jq -r '.items[]|select(.status.phase=="Pending")|.metadata.name'); pending "$p"; clean

say "清理"
kind delete cluster --name "$CLUSTER"
