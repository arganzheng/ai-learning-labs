#!/usr/bin/env bash
# bench.sh -- 两个共卡推理服务的压测与 OOM 隔离演练
# 用法: bench.sh <scheme: mig|hami|ts> <svc-a-url> <svc-b-url>
# 依赖: vllm bench（vllm/vllm-openai 镜像自带）或任意 OpenAI 兼容压测器；kubectl
set -euo pipefail
SCHEME=$1; A=$2; B=$3
MODEL=Qwen/Qwen2.5-3B-Instruct
OUT=results/$SCHEME; mkdir -p "$OUT"

bench() {  # bench <url> <tag> <concurrency> [extra vllm bench args...]
  local url=$1 tag=$2 conc=$3; shift 3
  vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
    --base-url "$url" --model "$MODEL" \
    --dataset-name random --random-input-len 512 --random-output-len 256 \
    --num-prompts 200 --max-concurrency "$conc" \
    --save-result --result-dir "$OUT" --result-filename "$tag.json" "$@"
}

echo "== phase 1: A alone (baseline)";      bench "$A" a-alone 16
echo "== phase 2: A + B concurrently";      bench "$A" a-shared 16 & bench "$B" b-shared 16; wait

echo "== phase 3: OOM drill inside B's container"
# vLLM 启动时就把 KV cache 预留完，运行期很少再分配；所以用一个显式的分配器在 B 的容器里
# 以 1 GiB 为步长吃显存直到失败，模拟"B 的显存越界"。分配器在后台跑，占满后保持 60 秒，
# 期间压 A：等它退出再压，显存已经还回去，测不到影响。
kubectl exec svc-b -- python3 -u -c '
import time, torch
xs = []
try:
    while True:
        xs.append(torch.empty(1 << 30, dtype=torch.uint8, device="cuda")); print(len(xs), "GiB")
except RuntimeError as e:
    print("allocator stopped:", str(e).splitlines()[0])
time.sleep(60)
' > "$OUT/drill.log" 2>&1 &
DRILL=$!
while kill -0 "$DRILL" 2>/dev/null && ! grep -q "allocator stopped" "$OUT/drill.log"; do sleep 1; done
echo "-- is A still serving while B holds the memory?"
curl -sf "$A/v1/models" >/dev/null && echo "A: alive" || echo "A: DEAD"
bench "$A" a-during-drill 16 --num-prompts 100 || echo "A failed under drill"   # 少发一些，争取在 60 秒内跑完
wait "$DRILL" || echo "drill process exited non-zero"
cat "$OUT/drill.log"
kubectl get pod -l 'app in (svc-a,svc-b)' -o wide
echo "-- last GPU-level error (Xid), from dcgm-exporter on the same node:"
NODE=$(kubectl get pod svc-a -o jsonpath='{.spec.nodeName}')
EXP=$(kubectl get pod -n gpu-operator -l app=nvidia-dcgm-exporter --field-selector "spec.nodeName=$NODE" -o name)
kubectl get --raw "/api/v1/namespaces/gpu-operator/pods/${EXP#pod/}:9400/proxy/metrics" | grep '^DCGM_FI_DEV_XID_ERROR' || echo none

echo "== phase 4: A after drill";             bench "$A" a-after 16
