#!/usr/bin/env bash
# https://arganzheng.life/performance-regressions-bisection-and-prevention.html
set -euo pipefail
OLD=vllm/vllm-openai:v0.19.0
NEW=vllm/vllm-openai:v0.27.1
MODEL=BAAI/bge-m3
mkdir -p results

run() {   # run <old|new> <镜像> <第几轮>
  docker run -d --rm --name ab --gpus '"device=0"' --ipc=host -p 8000:8000 \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    "$2" "$MODEL" --gpu-memory-utilization 0.5 >/dev/null
  until curl -sf localhost:8000/health >/dev/null; do
    docker inspect ab >/dev/null || exit 1        # 容器已经退出
    sleep 2
  done
  nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv \
    > "results/$1-$3.gpu.csv"                      # 记下同卡还有谁
  vllm bench serve --backend openai-embeddings --endpoint /v1/embeddings \
    --model "$MODEL" --dataset-name random --random-input-len 256 \
    --random-batch-size 32 --num-prompts 8192 --max-concurrency 64 \
    --num-warmups 128 --seed "$3" \
    --save-result --result-dir results --result-filename "$1-$3.json"
  docker stop ab >/dev/null
  while docker inspect ab >/dev/null 2>&1; do sleep 1; done
}

for i in 1 2 3 4 5; do
  if (( i % 2 )); then run old "$OLD" "$i"; run new "$NEW" "$i"
  else                 run new "$NEW" "$i"; run old "$OLD" "$i"; fi
done
for v in old new; do
  jq -r '.request_throughput * 32' results/$v-*.json | paste -sd, -
done
