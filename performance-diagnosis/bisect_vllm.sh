#!/usr/bin/env bash
# https://arganzheng.life/performance-regressions-bisection-and-prevention.html
# 用法：git bisect run ./bisect_vllm.sh <旧版本用同一个 measure 测出的几次结果，逗号分隔>
set -o pipefail
OLD=$1; HERE=$HOME/bisect; C=$(git rev-parse HEAD)
rm -rf "$HERE/venv"; uv venv -q "$HERE/venv" || exit 125
VIRTUAL_ENV=$HERE/venv uv pip install -q vllm --torch-backend=auto \
  --extra-index-url "https://wheels.vllm.ai/$C" || exit 125      # 没有安装包：跳过

cd "$HERE"                                    # 离开仓库目录，避免导入源码里的 vllm
venv/bin/python -c 'import vllm, torch; print(vllm.__version__, torch.__version__)' \
  | tee -a versions.txt || exit 125

measure() {                                   # 启动一次服务，测一次，输出一个数
  venv/bin/vllm serve BAAI/bge-m3 --gpu-memory-utilization 0.5 > serve.log 2>&1 &
  local pid=$!
  for _ in $(seq 300); do
    curl -sf localhost:8000/health >/dev/null && break
    kill -0 $pid 2>/dev/null || return 1
    sleep 2
  done
  client/bin/vllm bench serve --backend openai-embeddings --endpoint /v1/embeddings \
    --model BAAI/bge-m3 --dataset-name random --random-input-len 256 \
    --random-batch-size 32 --num-prompts 8192 --max-concurrency 64 \
    --num-warmups 128 --seed "$1" \
    --save-result --result-filename r.json >/dev/null
  local rc=$?
  kill $pid; wait $pid
  [ $rc -eq 0 ] && jq -r '.request_throughput * 32' r.json   # 每个请求 32 条，换算成条/秒
}

vals=""
for i in 1 2 3 4 5 6 7 8 9; do
  v=$(measure "$i") || exit 125
  vals="${vals:+$vals,}$v"
  [ "$i" -lt 3 ] && continue
  out=$(python3 compare.py "$OLD" "$vals"); rc=$?; echo "$out"
  [ -z "$out" ] && exit 125                   # compare.py 自己出错时退出码也是 1，不能当成「慢」
  [ $rc -ne 125 ] && exit $rc                 # 已经分得出来，不再加测
done
exit 125
