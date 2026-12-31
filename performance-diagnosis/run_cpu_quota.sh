#!/usr/bin/env bash
# 三组：配额 2 核、配额 6 核、不限配额（对照：同样多的编译进程，去掉配额）。每组约 4 分钟。
set -euo pipefail
cd "$(dirname "$0")"
echo "# $(uname -r)  $(nproc) 核  $(docker --version)"
stat -fc 'cgroup: %T' /sys/fs/cgroup          # 要是 cgroup2fs
for cpus in 2 6 none; do
  limit=(); [ "$cpus" = none ] || limit=(--cpus="$cpus")
  if [ "$cpus" != none ] && [ "$cpus" -ge "$(nproc)" ]; then echo "## --cpus=$cpus 跳过：机器核数不够"; continue; fi
  echo; echo "## --cpus=$cpus"
  docker run --rm "${limit[@]}" -v "$PWD":/w:ro -w /w python:3.12-slim python cpu_quota_stall.py "$@"
done
