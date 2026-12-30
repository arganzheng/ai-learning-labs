#!/usr/bin/env bash
# https://arganzheng.life/performance-regressions-bisection-and-prevention.html
D=results/$(date +%F); mkdir -p "$D"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv > "$D/gpu.csv"
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv > "$D/procs.csv"
docker image inspect --format '{{join .RepoDigests "\n"}}' "$IMAGE" > "$D/image.txt"
docker logs "$NAME" > "$D/serve.log" 2>&1
hostname > "$D/host.txt"
