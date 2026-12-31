#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
TRITON_OPT=${TRITON_OPT:-/home/ubuntu/builds/triton-v3.8.0/build/bin/triton-opt}
for stem in vector-marked vector-unmarked matmul_kernel; do
  "$TRITON_OPT" "$stem.ttir" -test-print-alignment -o /dev/null >"$stem.stdout.txt" 2>"$stem.stderr.txt"
done
