#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ../E1/env.sh
TRITON_OPT=${TRITON_OPT:-/home/ubuntu/builds/triton-v3.8.0/build/bin/triton-opt}
"$TRITON_PYTHON" generate_membar.py >generate.stdout.txt 2>generate.stderr.txt
for name in distinct alias reused; do
  "$TRITON_OPT" "$name.mlir" --allocate-shared-memory -test-print-membar \
    >"$name.membar.mlir" 2>"$name.membar.stderr.txt"
  rg -n 'ttg.barrier|allocation.offset|ttg.memdesc_index|ttg.local_(load|store)' "$name.membar.mlir" \
    >"$name.sequence.txt" 2>"$name.sequence.stderr.txt"
done
