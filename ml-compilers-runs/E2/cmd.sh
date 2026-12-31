#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ../E1/env.sh
TRITON_OPT=${TRITON_OPT:-/home/ubuntu/builds/triton-v3.8.0/build/bin/triton-opt}
for dtype in i32 i16; do
  MLIR_ENABLE_DUMP=1 MLIR_DUMP_PATH="$PWD/$dtype.dump.txt" "$TRITON_PYTHON" compile_indirect.py "$dtype" >"$dtype.stdout.txt" 2>"$dtype.stderr.txt"
  compress_dump "$dtype.dump.txt"
  "$TRITON_PYTHON" extract_steps.py "$dtype" >"$dtype.steps.stdout.txt" 2>"$dtype.steps.stderr.txt"
  "$TRITON_OPT" "$dtype.scheduled.ttgir" -test-print-alignment -o /dev/null >"$dtype.axis.stdout.txt" 2>"$dtype.axis.stderr.txt"
done
