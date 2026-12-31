#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
TRITON_PYTHON=${TRITON_PYTHON:-/home/ubuntu/venvs/triton/bin/python}
TRITON_TENSOR_LAYOUT=${TRITON_TENSOR_LAYOUT:-/home/ubuntu/builds/triton-v3.8.0/build/bin/triton-tensor-layout}
export TRITON_PTXAS_PATH="$PWD/../C1/ptxas"
export TRITON_ALWAYS_COMPILE=1
export PYTHONDONTWRITEBYTECODE=1
MLIR_ENABLE_DUMP=1 MLIR_DUMP_PATH="$PWD/ir-dump.txt" "$TRITON_PYTHON" compile_matmul.py >compile.stdout.txt 2>compile.stderr.txt
if (( $(wc -c < ir-dump.txt) > 5000000 )); then
  gzip -n -f ir-dump.txt
  dump=ir-dump.txt.gz
else
  rm -f ir-dump.txt.gz
  dump=ir-dump.txt
fi
"$TRITON_PYTHON" summarize_passes.py "$dump" "$TRITON_TENSOR_LAYOUT" >layout-counts.txt 2>layout-counts.stderr.txt
if (( $(wc -c < coalesce-hardware-maps.txt) > 5000000 )); then
  gzip -n -f coalesce-hardware-maps.txt
else
  rm -f coalesce-hardware-maps.txt.gz
fi
