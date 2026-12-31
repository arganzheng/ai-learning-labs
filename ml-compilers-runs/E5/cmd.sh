#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ../E1/env.sh
TRITON_OPT=${TRITON_OPT:-/home/ubuntu/builds/triton-v3.8.0/build/bin/triton-opt}
LLVM_BIN=${LLVM_BIN:-/home/ubuntu/.triton/llvm/llvm-5f07f818-ubuntu-x64-1/bin}
"$TRITON_PYTHON" compile_reduce.py >compile.stdout.txt 2>compile.stderr.txt
"$TRITON_PYTHON" generate_layouts.py >generate.stdout.txt 2>generate.stderr.txt
for layout in blocked mma; do
  "$TRITON_OPT" "$layout.ttgir" --allocate-shared-memory-nv='compute-capability=80 ptx-version=88' \
    --convert-triton-gpu-to-llvm='compute-capability=80 ptx-version=88' --convert-nv-gpu-to-llvm \
    >"$layout.llvm.mlir" 2>"$layout.lower.stderr.txt"
  "$LLVM_BIN/mlir-translate" --mlir-to-llvmir "$layout.llvm.mlir" >"$layout.llir" 2>"$layout.translate.stderr.txt"
  "$LLVM_BIN/llc" -mtriple=nvptx64-nvidia-cuda -mcpu=sm_80 -mattr=+ptx88 "$layout.llir" -o - \
    >"$layout.ptx" 2>"$layout.llc.stderr.txt"
done
"$TRITON_PYTHON" count_reduce.py >counts.txt 2>counts.stderr.txt
