#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
LLVM_BIN=${LLVM_BIN:-/home/ubuntu/tools/llvm-23.1.1/bin}
run() {
  local name=$1
  shift
  "$@" >"$name.stdout.txt" 2>"$name.stderr.txt"
}
BUILD_DIR=${BUILD_DIR:-"$HOME/tools/ml-compilers-b3-build"}
llvm_root=$(cd -- "$LLVM_BIN/.." && pwd)
run configure cmake -S . -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$llvm_root/bin/clang++" \
  -DMLIR_DIR="$llvm_root/lib/cmake/mlir"
run build cmake --build "$BUILD_DIR"

opt=$llvm_root/bin/mlir-opt
run sum-walk "$opt" --load-pass-plugin="$BUILD_DIR/libMulToShiftWalk.so" \
  --pass-pipeline='builtin.module(toy-mul-to-shift-walk)' sum.mlir
run sum-pattern "$opt" --load-pass-plugin="$BUILD_DIR/libMulToShift.so" \
  --pass-pipeline='builtin.module(toy-mul-to-shift)' sum.mlir
run post-pattern "$opt" --load-pass-plugin="$BUILD_DIR/libMulToShift.so" \
  --pass-pipeline='builtin.module(toy-mul-to-shift)' t.mlir
