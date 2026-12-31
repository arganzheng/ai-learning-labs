#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
LLVM_BIN=${LLVM_BIN:-/home/ubuntu/tools/llvm-23.1.1/bin}
run() {
  local name=$1
  shift
  "$@" >"$name.stdout.txt" 2>"$name.stderr.txt"
}
run licm "$LLVM_BIN/mlir-opt" --loop-invariant-code-motion licm-read-only.mlir
