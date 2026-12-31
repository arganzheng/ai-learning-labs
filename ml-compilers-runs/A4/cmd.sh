#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
LLVM_BIN=${LLVM_BIN:-/home/ubuntu/tools/llvm-23.1.1/bin}
run() {
  local name=$1
  shift
  "$@" >"$name.stdout.txt" 2>"$name.stderr.txt"
}
run clang-O0 "$LLVM_BIN/clang" -S -emit-llvm -O0 -Xclang -disable-O0-optnone -fno-discard-value-names -o sum.O0.ll sum.c
run print-changed "$LLVM_BIN/opt" -O2 -print-changed -S sum.O0.ll -o sum.opt-O2.ll
awk '/^\*\*\* IR Dump After .* \*\*\*$/ && !/ omitted because /' print-changed.stderr.txt >changed-pass-headers.txt
