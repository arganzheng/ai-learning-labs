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
run pipeline "$LLVM_BIN/opt" -passes='default<O2>' -print-pipeline-passes /dev/null -disable-output
run print-after-all "$LLVM_BIN/opt" -O2 -print-after-all sum.O0.ll -disable-output

{
  printf 'Comma-separated pipeline entries (P02 convention): '
  awk -F, '{print NF}' pipeline.stdout.txt
  printf 'IR Dump After headers: '
  rg -c '^; \*\*\* IR Dump After ' print-after-all.stderr.txt
} >counts.txt
