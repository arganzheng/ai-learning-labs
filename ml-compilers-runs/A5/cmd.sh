#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
LLVM_BIN=${LLVM_BIN:-/home/ubuntu/tools/llvm-23.1.1/bin}
run() {
  local name=$1
  shift
  "$@" >"$name.stdout.txt" 2>"$name.stderr.txt"
}
for name in vadd vadd-align16 vadd-align4 inline-asm; do
  run "$name" "$LLVM_BIN/llc" -O2 -march=nvptx64 -mcpu=sm_80 -mattr=+ptx80 "$name.ll" -o "$name.ptx"
done

for f in vadd.ptx vadd-align16.ptx vadd-align4.ptx; do
  printf '%s\n' "$f"
  awk '$1 ~ /^(ld|st)\.global\./ { count[$1]++ } END { for (op in count) print count[op], op }' "$f" | sort -k2
done >memory-op-counts.txt
