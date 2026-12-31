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
run mem2reg "$LLVM_BIN/opt" -S -passes=mem2reg sum.O0.ll -o sum.mem2reg.ll
for level in O1 O2; do
  run "clang-$level" "$LLVM_BIN/clang" -S -emit-llvm "-$level" -fno-discard-value-names -o "sum.$level.ll" sum.c
done
run callee-clang "$LLVM_BIN/clang" -S -emit-llvm -O1 -Xclang -disable-llvm-passes -fno-discard-value-names -o sum-callee.frontend.ll sum-callee.c
run callee-mem2reg "$LLVM_BIN/opt" -S -passes=mem2reg sum-callee.frontend.ll -o sum-callee.mem2reg.ll
run inline-licm "$LLVM_BIN/opt" -S -print-changed -passes='cgscc(inline),function(loop-mssa(licm))' sum-callee.mem2reg.ll -o sum-callee.inline-licm.ll
run licm-only "$LLVM_BIN/opt" -S -print-changed -passes='loop-mssa(licm)' sum-callee.mem2reg.ll -o sum-callee.licm-only.ll
