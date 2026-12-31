#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
LLVM_BIN=${LLVM_BIN:-/home/ubuntu/tools/llvm-23.1.1/bin}
run() {
  local name=$1
  shift
  "$@" >"$name.stdout.txt" 2>"$name.stderr.txt"
}
opt=$LLVM_BIN/mlir-opt
translate=$LLVM_BIN/mlir-translate
lib=$LLVM_BIN/../lib

run sum-generic "$opt" --mlir-print-op-generic sum.mlir
run sum-cf "$opt" --convert-scf-to-cf sum.mlir
run licm-with-store "$opt" --loop-invariant-code-motion licm-with-store.mlir

pipeline='builtin.module(func.func(sccp,canonicalize,cse))'
run nested-pipeline "$opt" --pass-pipeline="$pipeline" sccp.mlir
run nested-pipeline-print "$opt" --pass-pipeline="$pipeline" --mlir-print-ir-after-all sccp.mlir
run nested-pipeline-timing "$opt" --pass-pipeline="$pipeline" --mlir-timing sccp.mlir
run canonicalize-cse "$opt" --canonicalize --cse canonicalize.mlir
run sccp-canonicalize "$opt" --sccp --canonicalize sccp.mlir

run mm-partial "$opt" --convert-linalg-to-loops --convert-arith-to-llvm mm.mlir -o mm.partial.mlir
status=0
run partial-translate "$translate" --mlir-to-llvmir mm.partial.mlir || status=$?
printf 'mlir-translate on partial IR exit status: %s\n' "$status" >partial-translate.status.txt
run mm-loops "$opt" --convert-linalg-to-loops mm.mlir -o mm.loops.mlir
run mm-cf "$opt" --convert-scf-to-cf mm.loops.mlir -o mm.cf.mlir
run mm-llvm "$opt" --convert-to-llvm --reconcile-unrealized-casts mm.cf.mlir -o mm.llvm.mlir
run mm-translate "$translate" --mlir-to-llvmir mm.llvm.mlir -o mm.ll

run mm-run-lower "$opt" mm_run.mlir --convert-linalg-to-loops --convert-scf-to-cf --convert-to-llvm --reconcile-unrealized-casts -o mm_llvm.mlir
run mm-run-translate "$translate" --mlir-to-llvmir mm_llvm.mlir -o mm_run.ll
run mm-run "$LLVM_BIN/mlir-runner" mm_llvm.mlir -e main -entry-point-result=void \
  -shared-libs="$lib/libmlir_runner_utils.so" -shared-libs="$lib/libmlir_c_runner_utils.so"
wc -l mm.ll mm_run.ll >llvm-line-counts.txt
