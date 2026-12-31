#!/usr/bin/env bash
set -euo pipefail
binary=$1
expected=$2
input=$(realpath ../H1/regression.mlir)
"$binary" "$input" -tritongpu-remove-layout-conversions >run.stdout.mlir 2>run.stderr.txt
fc=0
"$LLVM_BIN/FileCheck" "$input" <run.stdout.mlir >filecheck.stdout.txt 2>filecheck.stderr.txt || fc=$?
printf '%s\n' "$fc" >filecheck.exit.txt
test "$fc" -eq "$expected"
if [[ -d "$H_BUILDS/lit/lit" ]]; then
    status=0
    LIT_USE_INTERNAL_SHELL=1 PYTHONPATH="$H_BUILDS/lit${PYTHONPATH:+:$PYTHONPATH}" "$TRITON_PYTHON" -c 'from lit.main import main; main()' \
        -v "$TRITON_BUILD/test/TritonGPU/remove-layout-conversions-backward-remat-reuse.mlir" >lit.stdout.txt 2>lit.stderr.txt || status=$?
    printf '%s\n' "$status" >lit.exit.txt
    test "$status" -eq "$expected"
    if [[ "$expected" -eq 0 ]]; then
        grep -q '^PASS: TRITON' lit.stdout.txt
    else
        grep -q '^FAIL: TRITON' lit.stdout.txt
    fi
fi
