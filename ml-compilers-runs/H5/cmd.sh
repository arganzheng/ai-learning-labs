#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ../F1/env.sh
export TRITON_ALWAYS_COMPILE=1 MLIR_ENABLE_DIAGNOSTICS=warnings,remarks
export TRITON_CACHE_DIR
TRITON_CACHE_DIR=$(mktemp -d "$HOME/triton-h5-cache.XXXXXXXX")
for mode in constant runtime; do
    "$TRITON_PYTHON" compile_stride.py "$mode" >"$mode.stdout.txt" 2>"$mode.stderr.txt"
done
{
    grep -c 'ttg.async_copy_global_to_local' constant.ttgir runtime.ttgir
    grep -Hi 'remark:' constant.stderr.txt runtime.stderr.txt || test "$?" -eq 1
} >counts.stdout.txt 2>counts.stderr.txt
