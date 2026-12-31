#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
TRITON_PYTHON=${TRITON_PYTHON:-/home/ubuntu/venvs/triton/bin/python}
export TRITON_PTXAS_PATH="$PWD/../C1/ptxas"
export TRITON_ALWAYS_COMPILE=1
export PYTHONDONTWRITEBYTECODE=1
for mode in marked unmarked; do
  "$TRITON_PYTHON" compile_vector.py "$mode" >"$mode.compile.stdout.txt" 2>"$mode.compile.stderr.txt"
done
{
  for mode in marked unmarked; do
    printf '\n=== %s ===\n' "$mode"
    rg -n '^#[^ ]+ = #ttg\.blocked|\btt\.load\b' "vector-$mode.ttgir"
    rg -o '\bld\.global\.[[:alnum:].]+' "vector-$mode.ptx" | sort | uniq -c
  done
} >load-counts.txt 2>load-counts.stderr.txt
