#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
LLVM_BIN=${LLVM_BIN:-/home/ubuntu/tools/llvm-23.1.1/bin}
run() {
  local name=$1
  shift
  "$@" >"$name.stdout.txt" 2>"$name.stderr.txt"
}
status=0
for pair in fold:instcombine cse:early-cse dce:dce 'licm:loop-mssa(licm)' inline:inline,instcombine; do
  name=${pair%%:*}
  run "$name" "$LLVM_BIN/opt" -S "-passes=${pair#*:}" "$name.ll" || status=1
done
exit "$status"
