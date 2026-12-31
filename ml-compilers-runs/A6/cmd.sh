#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
LLVM_BIN=${LLVM_BIN:-/home/ubuntu/tools/llvm-23.1.1/bin}
run() {
  local name=$1
  shift
  "$@" >"$name.stdout.txt" 2>"$name.stderr.txt"
}
run roundtrip "$LLVM_BIN/opt" -S -passes=verify exchange.ll -o exchange.verified.ll
run exchange "$LLVM_BIN/llc" -O2 -march=nvptx64 -mcpu=sm_80 -mattr=+ptx80 exchange.ll -o exchange.ptx
