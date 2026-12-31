#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
LLVM_BIN=${LLVM_BIN:-/home/ubuntu/tools/llvm-23.1.1/bin}
"$LLVM_BIN/llc" -O2 -march=amdgcn -mcpu=gfx942 vadd_amd.ll -o - >vadd_amd.s 2>llc.stderr.txt
rg '^;[[:space:]]*(TotalNumSgprs|NumVgprs|ScratchSize|Occupancy):' vadd_amd.s >resource-usage.txt
