#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ../F1/env.sh
export TRITON_ALWAYS_COMPILE=1
export TRITON_CACHE_DIR
TRITON_CACHE_DIR=$(mktemp -d "$HOME/triton-f3-cache.XXXXXXXX")
"$TRITON_PYTHON" compile_amd.py >compile.stdout.txt 2>compile.stderr.txt
{
    awk '
        /^\.LBB[0-9]+_[0-9]+:/ { block = $1 }
        /^[[:space:]]+v_mfma_/ {
            if (!count[block]++) {
                order[++n] = block
                first[block] = NR
            }
            last[block] = NR
            total++
        }
        END {
            if (!total) exit 1
            for (i = 1; i <= n; i++) {
                b = order[i]
                printf "%s %d MFMA (lines %d–%d)\n", b, count[b], first[b], last[b]
            }
            printf "Total: %d MFMA\n", total
        }
    ' matmul.amdgcn
    grep -nE 'Inner Loop Header:|^[[:space:]]+s_cbranch' matmul.amdgcn
    grep -E '^#(blocked1?|mma|shared1?) =|ttg\.local_load|tt\.store' matmul.ttgir
} >mfma-report.stdout.txt 2>mfma-report.stderr.txt
