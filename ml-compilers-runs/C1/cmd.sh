#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
TRITON_PYTHON=${TRITON_PYTHON:-/home/ubuntu/venvs/triton/bin/python}
export TRITON_PTXAS_PATH="$PWD/../C1/ptxas"
export TRITON_ALWAYS_COMPILE=1
export PYTHONDONTWRITEBYTECODE=1
"$TRITON_PYTHON" compile_matmul.py >compile.stdout.txt 2>compile.stderr.txt
"$TRITON_PYTHON" select_ir_lines.py matmul_kernel.source matmul_kernel.ttir >source-lines.txt 2>source-lines.stderr.txt
