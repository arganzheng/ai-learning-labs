#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ../E1/env.sh
"$TRITON_PYTHON" ../E1/compile_matmul.py 3 matmul llir ptx >compile.stdout.txt 2>compile.stderr.txt
bash count_calls.sh >counts.txt 2>counts.stderr.txt
