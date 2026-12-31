#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./env.sh
for n in 1 2 3 4; do
  stem=stages-$n
  MLIR_ENABLE_DUMP=1 MLIR_DUMP_PATH="$PWD/$stem.dump.txt" "$TRITON_PYTHON" compile_matmul.py "$n" "$stem" ttir ttgir >"$stem.stdout.txt" 2>"$stem.stderr.txt"
  compress_dump "$stem.dump.txt"
done
"$TRITON_PYTHON" pipeline_report.py >pipeline-report.txt 2>pipeline-report.stderr.txt
