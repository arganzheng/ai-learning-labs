#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ../E1/env.sh
ulimit -c 0
for arch in 90 100; do
  for ws in off on; do
    stem=sm${arch}-ws-${ws}
    rm -f "$stem".*.ttgir "$stem.ttgir" "$stem.ttir" "$stem.dump.txt" "$stem.dump.txt.gz"
    status=0
    { MLIR_ENABLE_DUMP=1 MLIR_DUMP_PATH="$PWD/$stem.dump.txt" "$TRITON_PYTHON" compile_tma.py "$arch" "$ws" "$stem" >"$stem.stdout.txt"; } 2>"$stem.stderr.txt" || status=$?
    printf '%s\n' "$status" >"$stem.exit.txt"
    if [[ -f "$stem.dump.txt" ]]; then
      compress_dump "$stem.dump.txt"
    fi
    "$TRITON_PYTHON" ../E2/extract_steps.py "$stem" >"$stem.steps.stdout.txt" 2>"$stem.steps.stderr.txt"
  done
done
