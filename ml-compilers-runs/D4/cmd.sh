#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
TRITON_OPT=${TRITON_OPT:-/home/ubuntu/builds/triton-v3.8.0/build/bin/triton-opt}
TRITON_PYTHON=${TRITON_PYTHON:-/home/ubuntu/venvs/triton/bin/python}
ulimit -c 0
"$TRITON_PYTHON" generate_inputs.py >generate.stdout.txt 2>generate.stderr.txt
for name in mma2_dot_41_f16 mma2_blocked_41_f16 mma2_dot_22_f16 mma3_blocked_41_f32_requested mma2_blocked_41_f32; do
  status=0
  { "$TRITON_OPT" "$name.mlir" --allocate-shared-memory --convert-triton-gpu-to-llvm=compute-capability=80 \
      >"$name.llvm.mlir"; } 2>"$name.stderr.txt" || status=$?
  printf '%s\n' "$status" >"$name.exit.txt"
  if [[ $status != 0 ]]; then
    exit "$status"
  fi
done
"$TRITON_PYTHON" count_instructions.py ./*.llvm.mlir >counts.txt 2>counts.stderr.txt
