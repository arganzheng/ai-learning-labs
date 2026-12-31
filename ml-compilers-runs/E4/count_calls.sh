#!/usr/bin/env bash
set -euo pipefail
llvm_head=$(rg -o 'label %([0-9]+), label %[^,]+\.loopexit' matmul.llir | sed -E 's/label %([0-9]+),.*/\1/')
ptx_head=$(rg -o '^\$L[^:]+:.*Inner Loop Header' matmul.ptx | cut -d: -f1)
for format in llir ptx; do
  echo "=== $format ==="
  for phase in prologue loop epilogue; do
    if [[ $format == llir ]]; then
      input=$(awk -v block="$llvm_head" -v wanted="$phase" '
        BEGIN {phase="prologue"} $1 == block ":" {phase="loop"}
        /^[^ ]+\.loopexit:/ {phase="epilogue"} phase == wanted {print}
      ' matmul.llir)
      call="\\bcall\\b.*"
      bar='(@llvm\.nvvm\.barrier\.cta\.sync|bar\.sync)'
    else
      input=$(awk -v block="$ptx_head" -v wanted="$phase" '
        BEGIN {phase="prologue"} $1 == block ":" {phase="loop"}
        phase == wanted {print} phase == "loop" && $NF == block ";" && $0 ~ /bra/ {phase="epilogue"}
      ' matmul.ptx)
      call='^\s*(?:@!?%[[:alnum:]_]+\s+)?'
      bar='bar\.sync'
    fi
    test -n "$input"
    printf '%s\n' "$phase"
    for opcode in "$bar" 'shfl\.sync' 'mma\.sync' 'ldmatrix' 'cp\.async' 'cp\.async\.(ca|cg)\.' 'cp\.async\.commit' 'cp\.async\.wait'; do
      count=$(printf '%s\n' "$input" | { rg "$call$opcode" || [[ $? == 1 ]]; } | wc -l)
      printf '  %-45s %s\n' "$opcode" "$count"
    done
  done
done
