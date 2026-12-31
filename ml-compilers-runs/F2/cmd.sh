#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ../F1/env.sh
run=$(mktemp -d "$HOME/triton-f2.XXXXXXXX")
export TRITON_CACHE_DIR="$run/cache"
export TRITON_DUMP_DIR="$run/dump"
export TRITON_OVERRIDE_DIR="$run/override"
status=0
TRITON_KERNEL_DUMP=1 "$TRITON_PYTHON" override_probe.py dump >dump.stdout.txt 2>dump.stderr.txt || status=$?
printf '%s\n' "$status" >dump.exit.txt
"$TRITON_PYTHON" override_probe.py baseline >baseline.stdout.txt 2>baseline.stderr.txt
"$TRITON_PYTHON" edit_dump.py >edit.stdout.txt 2>edit.stderr.txt
TRITON_KERNEL_OVERRIDE=1 "$TRITON_PYTHON" override_probe.py warm >warm.stdout.txt 2>warm.stderr.txt
TRITON_KERNEL_OVERRIDE=1 TRITON_ALWAYS_COMPILE=1 "$TRITON_PYTHON" override_probe.py forced >forced.stdout.txt 2>forced.stderr.txt
{
    cmp baseline.ptx warm.ptx
    printf 'Baseline and warm PTX are identical.\n'
    grep -cE '^[[:space:]]+add\.f32[[:space:]]' baseline.ptx warm.ptx
    grep -cE '^[[:space:]]+sub\.f32[[:space:]]' forced.ptx
} >verification.stdout.txt 2>verification.stderr.txt
