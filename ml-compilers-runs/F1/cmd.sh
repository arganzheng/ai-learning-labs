#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./env.sh
export TRITON_CACHE_DIR
TRITON_CACHE_DIR=$(mktemp -d "$HOME/triton-f1-cache.XXXXXXXX")
"$TRITON_PYTHON" cache_probe.py first same block unaligned >requests.stdout.txt 2>requests.stderr.txt
"$TRITON_PYTHON" cache_probe.py new-process >new-process.stdout.txt 2>new-process.stderr.txt
