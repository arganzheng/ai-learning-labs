#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONDONTWRITEBYTECODE=1
"${TVM_PYTHON:-$HOME/venvs/tvm/bin/python}" inspect_module.py >run.stdout.txt 2>run.stderr.txt
