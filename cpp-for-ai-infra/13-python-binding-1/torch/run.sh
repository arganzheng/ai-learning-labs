#!/usr/bin/env bash
# 需要 torch==2.14.0；./run.sh --update 重写 expected.txt
set -euo pipefail
cd "$(dirname "$0")"
CXX=${CXX:-c++}
PYTHON=${PYTHON:-python3}
STD=${STD:-c++20}
mkdir -p build
T=$($PYTHON -c "import torch, os; print(os.path.dirname(torch.__file__))")
SUFFIX=$($PYTHON -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
INC=$($PYTHON -c "import sysconfig; print(sysconfig.get_path('include'))")
LD=""; [ "$(uname)" = Darwin ] && LD="-undefined dynamic_lookup"
$CXX -std=$STD -O1 -fPIC -shared -I"$INC" -I"$T/include" -I"$T/include/torch/csrc/api/include" $LD tensors.cpp \
  -L"$T/lib" -lc10 -ltorch_cpu -ltorch_python -Wl,-rpath,"$T/lib" -o "build/tensors$SUFFIX"
PYTHONPATH=build PYTHONUNBUFFERED=1 $PYTHON run_tensors.py | tee build/out.txt
if [ "${1:-}" = "--update" ]; then cp build/out.txt expected.txt; fi
if [ -f expected.txt ]; then diff -u expected.txt build/out.txt; fi
