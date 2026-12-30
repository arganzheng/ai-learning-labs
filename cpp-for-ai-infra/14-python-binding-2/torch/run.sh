#!/usr/bin/env bash
# 用 torch 2.14.0 编一次，再到另一个版本的 torch 里加载。需要 torch==2.14.0；
# OLD_TORCH 是装着 torch 2.11 的目录（pip install --target）
set -euo pipefail
cd "$(dirname "$0")"
CXX=${CXX:-c++}
PYTHON=${PYTHON:-python3}
mkdir -p build
T=$($PYTHON -c "import torch, os; print(os.path.dirname(torch.__file__))")
FLAGS="-std=c++20 -O2 -fPIC -shared -I$T/include"
$CXX $FLAGS classic.cpp -L"$T/lib" -lc10 -ltorch_cpu -o build/classic.so
$CXX $FLAGS -DTORCH_TARGET_VERSION=0x020b000000000000ULL stable.cpp -L"$T/lib" -ltorch_cpu -o build/stable.so
for n in classic stable; do
  echo "== $n.so: symbols it needs from PyTorch"
  nm -DC --undefined-only build/$n.so | sed 's/^ *U //' | grep -E "^(at|c10|torch)::|^aoti|^torch_|typeinfo for c10" | sed 's/(.*//' | sort -u > build/$n.syms
  wc -l < build/$n.syms; head -8 build/$n.syms
done
for n in classic stable; do $PYTHON load.py $n; done
if [ -n "${OLD_TORCH:-}" ]; then for n in classic stable; do PYTHONPATH=$OLD_TORCH $PYTHON load.py $n; done; fi
