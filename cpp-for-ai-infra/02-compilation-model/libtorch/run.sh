#!/usr/bin/env bash
# 手写命令编译、链接两个 libtorch 程序。需要 pip install torch==2.14.0（CPU 版即可）。
set -euo pipefail
cd "$(dirname "$0")"
CXX=${CXX:-g++}; PYTHON=${PYTHON:-python3}
TORCH_DIR=$($PYTHON -c 'import torch, os; print(os.path.dirname(torch.__file__))')
mkdir -p ../build
run() { echo; echo "\$ $*" | sed "s|$TORCH_DIR|\$TORCH_DIR|g"; "$@"; }
ls "$TORCH_DIR/lib"
INC="-I$TORCH_DIR/include -I$TORCH_DIR/include/torch/csrc/api/include"
LIB="-L$TORCH_DIR/lib -ltorch -ltorch_cpu -lc10"
echo; echo "== -std=c++17"
$CXX -std=c++17 $INC -c hello_torch.cpp -o ../build/hello17.o 2>&1 | grep -m 2 -E "error" || true
for name in hello_torch scale_shift; do
  run $CXX -std=c++20 $INC -c $name.cpp -o ../build/$name.o
  run $CXX ../build/$name.o -o ../build/$name $LIB "-Wl,-rpath,$TORCH_DIR/lib"
  run ../build/$name
done
echo; echo "== undefined symbols"; nm -C ../build/hello_torch.o | grep ' U ' | grep -E 'at::|c10::|torch::' || true
echo; echo "== without -lc10"
$CXX ../build/hello_torch.o -o ../build/x -L"$TORCH_DIR/lib" -ltorch -ltorch_cpu 2>&1 | c++filt | head -5 || true
echo; echo "== without -rpath"
$CXX ../build/hello_torch.o -o ../build/norpath $LIB; ../build/norpath 2>&1 || true
if [ "$(uname)" = Linux ]; then
  run ldd ../build/hello_torch | grep -E 'torch|c10'
  run readelf -d ../build/hello_torch | grep -E 'NEEDED|RUNPATH'
  echo; echo "== Device::str"; nm -DC "$TORCH_DIR/lib/libc10.so" | grep 'c10::Device::str'
  echo; echo "== _C"; readelf -d "$TORCH_DIR"/_C.*.so | grep -E 'NEEDED|RUNPATH'
fi
