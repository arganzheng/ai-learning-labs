#!/usr/bin/env bash
# PyTorch wheel 里有哪些库、谁依赖谁、import torch 加载了什么。Linux；需要 pip install torch==2.14.0（CPU 版即可）。
set -euo pipefail
PYTHON=${PYTHON:-python3}
cd "$($PYTHON -c 'import torch, os; print(os.path.dirname(torch.__file__))')"
echo "== files"; ls -l _C.*.so lib | awk '{print $5, $9}'; ls share/cmake
needed() { echo "== $1"; readelf -d "$1" | grep -E 'NEEDED|RUNPATH' | sed -E 's/^ *0x[0-9a-f]+ +//'; }
for f in _C.*.so lib/libtorch_python.so lib/libtorch.so lib/libtorch_cpu.so lib/libc10.so lib/libtorch_global_deps.so; do needed "$f"; done
echo "== _C symbols"; nm -DC _C.*.so | grep -E 'PyInit|initModule'
where() {   # which library defines a symbol
  for f in lib/lib{c10,torch,torch_cpu,torch_python}.so; do
    if nm -DC "$f" | grep -E "^[0-9a-f]+ [TW] $1" | sed -n 1p | grep .; then echo "    ^ $f"; fi
  done
}
echo "== where"
where 'c10::Device::str'; where 'at::_ops::empty_like::call'; where 'torch::Library::Library'; where 'THPVariable_Wrap'
where 'torch::autograd::Engine::execute'; where 'torch::autograd::PyNode::'
echo "== loaded by import torch, in this order"
cd /   # torch/types.py must not hide the standard module
LD_DEBUG=files $PYTHON -c 'import torch' 2>&1 | grep -E 'calling init: .*torch/' | sed -E 's/.*calling init: .*torch\//  /' | sed -n 1,20p
echo "== how each one was opened"
LD_DEBUG=files,scopes $PYTHON -c 'import torch' 2>&1 | grep -E 'global_deps|_C\.cpython' | sed -E 's#/[^ ]*/torch/##g' | cut -c1-200 | sed -n 1,20p
