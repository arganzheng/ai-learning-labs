#!/usr/bin/env bash
# at::parallel_for 用几个线程：几个来源的优先级。需要 torch==2.14.0（带 MKL 的 Linux wheel）
set -euo pipefail
n() { python -c "import torch; $1 print(torch.get_num_threads())"; }
echo "physical cores:              $(lscpu -p=core | grep -v '^#' | sort -u | wc -l)"
echo "default:                     $(n '')"
echo "OMP=1:                       $(OMP_NUM_THREADS=1 n '')"
echo "OMP=1 MKL=2:                 $(OMP_NUM_THREADS=1 MKL_NUM_THREADS=2 n '')"
echo "OMP=2 MKL=1:                 $(OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 n '')"
echo "OMP=16:                      $(OMP_NUM_THREADS=16 n '')"
echo "MKL=1, set_num_threads(16):  $(MKL_NUM_THREADS=1 n 'torch.set_num_threads(16);')"
echo "taskset -c 0:                $(taskset -c 0 python -c 'import torch; print(torch.get_num_threads())')"
