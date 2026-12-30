#!/usr/bin/env bash
# at::parallel_for 用几个线程：几个来源的优先级。需要 torch==2.14.0
set -euo pipefail
show='import torch; print(torch.get_num_threads())'
echo "default:                    $(python -c "$show")"
echo "OMP=3:                      $(OMP_NUM_THREADS=3 python -c "$show")"
echo "OMP=3 MKL=2:                $(OMP_NUM_THREADS=3 MKL_NUM_THREADS=2 python -c "$show")"
echo "OMP=3 MKL=2, set to 1:      $(OMP_NUM_THREADS=3 MKL_NUM_THREADS=2 python -c "import torch; torch.set_num_threads(1); print(torch.get_num_threads())")"
echo "one CPU allowed (taskset):  $(taskset -c 0 python -c "$show")"
