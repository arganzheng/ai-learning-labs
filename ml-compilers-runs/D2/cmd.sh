#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
TRITON_TENSOR_LAYOUT=${TRITON_TENSOR_LAYOUT:-/home/ubuntu/builds/triton-v3.8.0/build/bin/triton-tensor-layout}
"$TRITON_TENSOR_LAYOUT" -l "#ttg.blocked<{sizePerThread=[1,2], threadsPerWarp=[4,8], warpsPerCTA=[2,1], order=[1,0]}>" -t "tensor<8x16xf32>" >blocked-8x16.stdout.txt 2>blocked-8x16.stderr.txt
"$TRITON_TENSOR_LAYOUT" --use-hw-view -l "#ttg.blocked<{sizePerThread=[1,2], threadsPerWarp=[4,8], warpsPerCTA=[2,1], order=[1,0]}>" -t "tensor<8x16xf32>" >blocked-8x16-hardware.stdout.txt 2>blocked-8x16-hardware.stderr.txt
"$TRITON_TENSOR_LAYOUT" -l "#ttg.blocked<{sizePerThread=[1,1], threadsPerWarp=[1,32], warpsPerCTA=[2,2], order=[1,0]}>" -t "tensor<64x64xf32>" >blocked-64x64.stdout.txt 2>blocked-64x64.stderr.txt
"$TRITON_TENSOR_LAYOUT" -l "#ttg.nvidia_mma<{versionMajor=2, versionMinor=0, warpsPerCTA=[2,2], instrShape=[16,8]}>" -t "tensor<64x64xf32>" >mma-64x64.stdout.txt 2>mma-64x64.stderr.txt
