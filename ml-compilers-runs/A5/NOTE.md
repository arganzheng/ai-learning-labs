# A5 — NVPTX vector add and inline assembly
Lowered P02's scalar vadd and its vector-alignment variants with `llc -O2 -march=nvptx64 -mcpu=sm_80 -mattr=+ptx80`.
Scalar vadd emits 2 scalar global loads and 1 scalar store. At align 16 each vector access takes 1 instruction (2 vector loads, 1 vector store); at align 4 each takes 4 (8 scalar loads, 4 scalar stores).
This matches P02; the vector variants differ only in the three alignment operands. P02's inline assembly also emits both `mov.u32 ... %laneid` and `shfl.sync.bfly.b32`.
No ptxas, cubin, or GPU execution; the shared-memory variant is in A6.
