# D1 — Matmul layout passes
Compiled the P05 BF16 matmul from ASTSource on CPU for sm_80, 4 warps, 3 stages, and 64×64×32 tiles; ptxas was stubbed.
The LLVM build prints before-pass modules: the next pass's input is the preceding pass's output. The raw dump includes all 40 TTGIR pass results, and `layout-counts.txt` resolves the source and destination encodings for every conversion at every step.
The P08 milestones match: 16 initially, then 23 → 3 → 7 → 3 → 1. The drop to 1 occurs at the canonicalizer after pipelining; the sole final conversion is the epilogue MMA-to-blocked conversion.
After Coalesce, all 23 pairs have different encoding attributes, but only 15 have different hardware maps. The other 8 have identical thread/register-to-element mappings for their tensor shapes; the raw layout-printer output is saved.
