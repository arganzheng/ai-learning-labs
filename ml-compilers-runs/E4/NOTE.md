# E4 — Ampere LLVM/PTX instruction counts
Compiled the same num_stages=3 P09 matmul as E1 to full LLVM IR and PTX. No GPU or real assembler was used.
In prologue/loop/epilogue order, counts match across LLVM and PTX: barrier 2/3/4, shuffle 0/0/0, mma.sync 0/64/0, ldmatrix 8/16/0, and cp.async family 21/13/1.
The cp.async family splits into copies 16/8/0, commits 4/2/0, waits 1/3/1. The exit block is epilogue; LLVM declarations are excluded and inline-asm calls included.
The total of nine barriers matches P10. These are static instruction sites, not executed counts. The exact grep commands and loop boundaries are in count_calls.sh.
