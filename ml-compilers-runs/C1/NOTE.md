# C1 — Before and after TTIR passes
Compiled the P05 BF16 matmul with Triton 3.8.0, CUDA sm_80, 4 warps, 3 stages, and 128×128×32 blocks. ASTSource and the ptxas stub require no device.
Saved the 276-line frontend `.source` and 132-line `.ttir` verbatim, including their locations. `source-lines.txt` identifies the exact lines for both initializers.
Before passes the A pointer initializer is `%a_ptrs_77`; after passes it is `%a_ptrs_12`. The multiply by the constexpr stride 1 is present only before the passes.
The frontend accumulator is a `tt.call` to `zeros`; TTIR contains `%acc = arith.constant dense<0.000000e+00>` as in P05. The stub is not an assembler and no cubin was inspected.
