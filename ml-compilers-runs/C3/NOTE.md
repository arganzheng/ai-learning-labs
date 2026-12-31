# C3 — AxisInfo analysis
Ran the source-built Triton v3.8.0 `triton-opt -test-print-alignment -o /dev/null` on the full TTIR inputs from C1 and C2. The raw stderr contains 58 matmul remarks and 10 for each vector variant.
For both vector variants, the load pointer has contiguity `[1024]` and constancy `[1]`. Divisibility is `[16]` bytes with `D`, `[4]` without it, matching P06's address-chain prediction.
The matmul A pointer is `%18` in the remarks: contiguity `[1, 32]`, divisibility `[2, 16]`, constancy `[1, 1]`, matching P06.
