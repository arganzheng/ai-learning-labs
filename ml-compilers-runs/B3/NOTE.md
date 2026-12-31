# B3 — Out-of-tree sum pass plugins
CMake/Ninja built two Linux pass plugins with Clang 23.1.1 outside the repository; both loaded into the installed `mlir-opt`.
On P03's `sum`, both rewrote `x * 2` to one `arith.shli` by 1. The walk left the dead constant 2; the greedy pattern driver removed it and placed the shift constant before the loop.
On P04's `t.mlir` example the pattern rewrote `x * 8` to `x << 3` and left `y * 6` unchanged, matching the post.
The Linux plugins resolve MLIR symbols from `mlir-opt`; the installed LLVM release has no monolithic `libMLIR.so`. CMake's optional zstd and LibXml2 probes did not block the build.
