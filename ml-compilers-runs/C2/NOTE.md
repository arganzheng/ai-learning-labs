# C2 — Divisibility and vector loads
Compiled the P06 address chain `pid * N + arange(0, 1024)` for f32 on sm_80 with 4 warps. Both pointer arguments always carry the 16-byte attribute.
The only input change was the `D` specialization on `N`, passed as the parsed `tt.divisibility = 16` parameter attribute through ASTSource; `N` remains runtime i32.
With `D`, the load layout has `sizePerThread = [4]` and PTX contains 2 `ld.global.v4.b32` instructions. Without `D`, it has `[1]` and PTX contains 8 `ld.global.b32` instructions.
This confirms P06's predicted widths, 128 bits vs. 32 bits. The counts are static PTX instruction counts, not measured GPU loads.
