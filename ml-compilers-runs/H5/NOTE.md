# H5 — Runtime stride_ak and async copies
Compiled the same 128×128×32 BF16 matmul for sm_80, four warps, three stages, changing only stride_ak from constexpr 1 to unspecialized i32.
Counted 6 → 3 async-copy sites, matching the requested regression: the dynamic A path is an ordinary tt.load; the three remaining async copies are from B.
Only the runtime variant emitted: Warning: vectorization fails vec = 1 origin vec = 1 numElems = 32 mask is -1
P13's quoted “Pipelining load that cannot use vectorized copy” remark did not appear in this run. No GPU, timing or real ptxas was used.
