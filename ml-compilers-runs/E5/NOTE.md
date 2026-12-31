# E5 — Axis-1 reduction of a 128×64 f32 tile
Compiled tl.reduce with a sum combiner for sm_80, then isolated the explicit blocked and MMA layouts discussed in P10 using triton-opt. Saved LLVM IR and PTX for all three.
The source kernel's coalesced layout yields 48 thread-local adds and 64 warp shuffles/adds (offsets 1/2/4/8). No cross-warp reduction is needed; shared scratch is 512 B for the post-reduction output redistribution (4 shared stores, 1 shared load, 1 barrier).
Default blocked: 0 thread-local adds; 320 within-warp shuffles/adds, 64 across-warp shuffles/adds; 16 shared stores, 16 shared loads and 7 barriers in 256 B of scratch.
MMA: 56 thread-local adds, 16 within-warp and 8 across-warp shuffles/adds; 2 shared stores, 2 shared loads, 1 barrier, 1024 B scratch.
These are static instruction counts across each lowered function. Per row fragment, the blocked case has 0 local adds and 5 lane shuffles; MMA has 7 local adds and 2 lane shuffles. Both use a cross-warp combine, matching P10's layout analysis.
