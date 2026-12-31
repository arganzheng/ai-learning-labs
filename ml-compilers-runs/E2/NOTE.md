# E2 — Indirect loads and pipeline stages
Compiled a 64×64×32 BF16 dot on sm_80 with num_stages=3. Only the index pointer type changed (i32 vs. i16); stride 2 gives contiguity 1, so each access is 4 vs. 2 bytes.
For i32, the index load is at stage 0 with one shared buffer, the data load at stage 1 with one shared buffer, and the dot at stage 2.
For i16, the index remains an ordinary load at stage 0 with no shared buffer; the data load moves to stage 0 and uses two shared buffers. The dot stays at stage 2. Saved AxisInfo and the actual pre/post-lowering TTGIR.
P09's self-test uses four stages. At the requested three stages, the narrow load still cannot use cp.async, but the measured outer load moves to stage 0; the narrow index is consumed in that same stage rather than carried across stages itself.
