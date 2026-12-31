# E1 — Ampere software pipeline
Compiled the P09 BF16 matmul on CPU for sm_80 with 128×128×32 tiles, four warps, and num_stages 1–4. Saved full dumps, LowerLoops, ExpandLoops, post-Pipeline and final TTGIR.
For stages 1/2/3/4, the async ring sizes per operand are 0/1/2/3, with 0/2/4/6 individual prologue copies (0/1/2/3 A+B pairs). Stage 1 still uses synchronous shared staging inside the loop.
Immediately after Pipeline, stages 2/3/4 have no prologue wait, one loop wait (num 0/2/4), and an epilogue wait (num 0). Later passes add prologue and loop waits; the final loop has three wait ops, each with that variant's num.
Stage 3 matches P09's main counts: two buffers per operand, two prologue pairs, wait num=2; our final TTGIR has three loop waits rather than the two shown in the abbreviated excerpt.
