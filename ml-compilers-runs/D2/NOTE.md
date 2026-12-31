# D2 — P07 layout printer
Ran the literal P07 blocked 8×16 command, the hardware-view variant it describes, and the two 64×64 layouts from its basis-vector tables.
The 8×16 output matches P07: each thread holds 2 adjacent elements, with 4 rows per warp; warp 1 starts at thread 32.
For 64×64 blocked, rows 0–2 start with T0:0, T64:0, T0:1. For 64×64 MMA, rows 0, 1, 8, 16 and 32 start with T0:0, T4:0, T0:2, T64:0 and T0:16, matching the post.
