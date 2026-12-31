# D3 — Competing dot and bias layouts
Compiled a BF16 matmul with an f32 64×64 bias tensor and f32 output, on CPU for sm_80, 4 warps, 3 stages, and 64×64×32 tiles. The runtime K loop keeps bias addition outside the dot.
Saved full TTGIR before and after each of the three RemoveLayoutConversions runs (27 → 3, 7 → 4, and 2 → 2).
At the second run, before the pass, the add follows the blocked bias layout. After the pass, MMA wins for the add: the bias converts from blocked to MMA immediately before `arith.addf`, and the sum converts back to blocked before the store.
This example is not a numbered P08 result; it exercises the conflict resolution discussed there.
