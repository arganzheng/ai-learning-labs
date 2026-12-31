# D4 — Isolated layout conversions
Lowered standalone 128×64 conversions with Triton v3.8.0 `triton-opt` to LLVM dialect for sm_80, 4 warps. Counts are static; the global store keeps each conversion live.
For the exact requested f32 MMA v3 [4,1] with instrShape=[16,8] → blocked, lowering emits 4 shared-memory rounds, 7 barriers and 16 v4.b32 shared stores, not 1 or 3 barriers. The f32 MMA v2 control gives the same counts.
P08's table uses f16 and MMA v2. Its three rows match: [4,1]→dot: 0 rounds, 0 barriers, 0 shared stores; [4,1]→blocked: 2, 3, 8; [2,2]→dot: 8, 15, 8.
The rounds are observed groups of shared stores separated by barriers. The lowering inserts one store-to-load barrier per round and a load-to-store barrier between rounds. None of these standalone tests executes an MMA instruction.
