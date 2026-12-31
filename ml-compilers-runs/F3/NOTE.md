# F3 — gfx942 MFMA and encodings
Compiled the same P11 128×128×32 BF16 matmul (4 waves of 64 lanes, num_stages=2) on CPU with Triton's HIP backend. LLVM IR, TTGIR and AMDGCN assembly are saved.
48 MFMA sites, matching P11: 16 in the peeled first iteration (fall-through from .LBB0_10), 16 in the repeated loop (.LBB0_13, its own backedge), 16 in the final drain (fall-through from .LBB0_15). One cyclic loop, not three; the per-wave tile is 64×64×32, hence 16 MFMA per iteration.
A global: #blocked [1,8] elements/thread, [16,4] threads/wave; A LDS #shared (swizzled). B global: #blocked1 [2,8], [4,16]; B LDS #shared1 (rotating). Both blocked layouts use [4,1] waves/CTA and order [1,0].
A/B dot operands use opIdx 0/1 and kWidth 4 with parent #mma. C accumulates and stores in transposed MFMA v3, [2,2] waves/CTA, instruction [32,32,8]. Shared scratch is 16,384 bytes. Layouts and scratch agree with P11.
