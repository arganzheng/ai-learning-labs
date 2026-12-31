# E3 — TMA descriptors and warp specialization
Compiled the P09 128×128×32 BF16 TMA matmul via a descriptor-typed ASTSource: no host tensor maps or device were needed. Used four warps and three stages in all cases.
sm_90 without specialization succeeds: TMA loads/stores, three A/B ring buffers, mbarriers and a warp-group dot. With specialization it fails in NVGPUWarpSpecialization (4096 descriptor elements vs. 2048 tensor elements), as in P09.
sm_100 succeeds both ways: TMA loads/stores and tcgen05/TMEM. With specialization enabled, the final TTGIR contains ttg.warp_specialize with a default region and two partitions, as in P09.
Saved exit statuses, complete diagnostics including the sm_90 reproducer, unspecialized/specialized pass snapshots and final TTGIR where compilation succeeded.
