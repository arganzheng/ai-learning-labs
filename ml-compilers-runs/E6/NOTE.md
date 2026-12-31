# E6 — Membar aliasing and reuse
Ran triton-opt's allocation then test-print-membar on the P10 self-test sequence of shared stores and loads.
With separate live buffers, offsets are 0 and 512 and there are 2 barriers, matching P10.
Keeping the same order but aliasing both descriptors to offset 0 gives 4 barriers, not 3: WAW before store B, RAW before load A, WAR before the second store A, and RAW before load B.
A separate lifetime-reuse test allocates A and B independently at offset 0, with A deallocated before B is allocated. It also gives 4 barriers, including WAW before the first store B.
