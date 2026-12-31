# B1 — P03/P04 command outputs
P03: captured generic and CFG forms of `sum` and LICM on the original loop with a store. The multiply moved and the load stayed, as shown in P03.
P04: the nested pipeline printed 3 IR dumps and SCCP returned 84; canonicalize+CSE folded the constants and merged the multiplies but left the subtraction, matching the post. Timing output is raw and machine-dependent.
The partial lowering left 4 unrealized casts; direct translation failed with exit 1 on `scf.for`, as expected. The staged complete lowering eliminated the casts and translated successfully.
`@mm` has 21 LLVM arguments (3 memrefs × 7), matching P04. LLVM IR is 89 lines for `mm.ll` and 253 for the standalone driver in `mm_run.ll`, not the post's 236 lines.
The Linux runner printed a 4×4 matrix with all 16 entries equal to 16, matching P04. The pass-plugin invocation from P04 is captured in B3.
