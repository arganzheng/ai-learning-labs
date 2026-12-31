# F2 — IR dump and override
With TRITON_KERNEL_DUMP=1, the compiler saved TTIR, TTGIR, LLVM IR and PTX before cuobjdump rejected the stub's empty image (exit 1); full diagnostics are retained. No SASS was produced.
Compiled the same source with dumping off to complete the warm cache. Changed the dumped TTGIR's arith.addf to arith.subf and installed it under the original filename in the source-keyed override directory.
Warm + override: cache hit, no “Overriding kernel with file”, PTX byte-identical to baseline. Forced + override: cache bypass, message printed, eight sub.f32 instructions replace the baseline's eight add.f32.
Matches P11's override and cache semantics; the SASS stage is unavailable with the required stub.
