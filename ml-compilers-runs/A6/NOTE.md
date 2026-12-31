# A6 — Shared-memory exchange
Each of 64 threads stores four floats to its slot in addrspace(3), synchronizes, reads the slot of `tid ^ 1`, and writes the resulting vector to global output.
LLVM 23.1.1 preserves `llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)` on an `opt` round trip; P02 uses the older `llvm.nvvm.barrier0()` spelling.
The PTX contains a 1024-byte shared allocation and one each of `st.shared.v4.b32`, `bar.sync 0`, and `ld.shared.v4.b32`, in that order, matching P02's instruction pattern. No GPU execution.
