# B2 — Read-only loop LICM
Ran `mlir-opt --loop-invariant-code-motion` on an `scf.for` containing one multiply and one load with loop-invariant operands, and no writes.
The multiply moved above the loop; the `memref.load` remained in its body. Confirmed the requested expectation.
P03's example has a store; this read-only variant yields the same result without that store.
