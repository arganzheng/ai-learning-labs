# G2 — CPU packed-function entry
Built the same unscheduled CPU module as G1 and called it via the module's Python main entry. Correct arguments passed the NumPy comparison.
inspect_source("ll") returned 1,203 LLVM lines; ffi-entry.ll extracts the full 511-line __tvm_ffi_main definition (module.ll retains all referenced globals and helpers). inspect_source("c") is unsupported by this LLVM module.
Shape (127,128) and float64 A were rejected (ValueError and TypeError); passing only A and B raised TypeError. Full tracebacks are saved separately.
The entry convention matches P12; its 1,168-line comparison is for scheduled code on a different target, not this unscheduled CPU build.
