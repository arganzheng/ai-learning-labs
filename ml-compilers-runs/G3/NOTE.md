# G3 — Released TVM wheel and MLIR
Captured complete tvm.support.libinfo() for apache-tvm 0.26.0 on Linux x86-64. The Python fallback reports USE_LLVM=ON and has no USE_MLIR field; native support.GetLibInfo is absent.
The compiler binary contains “MLIR is not enabled!” and the TVM shared libraries have no MLIR dependencies or exported MLIR symbols. The only MLIR-named global is a TVM-FFI C++ test shim, not a TVM compiler backend.
The installed wheel shows no enabled MLIR backend. This agrees with P12's distinction between TVM's own IR/lowering and an MLIR-based stack.
