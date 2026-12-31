module {
  func.func @mm(%arg0: memref<4x8xf32>, %arg1: memref<8x4xf32>, %arg2: memref<4x4xf32>) {
    %0 = llvm.mlir.constant(0 : index) : i64
    %1 = builtin.unrealized_conversion_cast %0 : i64 to index
    %2 = llvm.mlir.constant(4 : index) : i64
    %3 = builtin.unrealized_conversion_cast %2 : i64 to index
    %4 = llvm.mlir.constant(1 : index) : i64
    %5 = builtin.unrealized_conversion_cast %4 : i64 to index
    %6 = llvm.mlir.constant(8 : index) : i64
    %7 = builtin.unrealized_conversion_cast %6 : i64 to index
    scf.for %arg3 = %1 to %3 step %5 {
      scf.for %arg4 = %1 to %3 step %5 {
        scf.for %arg5 = %1 to %7 step %5 {
          %8 = memref.load %arg0[%arg3, %arg5] : memref<4x8xf32>
          %9 = memref.load %arg1[%arg5, %arg4] : memref<8x4xf32>
          %10 = memref.load %arg2[%arg3, %arg4] : memref<4x4xf32>
          %11 = llvm.fmul %8, %9 : f32
          %12 = llvm.fadd %10, %11 : f32
          memref.store %12, %arg2[%arg3, %arg4] : memref<4x4xf32>
        }
      }
    }
    return
  }
}

