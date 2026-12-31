func.func @mm(%A: memref<4x8xf32>, %B: memref<8x4xf32>, %C: memref<4x4xf32>) {
  linalg.matmul ins(%A, %B : memref<4x8xf32>, memref<8x4xf32>) outs(%C : memref<4x4xf32>)
  return
}

func.func private @printMemrefF32(memref<*xf32>) attributes {llvm.emit_c_interface}

func.func @main() {
  %a = memref.alloc() : memref<4x8xf32>
  %b = memref.alloc() : memref<8x4xf32>
  %c = memref.alloc() : memref<4x4xf32>
  %one = arith.constant 1.0 : f32
  %two = arith.constant 2.0 : f32
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%one : f32) outs(%a : memref<4x8xf32>)
  linalg.fill ins(%two : f32) outs(%b : memref<8x4xf32>)
  linalg.fill ins(%zero : f32) outs(%c : memref<4x4xf32>)
  func.call @mm(%a, %b, %c) : (memref<4x8xf32>, memref<8x4xf32>, memref<4x4xf32>) -> ()
  %result = memref.cast %c : memref<4x4xf32> to memref<*xf32>
  func.call @printMemrefF32(%result) : (memref<*xf32>) -> ()
  memref.dealloc %a : memref<4x8xf32>
  memref.dealloc %b : memref<8x4xf32>
  memref.dealloc %c : memref<4x4xf32>
  return
}
