func.func @licm(%p: memref<?xi32>, %q: memref<?xi32>, %n: index, %x: i32, %y: i32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %inv = arith.muli %x, %y : i32
    %v = memref.load %q[%c0] : memref<?xi32>
    %s = arith.addi %inv, %v : i32
    memref.store %s, %p[%i] : memref<?xi32>
  }
  return
}
