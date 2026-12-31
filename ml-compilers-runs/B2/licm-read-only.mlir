func.func @licm_read_only(%q: memref<?xi32>, %idx: index, %n: index, %x: i32, %y: i32) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0 : i32
  %result = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (i32) {
    %inv = arith.muli %x, %y : i32
    %v = memref.load %q[%idx] : memref<?xi32>
    %s = arith.addi %inv, %v : i32
    %next = arith.addi %acc, %s : i32
    scf.yield %next : i32
  }
  return %result : i32
}
