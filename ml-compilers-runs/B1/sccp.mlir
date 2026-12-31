func.func @g(%c: i1) -> i32 {
  %c5 = arith.constant 5 : i32
  %c7 = arith.constant 7 : i32
  %r = scf.if %c -> (i32) {
    %a = arith.addi %c5, %c7 : i32      // 12
    scf.yield %a : i32
  } else {
    %b = arith.constant 12 : i32        // 12
    scf.yield %b : i32
  }
  %s = arith.muli %r, %c7 : i32
  return %s : i32
}
