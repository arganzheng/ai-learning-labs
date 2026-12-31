func.func @canonicalize_example(%x: i32) -> i32 {
  %c3 = arith.constant 3 : i32
  %c4 = arith.constant 4 : i32
  %c8 = arith.constant 8 : i32
  %a = arith.addi %c3, %c4 : i32          // 3 + 4
  %b = arith.muli %x, %c8 : i32
  %b2 = arith.muli %x, %c8 : i32
  %c = arith.addi %b, %a : i32
  %d = arith.subi %c, %b2 : i32            // (x*8 + 7) - x*8
  return %d : i32
}
