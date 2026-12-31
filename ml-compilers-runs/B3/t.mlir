func.func @rewrite_example(%x: i32, %y: i32) -> (i32, i32) {
  %c8 = arith.constant 8 : i32
  %c6 = arith.constant 6 : i32
  %a = arith.muli %x, %c8 : i32
  %b = arith.muli %y, %c6 : i32
  return %a, %b : i32, i32
}
