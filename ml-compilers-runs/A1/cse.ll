define i32 @g(i32 %x, i32 %y) {
  %a = mul i32 %x, %y
  %b = add i32 %a, 1
  %c = mul i32 %x, %y
  %d = add i32 %c, 1
  %e = add i32 %b, %d
  ret i32 %e
}
