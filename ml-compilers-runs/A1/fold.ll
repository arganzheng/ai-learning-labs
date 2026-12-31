define i32 @f(i32 %x) {
  %a = add i32 3, 4
  %b = mul i32 %x, 8
  %c = add i32 %b, %a
  %d = sub i32 %c, 7
  ret i32 %d
}
