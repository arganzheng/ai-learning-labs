define internal i32 @sq(i32 %x) {
  %r = mul i32 %x, %x
  ret i32 %r
}
define i32 @m(i32 %a) {
  %s = call i32 @sq(i32 %a)
  %t = add i32 %s, 1
  ret i32 %t
}
