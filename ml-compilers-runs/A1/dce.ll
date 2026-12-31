define i32 @h(i32 %x) {
  %unused = mul i32 %x, %x
  %r = add i32 %x, 1
  ret i32 %r
}
