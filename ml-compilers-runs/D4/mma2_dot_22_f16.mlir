#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#dst = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.target" = "cuda:80"} {
  tt.func public @mma2_dot_22_f16(%p: tensor<128x64xf16, #mma>, %ptrs: tensor<128x64x!tt.ptr<f16>, #dst>) {
    %0 = ttg.convert_layout %p : tensor<128x64xf16, #mma> -> tensor<128x64xf16, #dst>
    tt.store %ptrs, %0 : tensor<128x64x!tt.ptr<f16>, #dst>
    tt.return
  }
}
