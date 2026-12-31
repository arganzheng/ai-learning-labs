#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
#dst = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.target" = "cuda:80"} {
  tt.func public @mma3_blocked_41_f32_requested(%p: tensor<128x64xf32, #mma>, %ptrs: tensor<128x64x!tt.ptr<f32>, #dst>) {
    %0 = ttg.convert_layout %p : tensor<128x64xf32, #mma> -> tensor<128x64xf32, #dst>
    tt.store %ptrs, %0 : tensor<128x64x!tt.ptr<f32>, #dst>
    tt.return
  }
}
