#blocked = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [16, 2], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @backward_remat_reuse(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<1.000000e+00> : tensor<64x8xf32, #blocked>
    %cst_0 = arith.constant dense<40328> : tensor<64x8xi32, #blocked>
    %cst_1 = arith.constant dense<192> : tensor<64x1xi32, #blocked>
    %c64_i32 = arith.constant 64 : i32
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<64x8xf16, #blocked>
    %cst_3 = arith.constant dense<0.000000e+00> : tensor<64x8xf32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %c8_i32 = arith.constant 8 : i32
    %cst_4 = arith.constant dense<128> : tensor<64x1xi32, #blocked>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c64_i32 : i32
    %2 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %3 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %4 = tt.expand_dims %2 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
    %5 = tt.expand_dims %3 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
    %6 = tt.splat %1 : i32 -> tensor<64x1xi32, #blocked>
    %7 = tt.splat %1 : i32 -> tensor<64x1xi32, #blocked>
    %8 = arith.addi %6, %4 : tensor<64x1xi32, #blocked>
    %9 = arith.addi %7, %5 : tensor<64x1xi32, #blocked>
    %10 = arith.divsi %9, %cst_1 : tensor<64x1xi32, #blocked>
    %11 = arith.remsi %8, %cst_1 : tensor<64x1xi32, #blocked>
    %12:2 = scf.for %arg2 = %c0_i32 to %c128_i32 step %c8_i32 iter_args(%arg3 = %cst_3, %arg4 = %cst_3) -> (tensor<64x8xf32, #blocked>, tensor<64x8xf32, #blocked>)  : i32 {
      %15 = arith.muli %10, %cst_4 : tensor<64x1xi32, #blocked>
      %16 = tt.broadcast %15 : tensor<64x1xi32, #blocked> -> tensor<64x8xi32, #blocked>
      %17 = arith.cmpi slt, %16, %cst_0 : tensor<64x8xi32, #blocked>
      %18 = tt.broadcast %11 : tensor<64x1xi32, #blocked> -> tensor<64x8xi32, #blocked>
      %19 = arith.addi %18, %16 : tensor<64x8xi32, #blocked>
      %20 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x8x!tt.ptr<f16>, #blocked>
      %21 = tt.addptr %20, %19 : tensor<64x8x!tt.ptr<f16>, #blocked>, tensor<64x8xi32, #blocked>
      %22 = tt.load %21, %17, %cst_2 evictionPolicy = evict_first : tensor<64x8x!tt.ptr<f16>, #blocked>
      %23 = arith.extf %22 : tensor<64x8xf16, #blocked> to tensor<64x8xf32, #blocked>
      %24 = arith.select %17, %cst, %cst_3 : tensor<64x8xi1, #blocked>, tensor<64x8xf32, #blocked>
      %25 = arith.addf %arg4, %24 : tensor<64x8xf32, #blocked>
      %26 = arith.mulf %23, %arg4 : tensor<64x8xf32, #blocked>
      %27 = arith.mulf %26, %23 : tensor<64x8xf32, #blocked>
      %28 = arith.addf %23, %27 : tensor<64x8xf32, #blocked>
      %29 = arith.select %17, %28, %arg3 : tensor<64x8xi1, #blocked>, tensor<64x8xf32, #blocked>
      %30 = arith.select %17, %25, %arg4 : tensor<64x8xi1, #blocked>, tensor<64x8xf32, #blocked>
      scf.yield %29, %30 : tensor<64x8xf32, #blocked>, tensor<64x8xf32, #blocked>
    }
    %13 = ttg.convert_layout %12#0 : tensor<64x8xf32, #blocked> -> tensor<64x8xf32, #blocked1>
    %14 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<64x8x!tt.ptr<f32>, #blocked1>
    tt.store %14, %13 : tensor<64x8x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

