#blocked = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [16, 2], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @backward_remat_reuse(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<1.000000e+00> : tensor<64x8xf32, #blocked>
    %cst_0 = arith.constant dense<40328> : tensor<64x8xi32, #blocked>
    %cst_1 = arith.constant dense<128> : tensor<64x1xi32, #blocked>
    %cst_2 = arith.constant dense<192> : tensor<64x1xi32, #blocked>
    %c64_i32 = arith.constant 64 : i32
    %cst_3 = arith.constant dense<0.000000e+00> : tensor<64x8xf16, #blocked>
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<64x8xf32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %c8_i32 = arith.constant 8 : i32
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
    %10 = arith.divsi %8, %cst_2 : tensor<64x1xi32, #blocked>
    %11 = arith.divsi %9, %cst_2 : tensor<64x1xi32, #blocked>
    %12 = arith.remsi %8, %cst_2 : tensor<64x1xi32, #blocked>
    %13:2 = scf.for %arg2 = %c0_i32 to %c128_i32 step %c8_i32 iter_args(%arg3 = %cst_4, %arg4 = %cst_4) -> (tensor<64x8xf32, #blocked>, tensor<64x8xf32, #blocked>)  : i32 {
      %16 = arith.muli %10, %cst_1 : tensor<64x1xi32, #blocked>
      %17 = arith.muli %11, %cst_1 : tensor<64x1xi32, #blocked>
      %18 = tt.broadcast %16 : tensor<64x1xi32, #blocked> -> tensor<64x8xi32, #blocked>
      %19 = tt.broadcast %17 : tensor<64x1xi32, #blocked> -> tensor<64x8xi32, #blocked>
      %20 = arith.cmpi slt, %19, %cst_0 : tensor<64x8xi32, #blocked>
      %21 = tt.broadcast %12 : tensor<64x1xi32, #blocked> -> tensor<64x8xi32, #blocked>
      %22 = arith.addi %21, %18 : tensor<64x8xi32, #blocked>
      %23 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x8x!tt.ptr<f16>, #blocked>
      %24 = tt.addptr %23, %22 : tensor<64x8x!tt.ptr<f16>, #blocked>, tensor<64x8xi32, #blocked>
      %25 = tt.load %24, %20, %cst_3 evictionPolicy = evict_first : tensor<64x8x!tt.ptr<f16>, #blocked>
      %26 = arith.extf %25 : tensor<64x8xf16, #blocked> to tensor<64x8xf32, #blocked>
      %27 = arith.select %20, %cst, %cst_4 : tensor<64x8xi1, #blocked>, tensor<64x8xf32, #blocked>
      %28 = arith.addf %arg4, %27 : tensor<64x8xf32, #blocked>
      %29 = arith.mulf %26, %arg4 : tensor<64x8xf32, #blocked>
      %30 = arith.mulf %29, %26 : tensor<64x8xf32, #blocked>
      %31 = arith.addf %26, %30 : tensor<64x8xf32, #blocked>
      %32 = arith.select %20, %31, %arg3 : tensor<64x8xi1, #blocked>, tensor<64x8xf32, #blocked>
      %33 = arith.select %20, %28, %arg4 : tensor<64x8xi1, #blocked>, tensor<64x8xf32, #blocked>
      scf.yield %32, %33 : tensor<64x8xf32, #blocked>, tensor<64x8xf32, #blocked>
    }
    %14 = ttg.convert_layout %13#0 : tensor<64x8xf32, #blocked> -> tensor<64x8xf32, #blocked1>
    %15 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<64x8x!tt.ptr<f32>, #blocked1>
    tt.store %15, %14 : tensor<64x8x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

