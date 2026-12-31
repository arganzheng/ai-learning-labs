#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [16, 2], warpsPerCTA = [1, 4], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @backward_remat_reuse(%arg0: !tt.ptr<f32>, %arg1: i32, %arg2: i32) -> tensor<64x2xf32, #blocked> {
    %cst = arith.constant dense<1.000000e+00> : tensor<64x2xf32, #blocked1>
    %cst_0 = arith.constant dense<1> : tensor<64x2xi32, #blocked1>
    %0 = tt.splat %arg1 : i32 -> tensor<64x1xi32, #blocked1>
    %1 = tt.splat %arg1 : i32 -> tensor<64x1xi32, #blocked1>
    %2:2 = scf.for %arg3 = %arg2 to %arg1 step %arg1 iter_args(%arg4 = %cst, %arg5 = %cst) -> (tensor<64x2xf32, #blocked1>, tensor<64x2xf32, #blocked1>)  : i32 {
      %4 = tt.broadcast %1 : tensor<64x1xi32, #blocked1> -> tensor<64x2xi32, #blocked1>
      %5 = arith.cmpi slt, %4, %cst_0 : tensor<64x2xi32, #blocked1>
      %6 = tt.broadcast %0 : tensor<64x1xi32, #blocked1> -> tensor<64x2xi32, #blocked1>
      %7 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<64x2x!tt.ptr<f32>, #blocked1>
      %8 = tt.addptr %7, %6 : tensor<64x2x!tt.ptr<f32>, #blocked1>, tensor<64x2xi32, #blocked1>
      %9 = tt.load %8 : tensor<64x2x!tt.ptr<f32>, #blocked1>
      %10 = arith.select %5, %cst, %arg5 : tensor<64x2xi1, #blocked1>, tensor<64x2xf32, #blocked1>
      %11 = arith.mulf %9, %arg5 : tensor<64x2xf32, #blocked1>
      %12 = arith.select %5, %11, %arg4 : tensor<64x2xi1, #blocked1>, tensor<64x2xf32, #blocked1>
      scf.yield %12, %10 : tensor<64x2xf32, #blocked1>, tensor<64x2xf32, #blocked1>
    }
    %3 = ttg.convert_layout %2#0 : tensor<64x2xf32, #blocked1> -> tensor<64x2xf32, #blocked>
    tt.return %3 : tensor<64x2xf32, #blocked>
  }
}

