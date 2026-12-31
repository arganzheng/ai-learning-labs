// RUN: triton-opt %s -tritongpu-remove-layout-conversions | FileCheck %s

// Regression test for backward rematerialization in remove-layout-conversions.
//
// LayoutRematerialization rewrites a convert_layout through its backward slice
// and then erases it. The erased convert must also be dropped from the remat
// maps, otherwise a later conversion in the same walk can reuse the stale entry
// and rematerialize the wrong value. Here that would drop the per-row load
// address term `row % 192` (an arith.remsi) and reuse the `(row / 192) * 128`
// term in its place, producing valid IR with a silently wrong load address.
//
// Check that `row % 192` is rematerialized and still reaches the load address.

// CHECK-LABEL: @backward_remat_reuse
// CHECK: %[[ROWMOD:.*]] = arith.remsi %{{.*}}, %{{.*}} : tensor<64x1xi32
// CHECK: scf.for
// CHECK: %[[ROWMOD_BC:.*]] = tt.broadcast %[[ROWMOD]] : tensor<64x1xi32{{.*}} -> tensor<64x8xi32
// CHECK: %[[ADDR:.*]] = arith.addi {{.*}}%[[ROWMOD_BC]]{{.*}} : tensor<64x8xi32
// CHECK: tt.addptr %{{.*}}, %[[ADDR]]

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked4 = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [16, 2], warpsPerCTA = [1, 4], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @backward_remat_reuse(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x8xf16, #blocked>
    %c8_i32 = arith.constant 8 : i32
    %c128_i32 = arith.constant 128 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<64x8xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<64x8xf32, #blocked>
    %cst_2 = arith.constant dense<40328> : tensor<64x8xi32, #blocked>
    %cst_3 = arith.constant dense<128> : tensor<64x1xi32, #blocked1>
    %cst_4 = arith.constant dense<192> : tensor<64x1xi32, #blocked1>
    %c64_i32 = arith.constant 64 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c64_i32 : i32
    %2 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked2>
    %3 = ttg.convert_layout %2 : tensor<64xi32, #blocked2> -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %4 = tt.expand_dims %3 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<64x1xi32, #blocked3>
    %5 = ttg.convert_layout %4 : tensor<64x1xi32, #blocked3> -> tensor<64x1xi32, #blocked1>
    %6 = tt.splat %1 : i32 -> tensor<64x1xi32, #blocked1>
    %7 = arith.addi %6, %5 : tensor<64x1xi32, #blocked1>
    %8 = arith.divsi %7, %cst_4 : tensor<64x1xi32, #blocked1>
    %9 = arith.remsi %7, %cst_4 : tensor<64x1xi32, #blocked1>
    %10:2 = scf.for %arg2 = %c0_i32 to %c128_i32 step %c8_i32 iter_args(%arg3 = %cst_1, %arg4 = %cst_1) -> (tensor<64x8xf32, #blocked>, tensor<64x8xf32, #blocked>)  : i32 {
      %12 = arith.muli %8, %cst_3 : tensor<64x1xi32, #blocked1>
      %13 = tt.broadcast %12 : tensor<64x1xi32, #blocked1> -> tensor<64x8xi32, #blocked1>
      %14 = ttg.convert_layout %13 : tensor<64x8xi32, #blocked1> -> tensor<64x8xi32, #blocked>
      %15 = arith.cmpi slt, %14, %cst_2 : tensor<64x8xi32, #blocked>
      %16 = tt.broadcast %9 : tensor<64x1xi32, #blocked1> -> tensor<64x8xi32, #blocked1>
      %17 = ttg.convert_layout %16 : tensor<64x8xi32, #blocked1> -> tensor<64x8xi32, #blocked>
      %18 = arith.addi %17, %14 : tensor<64x8xi32, #blocked>
      %19 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x8x!tt.ptr<f16>, #blocked>
      %20 = tt.addptr %19, %18 : tensor<64x8x!tt.ptr<f16>, #blocked>, tensor<64x8xi32, #blocked>
      %21 = ttg.convert_layout %20 : tensor<64x8x!tt.ptr<f16>, #blocked> -> tensor<64x8x!tt.ptr<f16>, #blocked4>
      %22 = ttg.convert_layout %15 : tensor<64x8xi1, #blocked> -> tensor<64x8xi1, #blocked4>
      %23 = ttg.convert_layout %cst : tensor<64x8xf16, #blocked> -> tensor<64x8xf16, #blocked4>
      %24 = tt.load %21, %22, %23 evictionPolicy = evict_first : tensor<64x8x!tt.ptr<f16>, #blocked4>
      %25 = ttg.convert_layout %24 : tensor<64x8xf16, #blocked4> -> tensor<64x8xf16, #blocked>
      %26 = arith.extf %25 : tensor<64x8xf16, #blocked> to tensor<64x8xf32, #blocked>
      %27 = arith.select %15, %cst_0, %cst_1 : tensor<64x8xi1, #blocked>, tensor<64x8xf32, #blocked>
      %28 = arith.addf %arg4, %27 : tensor<64x8xf32, #blocked>
      %29 = arith.mulf %26, %arg4 : tensor<64x8xf32, #blocked>
      %30 = arith.mulf %29, %26 : tensor<64x8xf32, #blocked>
      %31 = arith.addf %26, %30 : tensor<64x8xf32, #blocked>
      %32 = arith.select %15, %31, %arg3 : tensor<64x8xi1, #blocked>, tensor<64x8xf32, #blocked>
      %33 = arith.select %15, %28, %arg4 : tensor<64x8xi1, #blocked>, tensor<64x8xf32, #blocked>
      scf.yield %32, %33 : tensor<64x8xf32, #blocked>, tensor<64x8xf32, #blocked>
    }
    %11 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<64x8x!tt.ptr<f32>, #blocked>
    tt.store %11, %10#0 : tensor<64x8x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
