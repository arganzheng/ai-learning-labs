#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.target" = "cuda:80"} {
  tt.func @membar(%x: tensor<128xf32, #blocked>, %y: tensor<128xf32, #blocked>, %z: tensor<128xf32, #blocked>) -> (tensor<128xf32, #blocked>, tensor<128xf32, #blocked>) {
    %A = ttg.local_alloc : () -> !ttg.memdesc<128xf32, #shared, #ttg.shared_memory, mutable>
    ttg.local_store %x, %A : tensor<128xf32, #blocked> -> !ttg.memdesc<128xf32, #shared, #ttg.shared_memory, mutable>
    %p = ttg.local_load %A : !ttg.memdesc<128xf32, #shared, #ttg.shared_memory, mutable> -> tensor<128xf32, #blocked>
    ttg.local_store %z, %A : tensor<128xf32, #blocked> -> !ttg.memdesc<128xf32, #shared, #ttg.shared_memory, mutable>
    ttg.local_dealloc %A : !ttg.memdesc<128xf32, #shared, #ttg.shared_memory, mutable>
    %B = ttg.local_alloc : () -> !ttg.memdesc<128xf32, #shared, #ttg.shared_memory, mutable>
    ttg.local_store %y, %B : tensor<128xf32, #blocked> -> !ttg.memdesc<128xf32, #shared, #ttg.shared_memory, mutable>
    %q = ttg.local_load %B : !ttg.memdesc<128xf32, #shared, #ttg.shared_memory, mutable> -> tensor<128xf32, #blocked>
    tt.return %p, %q : tensor<128xf32, #blocked>, tensor<128xf32, #blocked>
  }
}
