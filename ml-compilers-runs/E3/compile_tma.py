from pathlib import Path
import sys

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile


@triton.jit
def matmul_tma_kernel(a_desc, b_desc, c_desc, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                      BLOCK_K: tl.constexpr, WARP_SPECIALIZE: tl.constexpr):
    off_m = tl.program_id(0) * BLOCK_M
    off_n = tl.program_id(1) * BLOCK_N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in tl.range(0, K, BLOCK_K, warp_specialize=WARP_SPECIALIZE):
        a = a_desc.load([off_m, k])
        b = b_desc.load([k, off_n])
        acc = tl.dot(a, b, acc)
    c_desc.store([off_m, off_n], acc.to(tl.bfloat16))


arch, warp_specialize, stem = sys.argv[1:]
sig = {"a_desc": "tensordesc<bf16[128,32]>", "b_desc": "tensordesc<bf16[32,128]>",
       "c_desc": "tensordesc<bf16[128,128]>", "K": "i32",
       "BLOCK_M": "constexpr", "BLOCK_N": "constexpr", "BLOCK_K": "constexpr", "WARP_SPECIALIZE": "constexpr"}
consts = {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "WARP_SPECIALIZE": warp_specialize == "on"}
src = ASTSource(matmul_tma_kernel, sig, consts, {(3,): [["tt.divisibility", 16]]})
kernel = compile(src, target=GPUTarget("cuda", int(arch), 32), options={"num_warps": 4, "num_stages": 3})
for stage in ("ttir", "ttgir"):
    Path(f"{stem}.{stage}").write_text(kernel.asm[stage])
