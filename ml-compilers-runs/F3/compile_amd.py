from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile


@triton.jit
def matmul(a_ptr, b_ptr, c_ptr, M, N, K, stride_am, stride_bk, stride_cm,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    a_ptrs = a_ptr + m[:, None] * stride_am + k[None, :]
    b_ptrs = b_ptr + k[:, None] * stride_bk + n[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, K, BK):
        acc = tl.dot(tl.load(a_ptrs), tl.load(b_ptrs), acc)
        a_ptrs += BK
        b_ptrs += BK * stride_bk
    out = c_ptr + m[:, None] * stride_cm + n[None, :]
    tl.store(out, acc.to(tl.bfloat16), (m[:, None] < M) & (n[None, :] < N))


signature = dict.fromkeys(("a_ptr", "b_ptr", "c_ptr"), "*bf16")
signature.update(dict.fromkeys(("M", "N", "K", "stride_am", "stride_bk", "stride_cm"), "i32"))
signature.update(dict.fromkeys(("BM", "BN", "BK"), "constexpr"))
attrs = {(i,): [["tt.divisibility", 16]] for i in range(9)}
src = ASTSource(matmul, signature, {"BM": 128, "BN": 128, "BK": 32}, attrs)
kernel = compile(src, target=GPUTarget("hip", "gfx942", 64), options={"num_warps": 4, "num_stages": 2})
print(f"shared scratch: {kernel.metadata.shared} bytes")
for stage in ("ttir", "ttgir", "llir", "amdgcn"):
    Path(f"matmul.{stage}").write_text(kernel.asm[stage])
