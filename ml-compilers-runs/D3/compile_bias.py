from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile


@triton.jit
def matmul_bias(a_ptr, b_ptr, bias_ptr, out_ptr, depth, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    m = tl.arange(0, M)
    n = tl.arange(0, N)
    k = tl.arange(0, K)
    acc = tl.zeros((M, N), dtype=tl.float32)
    for start in range(0, depth, K):
        a = tl.load(a_ptr + m[:, None] * depth + start + k[None, :])
        b = tl.load(b_ptr + (start + k[:, None]) * N + n[None, :])
        acc = tl.dot(a, b, acc)
    offset = m[:, None] * N + n[None, :]
    bias = tl.load(bias_ptr + offset)
    y = acc + bias
    tl.store(out_ptr + offset, y)


sig = {"a_ptr": "*bf16", "b_ptr": "*bf16", "bias_ptr": "*fp32", "out_ptr": "*fp32", "depth": "i32",
       "M": "constexpr", "N": "constexpr", "K": "constexpr"}
attrs = {(i,): [["tt.divisibility", 16]] for i in range(5)}
source = ASTSource(matmul_bias, sig, {"M": 64, "N": 64, "K": 32}, attrs)
kernel = compile(source, target=GPUTarget("cuda", 80, 32), options={"num_warps": 4, "num_stages": 3})
for stage in ("ttir", "ttgir"):
    Path(f"matmul_bias.{stage}").write_text(kernel.asm[stage])
