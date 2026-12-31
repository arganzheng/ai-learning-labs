from pathlib import Path
import sys

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile


@triton.jit
def indirect(p, q, out, depth, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.arange(0, BM)
    n = tl.arange(0, BN)
    k = tl.arange(0, BK)
    a = tl.full((BM, BK), 1.0, tl.bfloat16)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(0, depth, BK):
        idx = tl.load(p + (i + k) * 2)
        x = tl.load(q + idx[:, None].to(tl.int32) * BN + n[None, :])
        acc = tl.dot(a, x, acc)
    tl.store(out + m[:, None] * BN + n[None, :], acc)


dtype = sys.argv[1]
sig = {"p": f"*{dtype}", "q": "*bf16", "out": "*fp32", "depth": "i32",
       "BM": "constexpr", "BN": "constexpr", "BK": "constexpr"}
attrs = {(i,): [["tt.divisibility", 16]] for i in range(4)}
source = ASTSource(indirect, sig, {"BM": 64, "BN": 64, "BK": 32}, attrs)
kernel = compile(source, target=GPUTarget("cuda", 80, 32), options={"num_warps": 4, "num_stages": 3})
for stage in ("ttir", "ttgir"):
    Path(f"{dtype}.{stage}").write_text(kernel.asm[stage])
