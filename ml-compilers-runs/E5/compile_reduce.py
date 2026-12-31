from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile


@triton.jit
def add(x, y):
    return x + y


@triton.jit
def reduce_axis1(x, out):
    m = tl.arange(0, 128)
    n = tl.arange(0, 64)
    tile = tl.load(x + m[:, None] * 64 + n[None, :])
    tl.store(out + m, tl.reduce(tile, 1, add))


sig = {"x": "*fp32", "out": "*fp32"}
attrs = {(i,): [["tt.divisibility", 16]] for i in range(2)}
src = ASTSource(reduce_axis1, sig, {}, attrs)
kernel = compile(src, target=GPUTarget("cuda", 80, 32), options={"num_warps": 4})
print(f"shared scratch: {kernel.metadata.shared} bytes")
for stage in ("ttir", "ttgir", "llir", "ptx"):
    Path(f"source.{stage}").write_text(kernel.asm[stage])
