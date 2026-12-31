import argparse
from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile
from triton.compiler.compiler import make_backend


@triton.jit
def vector_kernel(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * N + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(y_ptr + offs, x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("marked", "unmarked"))
    mode = parser.parse_args().mode
    target = GPUTarget("cuda", 80, 32)
    backend = make_backend(target)
    # D is a binder specialization suffix. ASTSource receives the type and
    # parsed attribute separately, as it does when called by the JIT.
    signature = {"x_ptr": "*fp32", "y_ptr": "*fp32", "N": "i32", "BLOCK": "constexpr"}
    attrs = {(i,): backend.parse_attr("D") for i in (0, 1)}
    if mode == "marked":
        attrs[(2,)] = backend.parse_attr("D")
    print(f"N specialization: {'i32=D' if mode == 'marked' else 'i32'}")
    print(f"ASTSource attributes: {attrs}")
    k = compile(ASTSource(vector_kernel, signature, {"BLOCK": 1024}, attrs),
                target=target, options={"num_warps": 4, "num_stages": 3})
    for stage in ("ttir", "ttgir", "ptx"):
        Path(f"vector-{mode}.{stage}").write_bytes(k.asm[stage].encode())


if __name__ == "__main__":
    main()
