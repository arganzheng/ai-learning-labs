import numpy as np
import tvm
from tvm.script import ir as I
from tvm.script import tirx as T


@I.ir_module
class MyModule:
    @T.prim_func(s_tir=True)
    def main(A: T.Buffer((128, 128), "float32"), B: T.Buffer((128, 128), "float32"), C: T.Buffer((128, 128), "float32")):
        T.func_attr({"tirx.noalias": True})
        with T.sblock("root"):
            T.reads(); T.writes()
            Y = T.sblock_alloc_buffer((128, 128))
            for i, j, k in T.grid(128, 128, 128):
                with T.sblock("Y"):
                    vi, vj, vk = T.axis.remap("SSR", [i, j, k])
                    with T.init():
                        Y[vi, vj] = T.float32(0)
                    Y[vi, vj] = Y[vi, vj] + A[vi, vk] * B[vk, vj]
            for i, j in T.grid(128, 128):
                with T.sblock("C"):
                    vi, vj = T.axis.remap("SS", [i, j])
                    C[vi, vj] = T.max(Y[vi, vj], T.float32(0))


def build_cpu():
    if tvm.__version__ != "0.26.0":
        raise RuntimeError(f"Expected TVM 0.26.0, got {tvm.__version__}")
    return tvm.tirx.build(MyModule, target="llvm", pipeline="s_tir")


def numpy_inputs():
    rng = np.random.default_rng(0)
    return tuple(rng.standard_normal((128, 128), dtype=np.float32) for _ in range(2))


def compare(result, a, b):
    expected = np.maximum(a @ b, 0)
    print(f"shape={result.shape} dtype={result.dtype}")
    print(f"max_abs_error={np.max(np.abs(result - expected)):.9g}")
    print(f"relu zeros={np.count_nonzero(result == 0)}/{result.size}")
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)
    print("NumPy assert_allclose passed (rtol=1e-5, atol=1e-5)")


if __name__ == "__main__":
    print(f"TVM={tvm.__version__} NumPy={np.__version__}")
    cpu = tvm.cpu(0)
    lib = build_cpu()
    print(MyModule.script())
    a, b = numpy_inputs()
    out = tvm.runtime.empty(a.shape, "float32", cpu)
    lib(tvm.runtime.tensor(a, cpu), tvm.runtime.tensor(b, cpu), out)
    compare(out.numpy(), a, b)
