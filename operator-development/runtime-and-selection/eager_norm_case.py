"""一个「不开编译时特别慢」的案例：RMSNorm 的 weight 是 fp32，每次都悄悄回退到参考实现，一步多启动多少个 kernel。

两个 native 函数照抄 vLLM v0.35.0 的 vllm/ir/ops/layernorm.py，接不接的条件照抄 vllm/kernels/vllm_c.py；
不 import vLLM，不启动 CUDA kernel。用 TorchDispatchMode 数每次调用真正执行几个 PyTorch 算子：
不开编译时，在 GPU 上每个这样的算子启动一个 kernel。

依赖：torch（CPU 即可）+ 标准库。
运行：python eager_norm_case.py
对应文章：《算子开发：算子的运行与排障》第九章的案例。
"""
import torch
from torch.utils._python_dispatch import TorchDispatchMode


def rms_norm(x, weight, epsilon):
    orig_dtype = x.dtype
    x = x.to(torch.float32)
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + epsilon)
    x = x.to(weight.dtype) * weight
    return x.to(orig_dtype)


def fused_add_rms_norm(x, x_residual, weight, epsilon):
    orig_dtype = x.dtype
    x = x.to(torch.float32)
    x = x + x_residual.to(torch.float32)
    x_residual = x.to(orig_dtype)
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + epsilon)
    x = x.to(weight.dtype) * weight
    return x.to(orig_dtype), x_residual


def vllm_c_accepts(x, weight, variance_size=None):
    return variance_size is None and (weight is None or weight.dtype == x.dtype)


class Count(TorchDispatchMode):
    def __init__(self):
        super().__init__(); self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(func.__name__.split(".")[0])
        return func(*args, **(kwargs or {}))


def count(fn, *args):
    with Count() as c:
        fn(*args)
    return c.names


if __name__ == "__main__":
    print("PyTorch", torch.__version__)
    x, r = torch.randn(4, 4096, dtype=torch.bfloat16), torch.randn(4, 4096, dtype=torch.bfloat16)
    LAYERS = 32
    first, rest = 1, LAYERS * 2                          # 第 0 层的第一个没有残差；其余 64 次都带残差
    for dtype in (torch.bfloat16, torch.float32):
        w = torch.ones(4096, dtype=dtype)
        a, b = count(rms_norm, x, w, 1e-5), count(fused_add_rms_norm, x, r, w, 1e-5)
        ok = vllm_c_accepts(x, w)
        total = first + rest if ok else first * len(a) + rest * len(b)
        print(f"weight 是 {str(dtype)[6:]}：vllm_c {'接' if ok else '不接'}，选中 {'vllm_c' if ok else 'native'}，"
              f"每步 {total} 个 kernel")
        print(f"  native 的 rms_norm {len(a)} 个 {a}")
        print(f"  native 的 fused_add_rms_norm {len(b)} 个 {b}")
