"""把 float32 张量转成 FP8（E4M3）的三个 Triton kernel，对应三种定 scale 的办法。

  quant_kernel：用给定的 scale 转换，顺带把这个张量的 amax 用 atomic_max 写进一个格子（delayed scaling）；
  amax_kernel ：只求 amax（current scaling 在转换之前多跑的那一遍）；
  mxfp8_kernel：每 32 个数一块，块内求 amax、定 E8M0、转换，张量只读一遍（MXFP8）。

依赖：torch>=2.4、triton>=3.8。
运行：
  有 NVIDIA GPU：python triton_fp8_quant.py
  没有 GPU：    TRITON_INTERPRET=1 python triton_fp8_quant.py
只对拍，不计时。参考实现是同目录 fp8_scaling_recipes.py。

对应文章：《算子开发（13）：FP8 训练算子：缩放系数从哪来》第七章。
"""

import torch
import triton
import triton.language as tl

from fp8_scaling_recipes import cast_e4m3, qdq_mxfp8

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@triton.jit
def quant_kernel(X, Y, SCALE, AMAX, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    x = tl.load(X + i, mask=mask, other=0.0)
    s = tl.load(SCALE)
    y = tl.minimum(tl.maximum(x * s, -448.0), 448.0)         # 先截断，超出的变成 ±448
    tl.store(Y + i, y.to(tl.float8e4nv), mask=mask)
    tl.atomic_max(AMAX, tl.max(tl.abs(x), axis=0))           # 顺带求 amax，留给下一步


@triton.jit
def amax_kernel(X, AMAX, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, mask=i < n, other=0.0)
    tl.atomic_max(AMAX, tl.max(tl.abs(x), axis=0))


@triton.jit
def mxfp8_kernel(X, Y, E, stride_x, stride_y, stride_e):
    row, blk = tl.program_id(0), tl.program_id(1)            # 一个 program 管一行里的一块
    col = blk * 32 + tl.arange(0, 32)
    x = tl.load(X + row * stride_x + col)
    ratio = tl.max(tl.abs(x), axis=0) * (1.0 / 448.0)
    bits = ratio.to(tl.int32, bitcast=True)
    e = bits >> 23                                           # float32 的指数位，偏置也是 127
    e = tl.where((bits & 0x7FFFFF) != 0, e + 1, e)           # 有尾数就向上取一档
    inv = ((254 - e) << 23).to(tl.float32, bitcast=True)     # 2 的 -(e-127) 次方
    y = tl.minimum(tl.maximum(x * inv, -448.0), 448.0)
    tl.store(Y + row * stride_y + col, y.to(tl.float8e4nv))
    tl.store(E + row * stride_e + blk, e.to(tl.uint8))


def quantize(x, scale, amax, block=64):
    y = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    n = x.numel()
    quant_kernel[(triton.cdiv(n, block),)](x, y, scale, amax, n, BLOCK=block)
    return y


def current(x, block=64):
    amax = torch.zeros(1, device=x.device)
    amax_kernel[(triton.cdiv(x.numel(), block),)](x, amax, x.numel(), BLOCK=block)
    scale = 448.0 / amax
    return quantize(x, scale, torch.zeros(1, device=x.device), block), scale


def mxfp8(x):
    m, k = x.shape
    y = torch.empty(m, k, dtype=torch.float8_e4m3fn, device=x.device)
    e = torch.empty(m, k // 32, dtype=torch.uint8, device=x.device)
    mxfp8_kernel[(m, k // 32)](x, y, e, x.stride(0), y.stride(0), e.stride(0))
    return y, e


def compare(name, got, ref, z):
    """z 是转换前的数。Triton 3.9.0 的解释器转 FP8 时，尾数进位（如 1.95 进到 2.0）可能丢掉，单独数出来。"""
    diff = got != ref
    carry = torch.frexp(z.abs())[0] >= 0.96875               # 舍入后要进到下一个 2 的幂
    print(f"  {name}：不同 {int(diff.sum())} 个，其中解释器丢进位 {int((diff & carry).sum())} 个，其余 {int((diff & ~carry).sum())} 个")


if __name__ == "__main__":
    torch.manual_seed(0)
    print("== 1. delayed：用上一步的 scale，顺带记下 amax ==")
    x = torch.tensor([0.5, 1.9, -3.0], device=DEVICE)
    amax = torch.zeros(1, device=DEVICE)
    y = quantize(x, torch.tensor([179.2], device=DEVICE), amax)
    print("  FP8 的值", y.float().tolist(), " 记下的 amax", amax.item())
    print("== 2. current：先求 amax，再转换 ==")
    y, scale = current(x)
    print(f"  scale {scale.item():.2f}  FP8 的值", y.float().tolist())
    big = torch.randn(1000, device=DEVICE)
    y, scale = current(big)
    compare("1000 个随机数和参考实现比", y.float(), cast_e4m3(big * scale), big * scale)
    print("== 3. MXFP8：每 32 个一块 ==")
    g = torch.randn(8, 256, device=DEVICE) * torch.tensor([10.0**-i for i in range(8)], device=DEVICE)[:, None]
    y, e = mxfp8(g)
    ref, code = qdq_mxfp8(g)
    unit = torch.exp2(e.float() - 127).repeat_interleave(32, dim=1)
    print("  E8M0 字节不同的个数", int((e.long() != code).sum()))
    compare("8 × 256 个数和参考实现比", y.float() * unit, ref, g / unit)
    print("  每行第 0 块的 E8M0 字节", e[:, 0].tolist())
