"""FP8 线性层的前向和反向：量化用 triton_fp8_quant.py 的 kernel，三次矩阵乘共用一个 Triton kernel。

依赖：torch>=2.4、triton>=3.8，同目录要有 triton_fp8_quant.py、fp8_scaling_recipes.py、fp8_linear_backward.py。
运行：
  有 NVIDIA GPU：python triton_fp8_linear.py
  没有 GPU：TRITON_INTERPRET=1 python triton_fp8_linear.py
只对拍，不计时。

对应文章：《低精度训练算子：FP8 与 NVFP4》第八章。
"""

import torch
import triton
import triton.language as tl
from torch import Tensor

import fp8_linear_backward as ref
from triton_fp8_quant import amax_kernel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2


@triton.jit
def cast_kernel(X, Y, AMAX, n, LIM: tl.constexpr, BLOCK: tl.constexpr):
    """按 AMAX 定 scale 再转换；Y 的类型决定转成 E4M3 还是 E5M2。"""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    amax = tl.load(AMAX)
    s = tl.where(amax > 0, LIM / amax, 1.0)
    y = tl.minimum(tl.maximum(tl.load(X + i, mask=mask, other=0.0) * s, -LIM), LIM)
    tl.store(Y + i, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def matmul_kernel(A, B, C, INV, M, N, K, a_i, a_k, b_k, b_j,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """C[i, j] = INV * sum_k A[i, k] * B[k, j]，A、B 是 FP8，各维的步长由调用方给。"""
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        a = tl.load(A + i[:, None] * a_i + k[None, :] * a_k,
                    mask=(i[:, None] < M) & (k[None, :] < K), other=0.0)
        b = tl.load(B + k[:, None] * b_k + j[None, :] * b_j,
                    mask=(k[:, None] < K) & (j[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
    out = acc * tl.load(INV)
    tl.store(C + i[:, None] * N + j[None, :], out, mask=(i[:, None] < M) & (j[None, :] < N))


def quantize(t: Tensor, dtype, block=1024):
    """两遍：先求最大值，再转换。返回 FP8 张量和 1/scale。"""
    t = t.contiguous()
    n, lim = t.numel(), ref.FP8_MAX[dtype]
    amax = torch.zeros(1, device=t.device)
    q = torch.empty(t.shape, dtype=dtype, device=t.device)
    grid = (triton.cdiv(n, block),)
    amax_kernel[grid](t, amax, n, BLOCK=block)
    cast_kernel[grid](t, q, amax, n, LIM=lim, BLOCK=block)
    return q, torch.where(amax > 0, amax / lim, torch.ones_like(amax))


def matmul(a: Tensor, b: Tensor, inv: Tensor, bm=64, bn=64, bk=64):
    (m, k), n = a.shape, b.shape[1]
    c = torch.empty(m, n, device=a.device)
    matmul_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
        a, b, c, inv, m, n, k, a.stride(0), a.stride(1), b.stride(0), b.stride(1), BM=bm, BN=bn, BK=bk)
    return c


def forward_impl(x, w):
    qx, ix = quantize(x, E4M3)
    qw, iw = quantize(w, E4M3)
    return matmul(qx, qw.t(), ix * iw), qx, qw, ix, iw


def backward_impl(g, qx, qw, ix, iw):
    qg, ig = quantize(g, E5M2)
    return matmul(qg, qw, ig * iw), matmul(qg.t(), qx, ig * ix)


def register():
    """注册成算子：前向把反向要用的四样一起返回，反向单独是一个算子。"""
    fwd = torch.library.custom_op("lab::fp8_linear", mutates_args=())(_fwd)
    bwd = torch.library.custom_op("lab::fp8_linear_backward", mutates_args=())(_bwd)

    @fwd.register_fake
    def _(x, w):
        one = x.new_empty(1)
        return x.new_empty(x.shape[0], w.shape[0]), torch.empty_like(x, dtype=E4M3), torch.empty_like(w, dtype=E4M3), one, one.clone()

    @bwd.register_fake
    def _(g, qx, qw, ix, iw):
        return g.new_empty(qx.shape), g.new_empty(qw.shape)

    def setup(ctx, inputs, output):
        ctx.save_for_backward(*output[1:])
        ctx.set_materialize_grads(False)

    def backward(ctx, g, *unused):
        return bwd(g, *ctx.saved_tensors)

    fwd.register_autograd(backward, setup_context=setup)
    return fwd


def _fwd(x: Tensor, w: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    return forward_impl(x, w)


def _bwd(g: Tensor, qx: Tensor, qw: Tensor, ix: Tensor, iw: Tensor) -> tuple[Tensor, Tensor]:
    return backward_impl(g, qx, qw, ix, iw)


class TritonFP8Linear(torch.nn.Linear):
    """只换前向；参数名和 nn.Linear 一样，checkpoint 可以直接互换。"""

    def forward(self, x):
        y = FP8_LINEAR(x.reshape(-1, x.shape[-1]).float(), self.weight.float())[0]
        y = y.reshape(*x.shape[:-1], -1).to(x.dtype)
        return y if self.bias is None else y + self.bias.to(x.dtype)


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


def check(x, w, g):
    """矩阵乘 kernel 用参考实现量化好的数，和参考实现比；量化单独数有几个数不同。"""
    sx, sw, sg = ref.amax_scale(x, E4M3), ref.amax_scale(w, E4M3), ref.amax_scale(g, E5M2)
    rx, rw, rg = ref.to_fp8(x, sx, E4M3), ref.to_fp8(w, sw, E4M3), ref.to_fp8(g, sg, E5M2)
    ix, iw, ig = ((1 / s).reshape(1) for s in (sx, sw, sg))
    pairs = ((matmul(rx, rw.t(), ix * iw), ref.matmul(rx, rw.t(), sx * sw)),
             (matmul(rg, rw, ig * iw), ref.matmul(rg, rw, sg * sw)),
             (matmul(rg.t(), rx, ig * ix), ref.matmul(rg.t(), rx, sg * sx)))
    same = [(quantize(t, d)[0].float() != q.float()).sum().item() for t, d, q in ((x, E4M3, rx), (w, E4M3, rw), (g, E5M2, rg))]
    print("  三次矩阵乘和参考实现的相对差", ["%.1e" % rel(a, b) for a, b in pairs])
    print("  x、w、g 转成 FP8 后不同的个数", same, " 总数", [x.numel(), w.numel(), g.numel()])


def main():
    torch.manual_seed(0)
    x = torch.tensor([[0.5, 1.9, -3.0]], device=DEVICE)
    w = torch.tensor([[0.2, -0.1, 0.4], [0.1, 0.35, -0.2]], device=DEVICE)
    g = torch.tensor([[0.5, -0.2]], device=DEVICE)
    print("== 1. 手算例子 ==")
    y, *saved = forward_impl(x, w)
    dx, dw = backward_impl(g, *saved)
    print("  y ", ref.r(y), "\n  dx", ref.r(dx), "\n  dw", ref.r(dw))
    check(x, w, g)
    print("== 2. 70 × 130 的随机输入（不是块大小的整数倍）==")
    x, w, g = torch.randn(70, 130, device=DEVICE), torch.randn(90, 130, device=DEVICE) * 0.02, torch.randn(70, 90, device=DEVICE) * 1e-3
    check(x, w, g)
    print("== 3. 注册成算子，装进模块 ==")
    if FP8_LINEAR is None:
        print("PyTorch", torch.__version__, "没有 torch.library.custom_op，跳过注册那一段")
        return
    layer = TritonFP8Linear(130, 90, bias=False, device=DEVICE)
    layer(x).sum().backward()
    print("经模块反向，weight.grad 的形状", tuple(layer.weight.grad.shape))


FP8_LINEAR = register() if hasattr(torch.library, "custom_op") else None

if __name__ == "__main__":
    main()
