"""带反向的假 FP8 线性层：前向存量化后的 x、w，反向先量化梯度，再做两次矩阵乘。

依赖：torch（CPU 即可，2.1 及以上）。在 PyTorch 2.2.2 上跑过，文章里的输出来自这个版本。
运行：python fp8_linear_backward.py

FP8 的舍入是真的（torch.float8_e4m3fn、torch.float8_e5m2），矩阵乘是 float32 的。
对应文章：《低精度训练算子：FP8 与 NVFP4》第八章、第十二章。
"""

import torch
from torch.utils.checkpoint import checkpoint

E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
FP8_MAX = {E4M3: 448.0, E5M2: 57344.0}


def amax_scale(t, dtype):
    """current scaling：这个张量自己的最大绝对值定 scale。全 0 时用 1。"""
    amax = t.abs().max()
    return torch.where(amax > 0, FP8_MAX[dtype] / amax, torch.ones_like(amax))


def to_fp8(t, scale, dtype):
    lim = FP8_MAX[dtype]
    return (t * scale).clamp(-lim, lim).to(dtype)


def matmul(a, b, scale):
    """FP8 矩阵乘的替身：乘和加用 float32，最后一次除掉两个 scale 之积。"""
    return a.float() @ b.float() / scale


class FP8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, sx, sw):
        qx, qw = to_fp8(x, sx, E4M3), to_fp8(w, sw, E4M3)
        ctx.save_for_backward(qx, qw, sx, sw)
        return matmul(qx, qw.t(), sx * sw)

    @staticmethod
    def backward(ctx, g):
        qx, qw, sx, sw = ctx.saved_tensors
        sg = amax_scale(g, E5M2)
        qg = to_fp8(g, sg, E5M2)
        dx = matmul(qg, qw, sg * sw)
        dw = matmul(qg.t(), qx, sg * sx)
        return dx, dw, None, None


class Layer(torch.nn.Module):
    """recipe="current"：每次前向重算 scale；"delayed"：用上一步存下的。"""

    def __init__(self, n_in, n_out, recipe):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(n_out, n_in) * 0.02)
        self.recipe = recipe
        self.register_buffer("scale", torch.ones(2))
        self.amax = torch.zeros(2)

    def forward(self, x):
        w = self.weight
        if self.recipe == "current":
            sx, sw = amax_scale(x.detach(), E4M3), amax_scale(w.detach(), E4M3)
        else:
            sx, sw = self.scale[0].clone(), self.scale[1].clone()
            self.amax = torch.stack([x.detach().abs().max(), w.detach().abs().max()])
        return FP8Linear.apply(x, w, sx, sw)

    def update_scale(self):
        """前向结束时调用：delayed 用这一步的最大值定下一步的 scale。"""
        if self.recipe == "delayed":
            self.scale.copy_(448.0 / self.amax)


def r(t, n=4):
    return [[round(v, n) for v in row] for row in t.tolist()]


def main():
    torch.manual_seed(0)
    print("== 1. 手算例子 ==")
    x = torch.tensor([[0.5, 1.9, -3.0]], requires_grad=True)
    w = torch.tensor([[0.2, -0.1, 0.4], [0.1, 0.35, -0.2]], requires_grad=True)
    g = torch.tensor([[0.5, -0.2]])
    sx, sw, sg = amax_scale(x.detach(), E4M3), amax_scale(w.detach(), E4M3), amax_scale(g, E5M2)
    print(f"scale：x {sx:.2f}  w {sw:.0f}  g {sg:.0f}")
    print("FP8 的 x", r(to_fp8(x.detach(), sx, E4M3).float()), " w", r(to_fp8(w.detach(), sw, E4M3).float()))
    print("FP8 的 g", r(to_fp8(g, sg, E5M2).float()))
    y = FP8Linear.apply(x, w, sx, sw)
    y.backward(g)
    print("y ", r(y), " float32 算", r(x @ w.t()))
    print("dx", r(x.grad), " float32 算", r(g @ w))
    print("dw", r(w.grad), " float32 算", r(g.t() @ x))

    print("== 2. 随机输入：和 float32 的梯度比 ==")
    x = torch.randn(64, 128, requires_grad=True)
    w = (torch.randn(96, 128) * 0.02).requires_grad_()
    g = torch.randn(64, 96) * 1e-3
    y = FP8Linear.apply(x, w, amax_scale(x.detach(), E4M3), amax_scale(w.detach(), E4M3))
    y.backward(g)
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    print(f"相对误差：y {rel(y, x @ w.t()):.1%}  dx {rel(x.grad, g @ w):.1%}  dw {rel(w.grad, g.t() @ x):.1%}")
    print(f"为反向存的字节：FP8 {x.numel() + w.numel()}，float32 {4 * (x.numel() + w.numel())}")

    print("== 3. 重计算：开和关各跑一次，比权重的梯度 ==")
    for recipe in ("current", "delayed"):
        grads = []
        for ckpt in (False, True):
            torch.manual_seed(0)
            layer = Layer(128, 96, recipe)
            for step in range(2):                       # 第 1 步让 delayed 有一个能用的 scale
                torch.manual_seed(10 + step)
                x = (torch.randn(64, 128) * (1 + step)).requires_grad_()
                layer.zero_grad()
                y = checkpoint(layer, x, use_reentrant=False) if ckpt else layer(x)
                layer.update_scale()                    # 前向结束，反向还没开始
                y.square().mean().backward()
            grads.append(layer.weight.grad.clone())
        print(f"  {recipe:8s} 逐位相同 {torch.equal(*grads)}，相对差 {rel(grads[1], grads[0]):.1%}")


if __name__ == "__main__":
    main()
