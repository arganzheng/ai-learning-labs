"""最小的带反向 RMSNorm：前向、反向各一个 Triton kernel，用 torch.library.custom_op 接成一个算子。

前向：一个 program 算一行，写 y 和这一行的 rstd（= r = 1/sqrt(mean(x²)+eps)），rstd 留给反向。
反向：dx 只用本行的数，按行算；dw = Σ_行 g·x·r 要跨行求和，分两步：
  ① 每个 program 负责连续的若干行，在寄存器里把这几行的 g·x·r 加起来，写一行部分和 → dw_part[P, N]；
  ② dw_part 按列求和（torch.sum）。两步都按固定顺序加，同样的输入每次得到逐位相同的 dw。
  ATOMIC=True 时改成每个 program 用 tl.atomic_add 直接加进同一行，加的先后由调度决定，只作对照。
结构照同目录 rmsnorm_custom_op.py（第五章第 3 节）：前向多返回 rstd；反向本身也做成一个 custom_op。

依赖：torch>=2.4（torch.library.custom_op）、triton>=3.8。
运行：
  有 NVIDIA GPU：python triton_rmsnorm_fwd_bwd.py
  没有 GPU：    TRITON_INTERPRET=1 python triton_rmsnorm_fwd_bwd.py
               （解释器在 CPU 上逐个 program 执行，慢，所以默认尺寸很小，几秒内跑完）
对拍：同目录 rmsnorm_backward.py 的原语版 rms_norm_primitives（float64、autograd 求梯度）。只对拍，不计时。

对应文章：《算子开发（11）：带反向的算子》第五章第 6 节。
"""

import torch
import triton
import triton.language as tl
from torch import Tensor

from rmsnorm_backward import rms_norm_primitives

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@triton.jit
def rms_fwd_kernel(X, W, Y, RSTD, stride, N, eps, BLOCK_N: tl.constexpr, ACC: tl.constexpr):
    row = tl.program_id(0)                                   # 一个 program 一行
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N                                          # BLOCK_N 是 2 的幂，N 不一定是
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(ACC)
    w = tl.load(W + cols, mask=mask, other=0.0).to(ACC)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)            # 掩掉的列是 0，不进平方和
    tl.store(RSTD + row, r)                                  # 每行一个数，留给反向
    tl.store(Y + row * stride + cols, (x * r * w).to(Y.dtype.element_ty), mask=mask)


@triton.jit
def rms_bwd_kernel(DY, X, W, RSTD, DX, DW_PART, stride, M, N, ROWS_PER_PROG,
                   BLOCK_N: tl.constexpr, ACC: tl.constexpr, ATOMIC: tl.constexpr):
    pid = tl.program_id(0)                                   # 一个 program 连续的若干行
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    w = tl.load(W + cols, mask=mask, other=0.0).to(ACC)      # weight 只读一次
    dw_acc = tl.zeros([BLOCK_N], dtype=ACC)                  # 这几行 dw 的部分和，在寄存器里
    row_start = pid * ROWS_PER_PROG
    row_end = tl.minimum(row_start + ROWS_PER_PROG, M)       # 最后一个 program 可能不满
    for row in range(row_start, row_end):
        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(ACC)
        g = tl.load(DY + row * stride + cols, mask=mask, other=0.0).to(ACC)
        r = tl.load(RSTD + row).to(ACC)
        gw = g * w
        s = tl.sum(gw * x, axis=0)                           # 行内规约：Σ g·w·x
        dx = gw * r - x * (r * r * r * s / N)
        tl.store(DX + row * stride + cols, dx.to(DX.dtype.element_ty), mask=mask)
        dw_acc += g * x * r                                  # 跨行：只在本 program 内累加
    if ATOMIC:
        tl.atomic_add(DW_PART + cols, dw_acc, mask=mask)     # 对照：所有 program 加进同一行
    else:
        tl.store(DW_PART + pid * N + cols, dw_acc, mask=mask)  # ① 部分和写进第 pid 行


def _acc(dtype):
    return (tl.float64, torch.float64) if dtype == torch.float64 else (tl.float32, torch.float32)


@torch.library.custom_op("lab::rms_norm_triton", mutates_args=())
def rms_norm_triton_op(x: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    N = x.shape[-1]
    x2 = x.reshape(-1, N).contiguous()
    M = x2.shape[0]
    y = torch.empty_like(x2)
    rstd = torch.empty(M, dtype=_acc(x.dtype)[1], device=x.device)
    rms_fwd_kernel[(M,)](x2, weight, y, rstd, N, N, eps,
                         BLOCK_N=triton.next_power_of_2(N), ACC=_acc(x.dtype)[0])
    return y.view(x.shape), rstd.view(*x.shape[:-1], 1)


@rms_norm_triton_op.register_fake
def _(x, weight, eps):
    return x.new_empty(x.shape), x.new_empty(*x.shape[:-1], 1, dtype=_acc(x.dtype)[1])


@torch.library.custom_op("lab::rms_norm_triton_bwd", mutates_args=())
def rms_norm_triton_bwd(dy: Tensor, x: Tensor, weight: Tensor, rstd: Tensor,
                        num_programs: int, atomic: bool = False) -> tuple[Tensor, Tensor]:
    N = x.shape[-1]
    x2 = x.reshape(-1, N).contiguous()
    dy2 = dy.reshape(-1, N).contiguous()                     # 传回来的梯度可能是 stride 0 的视图
    M = x2.shape[0]
    rows_per_prog = triton.cdiv(M, num_programs)
    grid = triton.cdiv(M, rows_per_prog)                     # 不开空的 program
    dx = torch.empty_like(x2)
    dw_part = torch.zeros(1 if atomic else grid, N, dtype=rstd.dtype, device=x.device)
    rms_bwd_kernel[(grid,)](dy2, x2, weight, rstd, dx, dw_part, N, M, N, rows_per_prog,
                            BLOCK_N=triton.next_power_of_2(N), ACC=_acc(x.dtype)[0], ATOMIC=atomic)
    return dx.view(x.shape), dw_part.sum(0).to(weight.dtype)  # ② 第二步：按列求和


@rms_norm_triton_bwd.register_fake
def _(dy, x, weight, rstd, num_programs, atomic=False):
    return x.new_empty(x.shape), weight.new_empty(weight.shape)


def default_programs(device):
    if device.type == "cuda":
        return torch.cuda.get_device_properties(device).multi_processor_count
    return 3                                                 # 解释器：故意取 3，让行数除不尽


def setup_context(ctx, inputs, output):
    x, weight, eps = inputs
    _, rstd = output
    ctx.mark_non_differentiable(rstd)
    ctx.save_for_backward(x, weight, rstd)


def backward(ctx, grad_y, grad_rstd):
    x, weight, rstd = ctx.saved_tensors
    dx, dw = rms_norm_triton_bwd(grad_y, x, weight, rstd, default_programs(x.device))
    return dx, dw, None


rms_norm_triton_op.register_autograd(backward, setup_context=setup_context)


def rms_norm_triton(x, weight, eps=1e-5):
    y, _ = rms_norm_triton_op(x, weight, eps)
    return y


def grads(fn, x, w, g, eps):
    x = x.detach().clone().requires_grad_(True)
    w = w.detach().clone().requires_grad_(True)
    y = fn(x, w, eps)
    y.backward(g)
    return y.detach(), x.grad, w.grad


def main():
    eps = 1e-5
    f64 = dict(dtype=torch.float64, device=DEVICE)
    print("device:", DEVICE)

    # 1) 第二章的四个数
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], **f64)
    w = torch.tensor([1.0, 0.5, 1.7, 1.0], **f64)
    g = torch.tensor([[1.0, 0.0, -1.0, 2.0]], **f64)
    y, dx, dw = grads(rms_norm_triton, x, w, g, eps)
    print("(d) Triton 版")
    print("  y      ", [round(v, 6) for v in y.flatten().tolist()])
    print("  x.grad ", [round(v, 6) for v in dx.flatten().tolist()])
    print("  w.grad ", [round(v, 6) for v in dw.tolist()])

    # 2) 和 CPU 参考对拍：N 不是 2 的幂、行数除不尽 program 数、多维输入
    torch.manual_seed(0)
    for shape in [(7, 6), (5, 20), (2, 3, 33)]:
        for dtype in (torch.float64, torch.float32):
            x = torch.randn(shape, dtype=dtype, device=DEVICE)
            w = torch.randn(shape[-1], dtype=dtype, device=DEVICE)
            g = torch.randn(shape, dtype=dtype, device=DEVICE)
            got = grads(rms_norm_triton, x, w, g, eps)
            ref = grads(rms_norm_primitives, *(t.cpu().double() for t in (x, w, g)), eps)
            tol = 1e-10 if dtype == torch.float64 else 1e-5      # eps 以 fp32 标量传进 kernel
            errs = [(a.cpu().double() - b).abs().max().item() for a, b in zip(got, ref)]
            ok = all(torch.allclose(a.cpu().double(), b, atol=tol, rtol=tol) for a, b in zip(got, ref))
            name = str(dtype).replace("torch.", "")
            print(f"  {str(shape):<11} {name:<8} max|Δ| y {errs[0]:.1e}  dx {errs[1]:.1e}"
                  f"  dw {errs[2]:.1e}  allclose {ok}")

    # 3) 直接调反向算子：7 行分给 1、3、4 个 program（每个 program 3 行时最后一个只有 1 行）
    x = torch.randn(7, 6, **f64)
    w = torch.randn(6, **f64)
    g = torch.randn(7, 6, **f64)
    _, rstd = rms_norm_triton_op(x, w, eps)
    _, ref_dx, ref_dw = grads(rms_norm_primitives, x.cpu(), w.cpu(), g.cpu(), eps)
    for p in (1, 3, 4):
        dx, dw = rms_norm_triton_bwd(g, x, w, rstd, p)
        print(f"  num_programs={p}  max|Δ| dx {(dx.cpu() - ref_dx).abs().max().item():.1e}"
              f"  dw {(dw.cpu() - ref_dw).abs().max().item():.1e}")

    # 4) gradcheck（float64）与 opcheck
    xs = torch.randn(3, 5, **f64, requires_grad=True)
    ws = torch.randn(5, **f64, requires_grad=True)
    check = torch.autograd.gradcheck(lambda a, b: rms_norm_triton(a, b, eps), (xs, ws))
    print("gradcheck (d)：", check)
    xf = torch.randn(7, 6, device=DEVICE, requires_grad=True)
    wf = torch.randn(6, device=DEVICE, requires_grad=True)
    for name, status in torch.library.opcheck(rms_norm_triton_op, (xf, wf, eps),
                                              raise_exception=False).items():
        print(f"opcheck {name}: {status}")

    # 5) 两步归约与 atomic_add：同一输入反向两次，dw 是否逐位相同
    x = torch.randn(512, 1000, device=DEVICE)
    w = torch.randn(1000, device=DEVICE)
    g = torch.randn(512, 1000, device=DEVICE)
    _, rstd = rms_norm_triton_op(x, w, eps)
    p = default_programs(x.device)
    for atomic in (False, True):
        dw1 = rms_norm_triton_bwd(g, x, w, rstd, p, atomic)[1]
        dw2 = rms_norm_triton_bwd(g, x, w, rstd, p, atomic)[1]
        label = "atomic_add" if atomic else "两步归约 "
        print(f"  {label} programs={p}  两次 dw 逐位相同 {torch.equal(dw1, dw2)}")


if __name__ == "__main__":
    main()
