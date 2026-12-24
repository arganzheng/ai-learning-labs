"""自己写的融合 AdamW：一个 Triton kernel，一个线程把一个元素的整个公式算完；登记成原地算子，接进 MyAdamW。

依赖：torch>=2.4（torch.library.custom_op）、triton>=3.8。
运行：
  有 NVIDIA GPU：python triton_adamw.py
  没有 GPU：    TRITON_INTERPRET=1 python triton_adamw.py（解释器在 CPU 上逐个 program 执行）
只对拍，不计时。

对应文章：《算子开发（12）：融合优化器》第四、七章。
"""

from typing import Sequence

import torch
import triton
import triton.language as tl
from torch import Tensor

import adamw_three_ways as ways

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LAUNCHES = 0


@triton.jit
def adamw_kernel(P, G, M, V, numel, lr, beta1, beta2, eps, weight_decay, bc1, bc2_sqrt, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)       # 这个 program 负责的一段
    mask = i < numel
    p = tl.load(P + i, mask=mask, other=0.0)
    g = tl.load(G + i, mask=mask, other=0.0)
    m = tl.load(M + i, mask=mask, other=0.0)
    v = tl.load(V + i, mask=mask, other=0.0)
    p = p * (1.0 - lr * weight_decay)
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * g * g
    p = p - lr * (m / bc1) / (tl.sqrt(v) / bc2_sqrt + eps)
    tl.store(P + i, p, mask=mask)
    tl.store(M + i, m, mask=mask)
    tl.store(V + i, v, mask=mask)


@torch.library.custom_op("lab::fused_adamw_", mutates_args=("params", "exp_avgs", "exp_avg_sqs"))
def fused_adamw_(params: Sequence[Tensor], grads: Sequence[Tensor], exp_avgs: Sequence[Tensor],
                 exp_avg_sqs: Sequence[Tensor], step: int, *, lr: float, beta1: float, beta2: float,
                 eps: float, weight_decay: float, block: int = 1024) -> None:
    global LAUNCHES
    bc1, bc2_sqrt = 1 - beta1**step, (1 - beta2**step) ** 0.5
    for p, g, m, v in zip(params, grads, exp_avgs, exp_avg_sqs):
        n = p.numel()
        adamw_kernel[(triton.cdiv(n, block),)](
            p, g, m, v, n, lr, beta1, beta2, eps, weight_decay, bc1, bc2_sqrt, BLOCK=block)
        LAUNCHES += 1


def flatten(params):
    """把一组参数搬进一整块连续内存，参数变成这块内存上的视图。之后一次启动就能更新全部。"""
    flat = torch.cat([p.detach().reshape(-1) for p in params])
    off = 0
    for p in params:
        p.data = flat[off:off + p.numel()].view_as(p)
        off += p.numel()
    return flat


if __name__ == "__main__":
    print("schema:", fused_adamw_._opoverload._schema)
    torch.manual_seed(0)
    shapes = [(4,), (3, 5), (1,), (40, 50)]
    params0 = [torch.randn(s, device=DEVICE) for s in shapes]
    grad_seq = [[torch.randn(s, device=DEVICE) for s in shapes] for _ in range(5)]
    ref, ref_opt = ways.run_optimizer(torch.optim.AdamW, params0, grad_seq, foreach=False)

    print("== 1. 接进 MyAdamW，走 5 步，和 torch.optim.AdamW 比（float32）==")
    ways.KERNELS["triton"] = lambda ps, gs, ms, vs, step, **hp: fused_adamw_(ps, gs, ms, vs, step, **hp)
    got, opt = ways.run_optimizer(ways.MyAdamW, params0, grad_seq, impl="triton")
    print(f"  参数最大误差 {ways.max_abs_diff(got, ref):.1e}")
    for k in ("exp_avg", "exp_avg_sq"):
        a = [s[k] for s in opt.state.values()]
        b = [s[k] for s in ref_opt.state.values()]
        print(f"  {k} 最大误差 {ways.max_abs_diff(a, b):.1e}")
    print(f"  4 个张量、5 步，启动 kernel {LAUNCHES} 次")

    print("== 2. 先拼成一整块，一步只启动一次 ==")
    LAUNCHES = 0
    ps = [p.clone() for p in params0]
    flat = flatten(ps)
    m, v = torch.zeros_like(flat), torch.zeros_like(flat)
    hp = dict(lr=ways.HP["lr"], beta1=ways.HP["beta1"], beta2=ways.HP["beta2"], eps=ways.HP["eps"],
              weight_decay=ways.HP["weight_decay"])
    for t, grads in enumerate(grad_seq, 1):
        fused_adamw_([flat], [torch.cat([g.reshape(-1) for g in grads])], [m], [v], t, **hp)
    print(f"  参数最大误差 {ways.max_abs_diff(ps, ref):.1e}，启动 kernel {LAUNCHES} 次")
