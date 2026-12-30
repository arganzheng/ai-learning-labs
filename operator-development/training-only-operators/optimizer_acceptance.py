"""优化器的两条验收：没有梯度的一步、溢出的一步。

依赖：torch（CPU 即可）；同目录的 adamw_three_ways.py。
溢出的一步用 torch.optim.AdamW(fused=True)，要这个设备上有融合实现；没有就跳过并说明。
运行：python optimizer_acceptance.py

对应文章：《算子开发（12）：融合优化器》第十章。
"""

import copy

import torch

from adamw_three_ways import KERNELS, MyAdamW


def snapshot(p, opt):
    return copy.deepcopy([p.detach(), dict(opt.state[p])])


def same(a, b):
    return torch.equal(a[0], b[0]) and all(torch.equal(torch.as_tensor(a[1][k]), torch.as_tensor(b[1][k])) for k in a[1])


def main():
    print("== 1. 没有梯度的一步 ==")
    for impl in KERNELS:
        a, b = (torch.nn.Parameter(torch.ones(3, dtype=torch.float64) * k) for k in (1, 2))
        opt = MyAdamW([a, b], lr=0.01, impl=impl)
        a.grad, b.grad = torch.ones_like(a), torch.ones_like(b)
        opt.step()
        before_a, before_b = snapshot(a, opt), snapshot(b, opt)
        a.grad = None                                     # 第 2 步 a 没有梯度
        opt.step()
        print(f"  {impl:8s} a 没动 {same(before_a, snapshot(a, opt))}，b 动了 {not same(before_b, snapshot(b, opt))}，"
              f"步数 a={opt.state[a]['step']} b={opt.state[b]['step']}")

    print("== 2. 溢出的一步 ==")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p = torch.nn.Parameter(torch.ones(3, device=dev))
    try:
        opt = torch.optim.AdamW([p], lr=0.01, fused=True)
        opt.grad_scale = opt.found_inf = None
        p.grad = torch.full_like(p, 512.0)
        opt.grad_scale, opt.found_inf = torch.tensor(1024.0, device=dev), torch.tensor(0.0, device=dev)
        opt.step()
        before = snapshot(p, opt)
        p.grad = torch.tensor([float("inf"), 1.0, 1.0], device=dev)
        opt.found_inf = torch.tensor(1.0, device=dev)
        opt.step()
        print(f"  参数、m、v、步数都没动 {same(before, snapshot(p, opt))}，步数 {opt.state[p]['step'].item():.0f}")
    except RuntimeError as e:
        print(f"  跳过：PyTorch {torch.__version__} 在 {dev} 上没有 fused AdamW（{str(e).splitlines()[0][:60]}…）")


if __name__ == "__main__":
    main()
