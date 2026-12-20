"""AdamW 一步的三种写法：单张量循环、foreach、逐元素融合；与 torch.optim.AdamW 逐步比对。

依赖：torch（CPU 即可）+ 标准库。
版本要求：在 PyTorch 2.2.2 上跑过，文章里的输出来自这个版本。
      第 2 段最后一行调 torch.optim.AdamW(fused=True)：2.2.2 的 fused 只支持 cuda / xpu，
      CPU 上抛 RuntimeError，脚本接住后打印报错原文；v2.14.0 的 fused 支持 CPU，
      在那样的版本上这一行打印的是差值。
运行：python adamw_three_ways.py
      随机数固定了种子 0，重跑输出不变。

对应文章：《算子开发（08）：训练特有的算子》第二、三、六章。

脚本分四段：
  1. 手算例子：2 个参数、两步，打印 m、v、p；
  2. 三种写法与 torch.optim.AdamW 在随机张量上跑 5 步，比最大绝对误差；
  3. 把三种写法接进一个 torch.optim.Optimizer 子类；
  4. 优化器状态进 checkpoint：存、读、接着走一步。
"""

import io

import torch

HP = dict(lr=0.01, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1)


# ---------- 三种写法 ----------


def adamw_single(params, grads, ms, vs, step, *, lr, beta1, beta2, eps, weight_decay):
    """单张量循环版：对每个参数张量依次做 8 个张量运算。"""
    bc1 = 1 - beta1**step
    bc2_sqrt = (1 - beta2**step) ** 0.5
    for p, g, m, v in zip(params, grads, ms, vs):
        p.mul_(1 - lr * weight_decay)
        m.lerp_(g, 1 - beta1)
        v.mul_(beta2)
        v.addcmul_(g, g, value=1 - beta2)
        denom = v.sqrt()
        denom.div_(bc2_sqrt)
        denom.add_(eps)
        p.addcdiv_(m, denom, value=-lr / bc1)


def adamw_foreach(params, grads, ms, vs, step, *, lr, beta1, beta2, eps, weight_decay):
    """foreach 版：同样的 8 个运算，每个运算一次处理整个张量列表。"""
    bc1 = 1 - beta1**step
    bc2_sqrt = (1 - beta2**step) ** 0.5
    torch._foreach_mul_(params, 1 - lr * weight_decay)
    torch._foreach_lerp_(ms, grads, 1 - beta1)
    torch._foreach_mul_(vs, beta2)
    torch._foreach_addcmul_(vs, grads, grads, 1 - beta2)
    denoms = torch._foreach_sqrt(vs)
    torch._foreach_div_(denoms, bc2_sqrt)
    torch._foreach_add_(denoms, eps)
    torch._foreach_addcdiv_(params, ms, denoms, -lr / bc1)


def adamw_fused_reference(params, grads, ms, vs, step, *, lr, beta1, beta2, eps, weight_decay):
    """融合版的参考实现：每个元素读 p、g、m、v 各一次，算完写回 p、m、v 各一次。

    真正的融合 kernel 里，这个循环体由 GPU 上的每个线程执行；这里用 Python
    逐元素循环模拟，只用于很小的张量。
    """
    bc1 = 1 - beta1**step
    bc2_sqrt = (1 - beta2**step) ** 0.5
    for p, g, m, v in zip(params, grads, ms, vs):
        pf, gf, mf, vf = p.view(-1), g.view(-1), m.view(-1), v.view(-1)
        for i in range(pf.numel()):
            x = pf[i].item()
            gi = gf[i].item()
            mi = mf[i].item()
            vi = vf[i].item()
            x -= lr * weight_decay * x
            mi = beta1 * mi + (1 - beta1) * gi
            vi = beta2 * vi + (1 - beta2) * gi * gi
            denom = vi**0.5 / bc2_sqrt + eps
            x -= (lr / bc1) * mi / denom
            pf[i] = x
            mf[i] = mi
            vf[i] = vi


KERNELS = {
    "single": adamw_single,
    "foreach": adamw_foreach,
    "fused": adamw_fused_reference,
}


# ---------- 接进 torch.optim.Optimizer ----------


class MyAdamW(torch.optim.Optimizer):
    """把上面的函数接成一个优化器。状态放在 self.state[p] 里，随 state_dict() 保存。"""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2, impl="foreach"):
        if impl not in KERNELS:
            raise ValueError(f"unknown impl: {impl}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, impl=impl)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params, grads, ms, vs = [], [], [], []
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                params.append(p)
                grads.append(p.grad)
                ms.append(state["exp_avg"])
                vs.append(state["exp_avg_sq"])
            if not params:
                continue
            # 简化：假定同一组里的参数步数相同（每一步都有梯度）
            step = self.state[params[0]]["step"]
            beta1, beta2 = group["betas"]
            KERNELS[group["impl"]](
                params,
                grads,
                ms,
                vs,
                step,
                lr=group["lr"],
                beta1=beta1,
                beta2=beta2,
                eps=group["eps"],
                weight_decay=group["weight_decay"],
            )
        return loss


# ---------- 辅助 ----------


def run_functional(kernel, params0, grad_seq):
    params = [p.clone() for p in params0]
    ms = [torch.zeros_like(p) for p in params]
    vs = [torch.zeros_like(p) for p in params]
    for step, grads in enumerate(grad_seq, start=1):
        kernel(params, grads, ms, vs, step, **HP)
    return params, ms, vs


def make_optimizer(cls, params, **extra):
    return cls(
        params,
        lr=HP["lr"],
        betas=(HP["beta1"], HP["beta2"]),
        eps=HP["eps"],
        weight_decay=HP["weight_decay"],
        **extra,
    )


def run_optimizer(cls, params0, grad_seq, **extra):
    params = [torch.nn.Parameter(p.clone()) for p in params0]
    opt = make_optimizer(cls, params, **extra)
    for grads in grad_seq:
        for p, g in zip(params, grads):
            p.grad = g.clone()
        opt.step()
    return [p.detach() for p in params], opt


def max_abs_diff(xs, ys):
    return max((x - y).abs().max().item() for x, y in zip(xs, ys))


def roundtrip(obj):
    """torch.save 再 torch.load，模拟写 checkpoint、读 checkpoint。"""
    buf = io.BytesIO()
    torch.save(obj, buf)
    buf.seek(0)
    return torch.load(buf)


def main():
    torch.set_printoptions(precision=8)
    f64 = torch.float64

    # 1. 手算例子
    print("== 1. 手算例子：2 个参数、两步 ==")
    params = [torch.tensor([1.0, -0.5], dtype=f64)]
    ms = [torch.zeros(2, dtype=f64)]
    vs = [torch.zeros(2, dtype=f64)]
    grad_seq = [
        [torch.tensor([0.2, -0.01], dtype=f64)],
        [torch.tensor([0.1, -0.03], dtype=f64)],
    ]
    for step, grads in enumerate(grad_seq, start=1):
        adamw_single(params, grads, ms, vs, step, **HP)
        print(f"step {step}: m = {ms[0].tolist()}")
        print(f"        v = {vs[0].tolist()}")
        print(f"        p = {params[0].tolist()}")

    # 2. 三种写法与 torch.optim.AdamW 比对
    print("== 2. 与 torch.optim.AdamW 比对（float64，4 个张量，5 步）==")
    torch.manual_seed(0)
    shapes = [(4, 3), (3,), (2, 5), (1,)]
    params0 = [torch.randn(s, dtype=f64) for s in shapes]
    grad_seq = [[torch.randn(s, dtype=f64) for s in shapes] for _ in range(5)]
    ref, _ = run_optimizer(torch.optim.AdamW, params0, grad_seq, foreach=False)
    for name, kernel in KERNELS.items():
        got, _, _ = run_functional(kernel, params0, grad_seq)
        print(f"{name:8s} vs torch.optim.AdamW(foreach=False): {max_abs_diff(got, ref):.3e}")
    got, _ = run_optimizer(torch.optim.AdamW, params0, grad_seq, foreach=True)
    print(f"torch.optim.AdamW(foreach=True) vs (foreach=False): {max_abs_diff(got, ref):.3e}")
    try:
        got, _ = run_optimizer(torch.optim.AdamW, params0, grad_seq, fused=True)
        print(f"torch.optim.AdamW(fused=True) vs (foreach=False): {max_abs_diff(got, ref):.3e}")
    except RuntimeError as e:
        print(f"torch.optim.AdamW(fused=True) 在这个版本的 CPU 上不可用：{e}")

    # 3. 接成优化器
    print("== 3. MyAdamW（三种 impl）vs torch.optim.AdamW ==")
    for impl in KERNELS:
        got, _ = run_optimizer(MyAdamW, params0, grad_seq, impl=impl)
        print(f"MyAdamW(impl={impl!r}): {max_abs_diff(got, ref):.3e}")

    # 4. 状态进 checkpoint
    print("== 4. 优化器状态进 checkpoint ==")
    params_a = [torch.nn.Parameter(p.clone()) for p in params0]
    opt_a = make_optimizer(MyAdamW, params_a, impl="foreach")
    for grads in grad_seq[:4]:
        for p, g in zip(params_a, grads):
            p.grad = g.clone()
        opt_a.step()
    sd = opt_a.state_dict()
    print("state_dict 的键：", list(sd.keys()))
    print("state[0] 的键：", list(sd["state"][0].keys()), "step =", sd["state"][0]["step"])
    print("param_groups[0]：", {k: v for k, v in sd["param_groups"][0].items()})
    ckpt = roundtrip({"params": [p.detach() for p in params_a], "optim": sd})

    def resume(load_optim_state):
        params = [torch.nn.Parameter(p.clone()) for p in ckpt["params"]]
        opt = make_optimizer(MyAdamW, params, impl="foreach")
        if load_optim_state:
            opt.load_state_dict(roundtrip(ckpt["optim"]))
        for p, g in zip(params, grad_seq[4]):
            p.grad = g.clone()
        opt.step()
        return [p.detach() for p in params]

    for p, g in zip(params_a, grad_seq[4]):
        p.grad = g.clone()
    opt_a.step()
    uninterrupted = [p.detach() for p in params_a]
    print(f"恢复了优化器状态，第 5 步与不中断的差：{max_abs_diff(resume(True), uninterrupted):.3e}")
    print(f"只恢复参数，第 5 步与不中断的差：{max_abs_diff(resume(False), uninterrupted):.3e}")


if __name__ == "__main__":
    main()
