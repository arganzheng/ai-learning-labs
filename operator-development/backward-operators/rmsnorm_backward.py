"""RMSNorm 的两种带反向的写法：
(a) 原语版：前向用可求导的原语拼，反向由 autograd 自动得到；
(b) torch.autograd.Function 版：前向、反向各写一个函数，只保存 x、weight、r。
先在四个数上核对手算的梯度，再用 gradcheck 验证 (b)，最后数两种写法为反向保存的张量。

依赖：torch（CPU 即可）+ 标准库。
版本要求：在 PyTorch 2.2.2 上跑过，文章里的输出来自这个版本；用到的接口 2.0 起都有。
运行：python rmsnorm_backward.py
      gradcheck 和保存张量一段的随机输入固定了种子 0，重跑输出不变。

对应文章：《算子开发（11）：带反向的算子》第二、五章。
"""

import torch
from torch.autograd.function import once_differentiable


def rms_norm_primitives(x, weight, eps):
    """(a) 原语版：pow、mean、add、rsqrt、两次 mul，每个原语各自建一个反向节点。"""
    r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x * r * weight


class RMSNormFn(torch.autograd.Function):
    """(b) 手写反向：整个算子只建一个节点。"""

    @staticmethod
    def forward(ctx, x, weight, eps):
        r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        ctx.save_for_backward(x, weight, r)
        return x * r * weight

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        x, weight, r = ctx.saved_tensors
        n = x.shape[-1]
        dx = dw = None
        if ctx.needs_input_grad[0]:
            gw = g * weight
            s = (gw * x).sum(-1, keepdim=True)
            dx = gw * r - x * (r.pow(3) * s / n)
        if ctx.needs_input_grad[1]:
            dw = (g * x * r).reshape(-1, n).sum(0)
        return dx, dw, None


def saved_tensors_of(node):
    """一个反向节点保存的张量：autograd.Function 的节点读 saved_tensors，内置节点读 _saved_* 属性。"""
    found = []
    if hasattr(node, "saved_tensors"):
        found += [(f"saved_tensors[{i}]", t) for i, t in enumerate(node.saved_tensors)]
    for name in dir(node):
        if name.startswith("_saved_"):
            value = getattr(node, name)
            if isinstance(value, torch.Tensor):
                found.append((name, value))
    return found


def report(title, out):
    """从 out.grad_fn 出发沿 next_functions 走遍整张图，列出每个节点保存的张量。"""
    seen, queue, storages, count = set(), [out.grad_fn], {}, 0
    print(f"== {title}")
    while queue:
        node = queue.pop(0)
        if node is None or node in seen:
            continue
        seen.add(node)
        for name, t in saved_tensors_of(node):
            count += 1
            storage = t.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
            kind, shape = type(node).__name__, str(tuple(t.shape))
            print(f"  {kind:<20} {name:<18} {shape:<9} {storage.nbytes():>5} B")
        queue.extend(fn for fn, _ in node.next_functions)
    total = sum(storages.values())
    print(f"  节点 {len(seen)} 个，保存的张量 {count} 个，不同的存储 {len(storages)} 块，共 {total} B")


def main():
    eps = 1e-5

    # 1. 四个数：和手算、有限差分对
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float64, requires_grad=True)
    w = torch.tensor([1.0, 0.5, 1.7, 1.0], dtype=torch.float64, requires_grad=True)
    g = torch.tensor([[1.0, 0.0, -1.0, 2.0]], dtype=torch.float64)
    for name, fn in (("(a) 原语版", rms_norm_primitives), ("(b) Function 版", RMSNormFn.apply)):
        x.grad = w.grad = None
        y = fn(x, w, eps)
        y.backward(g)
        print(name)
        print("  y      ", [round(v, 6) for v in y.detach().flatten().tolist()])
        print("  x.grad ", [round(v, 6) for v in x.grad.flatten().tolist()])
        print("  w.grad ", [round(v, 6) for v in w.grad.tolist()])

    h = 1e-3
    with torch.no_grad():
        delta = torch.tensor([[h, 0.0, 0.0, 0.0]], dtype=torch.float64)
        l_plus = (rms_norm_primitives(x + delta, w, eps) * g).sum().item()
        l_minus = (rms_norm_primitives(x - delta, w, eps) * g).sum().item()
    print(f"有限差分 dL/dx[0]：({l_plus:.8f} - {l_minus:.8f}) / {2 * h} = {(l_plus - l_minus) / (2 * h):.6f}")

    # 2. gradcheck：float64、小形状
    torch.manual_seed(0)
    xs = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    ws = torch.randn(4, dtype=torch.float64, requires_grad=True)
    ok = torch.autograd.gradcheck(lambda a, b: RMSNormFn.apply(a, b, eps), (xs, ws))
    print("gradcheck (b)：", ok)

    # 3. 两种写法各保存什么
    xf = torch.randn(8, 16, requires_grad=True)
    wf = torch.randn(16, requires_grad=True)
    report("(a) 原语版", rms_norm_primitives(xf, wf, eps))
    report("(b) Function 版", RMSNormFn.apply(xf, wf, eps))


if __name__ == "__main__":
    main()
