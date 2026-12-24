"""《带反向的算子》里各张图上的数：反向的两部分、7 行求 dw、加法顺序、dropout 重算。

依赖：torch（CPU 即可）。在 PyTorch 2.2.2 上跑过。
运行：python backward_steps.py
"""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

X7 = torch.tensor([[1, 2, 3, 4], [2, 0, 1, 1], [1, 1, 1, 1], [0, 3, 0, 4],
                   [2, 2, -1, 0], [1, -1, 3, 1], [4, 0, 0, 0]], dtype=torch.float64)
G7 = torch.tensor([[1, 0, -1, 2], [1, 1, 0, 0], [0, 2, 0, 1], [1, 0, 0, 1],
                   [0, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 1]], dtype=torch.float64)
W = torch.tensor([1, 0.5, 1.7, 1], dtype=torch.float64)


def show(name, t, n=4):
    print(f"{name:<14}", [round(v, n) for v in t.flatten().tolist()])


def backward_row(g, x, w, r):
    """一行的反向，返回直接的一份、经过 r 的一份、dx、dw。"""
    direct = g * w * r
    through_r = r ** 3 / len(x) * (g * w * x).sum() * x
    return direct, through_r, direct - through_r, g * x * r


def dw_two_steps(contrib, num_programs):
    """每个 program 管连续的几行，先各自加完，再把几份部分和加起来。"""
    rows = -(-len(contrib) // num_programs)
    part = torch.stack([contrib[i:i + rows].sum(0) for i in range(0, len(contrib), rows)])
    return part, part.sum(0)


def main():
    eps = 1e-5
    r7 = torch.rsqrt(X7.pow(2).mean(-1) + eps)
    print("== 一行")
    show("y", X7[0] * r7[0] * W)
    for n, t in zip(("直接的一份", "经过 r 的一份", "dx", "dw"), backward_row(G7[0], X7[0], W, r7[0])):
        show(n, t)

    print("== 7 行求 dw，3 个 program")
    show("每行的 r", r7)
    contrib = G7 * X7 * r7[:, None]
    for i, c in enumerate(contrib):
        show(f"t{i} 的一份", c, 2)
    part, dw = dw_two_steps(contrib, 3)
    for i, p in enumerate(part):
        show(f"部分和 {i}", p, 2)
    show("dw", dw, 2)
    x, w = X7.clone().requires_grad_(True), W.clone().requires_grad_(True)
    (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w).backward(G7)
    print("和 autograd 相同", torch.allclose(w.grad, dw))

    print("== 加的先后不同，float32 的和不同")
    big, one = torch.tensor(16777216.0), torch.tensor(1.0)
    print("(16777216 + 1) + 1 =", int((big + one) + one), " 16777216 + (1 + 1) =", int(big + (one + one)))

    print("== 带 dropout 的一段，重算时恢复与不恢复随机数状态")
    a = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    seen = []

    def block(w):
        y = F.dropout(a * w, p=0.5, training=True)
        seen.append((y.detach() != 0).int().tolist())
        return y * y                               # 平方的反向要用 y，所以要重算

    for name, keep in (("不重算", None), ("恢复", True), ("不恢复", False)):
        seen.clear()
        w = torch.ones(6, requires_grad=True)
        torch.manual_seed(1)
        y = block(w) if keep is None else checkpoint(block, w, use_reentrant=False, preserve_rng_state=keep)
        torch.manual_seed(5)                       # 后面的层又用了随机数
        y.sum().backward()
        print(f"{name}：各遍留下的位置 {seen}，梯度 {w.grad.tolist()}")


if __name__ == "__main__":
    main()
