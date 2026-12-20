"""带 dropout 的一段被重计算：恢复与不恢复 RNG 状态时，梯度和不重算时差多少。

依赖：torch（CPU 即可）+ 标准库。
版本要求：在 PyTorch 2.2.2 上跑过，文章里的输出来自这个版本；
      checkpoint 的 use_reentrant=False 需要 2.0 及以上。种子固定，重跑输出不变。
运行：python recompute_rng.py

对应文章：《算子开发（07）：带反向的算子》第七章第 5 节。
"""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

torch.manual_seed(0)
w = torch.randn(8, 8, requires_grad=True)
x = torch.randn(4, 8)


def block(x):
    return F.dropout(x @ w, p=0.5, training=True)


def grad_of_w(recompute, preserve_rng_state=True):
    w.grad = None
    torch.manual_seed(42)
    if recompute:
        out = checkpoint(block, x, use_reentrant=False,
                         preserve_rng_state=preserve_rng_state)
    else:
        out = block(x)
    torch.manual_seed(123)          # 后面的层又用了随机数
    out.sum().backward()
    return w.grad.clone()


ref = grad_of_w(recompute=False)
print("恢复 RNG 状态：", (grad_of_w(True, True) - ref).abs().max().item())
print("不恢复 RNG 状态：", (grad_of_w(True, False) - ref).abs().max().item())
