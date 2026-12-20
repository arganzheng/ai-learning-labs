"""看 s = silu(y1) * y2 前向时建出的 autograd 图：节点、边、每个节点保存的张量。

依赖：torch（CPU 即可）+ 标准库。
版本要求：在 PyTorch 2.2.2 上跑过，文章里的输出来自这个版本。没有随机数，重跑输出不变。
运行：python autograd_graph.py

对应文章：《算子开发（11）：带反向的算子》第二章第 5 节、第三章。
"""

import torch
import torch.nn.functional as F

y1 = torch.tensor([1.0, -2.0], dtype=torch.float64, requires_grad=True)
y2 = torch.tensor([2.0, 0.5], dtype=torch.float64, requires_grad=True)
h = F.silu(y1)
s = h * y2

node = s.grad_fn
print(type(node).__name__, [type(f).__name__ for f, _ in node.next_functions])
print("Mul 保存的", node._saved_self.tolist(), node._saved_other.tolist())
print("Silu 保存的", h.grad_fn._saved_self.tolist())

s.sum().backward()
print("y1.grad", [round(v, 4) for v in y1.grad.tolist()])
print("y2.grad", [round(v, 4) for v in y2.grad.tolist()])
