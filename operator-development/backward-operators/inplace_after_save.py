"""保存之后原地修改：version counter 在反向时拦下。

依赖：torch（CPU 即可）+ 标准库。
版本要求：在 PyTorch 2.2.2 上跑过，文章里的输出来自这个版本。
      新版本的报错文本略有不同（v2.14.0 写成 output 0 of Add，提示里多了 check_nan=False）。
运行：python inplace_after_save.py（预期打印两行后以 RuntimeError 结束，退出码 1）

对应文章：《算子开发（07）：带反向的算子》第六章第 1 节。
"""

import torch
import torch.nn.functional as F

x = torch.tensor([1.0, -2.0], requires_grad=True)
y1 = x * 1
s = F.silu(y1) * 2
print("silu 保存时 y1._version =", y1._version)
y1.add_(1)
print("原地加 1 后 y1._version =", y1._version)
s.sum().backward()
