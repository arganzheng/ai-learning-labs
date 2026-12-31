"""把自己写的 AdamW 算子接进 torchtitan v0.5.0：继承 torch.optim.AdamW，只换 step()。

依赖：torchtitan v0.5.0、triton>=3.8、NVIDIA GPU；同目录的 triton_adamw_dtensor.py（算子和 DTensor 切分规则）。
运行（要让本目录在 PYTHONPATH 里）：
  python -m torchtitan.train --module titan_adamw --config llama3_8b_triton_adamw

对应文章：《算子开发（12）：融合优化器》第八章。
"""

from dataclasses import dataclass

import torch
from torchtitan.components.optim import BaseOptimizer
from torchtitan_recipes.models.llama3 import llama3_8b

from triton_adamw_dtensor import adamw_one_


class TritonAdamW(torch.optim.AdamW, BaseOptimizer):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseOptimizer.Config):
        lr: float = 8e-4
        betas: tuple[float, float] = (0.9, 0.95)
        eps: float = 1e-8
        weight_decay: float = 0.1

    def __init__(self, config, *, params, parallelism_context=None):
        super().__init__(params, lr=config.lr, betas=config.betas, eps=config.eps,
                         weight_decay=config.weight_decay, foreach=False, fused=False)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            params, grads, ms, vs, steps = [], [], [], [], []
            self._init_group(group, params, grads, ms, vs, [], steps)
            for p, g, m, v, t in zip(params, grads, ms, vs, steps):
                t += 1
                adamw_one_(p, g, m, v, int(t), lr=group["lr"], beta1=beta1, beta2=beta2,
                           eps=group["eps"], weight_decay=group["weight_decay"])


def llama3_8b_triton_adamw():
    config = llama3_8b()
    config.optim.optimizer.optimizers = [TritonAdamW.Config(pattern=r".*", lr=3e-4)]
    return config
