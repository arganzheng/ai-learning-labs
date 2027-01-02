"""把 triton_fp8_quant.py 一类自己写的量化 kernel 接进 Transformer Engine（v2.22.0 的 CustomRecipe，标着实验性）。

没有运行过。要 NVIDIA GPU（SM 9.0 以上）、transformer_engine 2.22.0、triton 3.8.0。
运行：python te_custom_recipe.py

对应文章：《低精度训练算子：FP8 与 NVFP4》第十一章。
"""

import torch
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import CustomRecipe, Float8CurrentScaling
from transformer_engine.pytorch.custom_recipes.reference_current_scaling import CurrentScalingQuantizerRef

from triton_fp8_linear import quantize


class TritonQuantizer(CurrentScalingQuantizerRef):
    calls = 0

    def _quantize(self, tensor):
        assert not self.with_amax_reduction, "跨卡取最大还没写"
        TritonQuantizer.calls += 1
        q, scale_inv = quantize(tensor.float(), self.dtype)
        q_t = q.t().contiguous() if self.columnwise_usage else None
        return (q if self.rowwise_usage else None, scale_inv if self.rowwise_usage else None,
                q_t, scale_inv if self.columnwise_usage else None)


def triton_factory(role):
    backward = role is not None and role.tensor_type == "grad_output"
    return TritonQuantizer(dtype=torch.float8_e5m2 if backward else torch.float8_e4m3fn)


def run(recipe, x):
    torch.manual_seed(0)
    layer = te.Linear(128, 96, bias=False, params_dtype=torch.bfloat16)
    x = x.clone().requires_grad_()
    with te.autocast(enabled=True, recipe=recipe):
        y = layer(x)
    y.float().square().mean().backward()
    return y.detach().float(), x.grad.float(), layer.weight.grad.float()


if __name__ == "__main__":
    torch.manual_seed(1)
    x = torch.randn(64, 128, dtype=torch.bfloat16, device="cuda")
    mine = run(CustomRecipe(qfactory=triton_factory), x)
    print("自己的 kernel 被调用", TritonQuantizer.calls, "次")
    theirs = run(Float8CurrentScaling(), x)
    for name, a, b in zip(("y", "dx", "dw"), mine, theirs):
        print(f"{name} 和 Float8CurrentScaling 的相对差 {((a - b).norm() / b.norm()).item():.1e}")
