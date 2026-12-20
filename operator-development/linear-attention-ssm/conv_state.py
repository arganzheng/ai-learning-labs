"""短卷积与 conv_state：prefill 一次算完一段，decode 每步只带最近 width - 1 个输入。

依赖：只用 torch。运行：python conv_state.py

Mamba2 和 Gated DeltaNet 在递推之前都有一个逐通道的因果卷积（depthwise，宽度 4）。
第 t 个输出要用第 t-3 到 t 个输入，所以 decode 时每个请求要留最近 3 个输入，
这就是 conv_state，形状 [dim, width - 1]。
"""

import torch
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_printoptions(precision=4, sci_mode=False)

dim, width, T = 3, 4, 6
w = torch.randn(dim, width)                       # 每个通道一组 4 个权重
x = torch.randn(dim, T)                           # 一个请求的 6 个 token


def conv_prefill(x, w, conv_state):
    """一段输入一次算完；conv_state 是这段之前的最近 width-1 个输入（新请求全 0）。"""
    xx = torch.cat([conv_state, x], dim=-1)       # 把历史接在前面
    out = F.conv1d(xx[None], w[:, None, :], groups=x.shape[0])[0]
    return out, xx[:, -(w.shape[1] - 1):].clone()  # 新的 conv_state：最后 3 列


def conv_update(x_t, w, conv_state):
    """decode 一步：窗口 = conv_state + 本步一个输入，算一个输出，窗口左移一格。"""
    window = torch.cat([conv_state, x_t[:, None]], dim=-1)   # [dim, width]
    out = (window * w).sum(-1)
    conv_state.copy_(window[:, 1:])               # 原地覆盖
    return out


ref, _ = conv_prefill(x, w, torch.zeros(dim, width - 1))

state = torch.zeros(dim, width - 1)
out_pre, state = conv_prefill(x[:, :4], w, state)            # 前 4 个 token 当 prefill
out_dec = [conv_update(x[:, t], w, state) for t in range(4, T)]
mixed = torch.cat([out_pre, torch.stack(out_dec, dim=1)], dim=1)

print("conv_state 形状：", tuple(state.shape))
print("prefill 4 + decode 2 与一次算完 6 个：最大差", f"{(mixed - ref).abs().max().item():.2e}")
print("decode 2 步后的 conv_state 就是最后 3 个输入：", torch.equal(state, x[:, -3:]))
