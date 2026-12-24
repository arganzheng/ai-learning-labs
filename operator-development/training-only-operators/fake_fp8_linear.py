"""带 amax 历史的「假 FP8 线性层」：delayed scaling 的状态、更新时机、进 checkpoint、重计算。

依赖：torch（CPU 即可）+ 标准库。
版本要求：在 PyTorch 2.2.2 上跑过，文章里的输出来自这个版本；torch.float8_e4m3fn 要 2.1 及以上。
运行：python fake_fp8_linear.py
      随机数都固定了种子（第 2 至 4 段的权重用种子 0，输入用种子 1），重跑输出不变。

对应文章：《算子开发（13）：FP8 训练算子：缩放系数从哪来》第三、四章。

量化用真实的 E4M3 舍入（torch.float8_e4m3fn），矩阵乘仍是 float32 的，不是 FP8 矩阵乘。

脚本分四段：
  1. 手算例子：三步的 amax 历史定第四步的 scale；
  2. 状态注册成 buffer：存、读、接着走一步；
  3. 状态经 get_extra_state / set_extra_state 进 state_dict；
  4. 重计算：第二遍前向要用第一遍的 scale。
"""

import copy
import io

import torch
import torch.nn as nn
import torch.nn.functional as F

FP8_MAX = 448.0  # E4M3 能表示的最大值


def fake_quant(t, scale):
    """乘 scale、转成 E4M3、再转回来除掉 scale。torch 的转换不饱和，所以先截到 ±448。"""
    q = (t * scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.to(torch.float32) / scale


class _FakeFP8Base(nn.Module):
    """两个量化点：第 0 列是输入，第 1 列是权重。

    子类负责创建 self.scale（形状 [2]）和 self.amax_history（形状 [history_len, 2]）。
    """

    def forward(self, x):
        x_q = fake_quant(x, self.scale[0])
        w_q = fake_quant(self.weight, self.scale[1])
        y = F.linear(x_q, w_q)
        if self.training:
            with torch.no_grad():
                self.amax_history[0, 0] = x.abs().max()
                self.amax_history[0, 1] = self.weight.abs().max()
        return y

    @torch.no_grad()
    def update_scale(self):
        """每步前向结束后调用一次：由历史算出下一步的 scale，再滚动历史。"""
        if self.algo == "max":
            amax = self.amax_history.max(dim=0).values
        else:  # "most_recent"
            amax = self.amax_history[0].clone()
        ok = torch.isfinite(amax) & (amax > 0)
        self.scale.copy_(torch.where(ok, FP8_MAX / amax, self.scale))
        self.amax_history.copy_(torch.roll(self.amax_history, -1, 0))
        self.amax_history[0].zero_()


class FakeFP8Linear(_FakeFP8Base):
    """状态注册成 buffer：自动进 state_dict，随 .to(device) 搬家。"""

    def __init__(self, in_features, out_features, history_len=4, algo="max"):
        super().__init__()
        self.algo = algo
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.002)
        self.register_buffer("scale", torch.ones(2))
        self.register_buffer("amax_history", torch.zeros(history_len, 2))


class FakeFP8LinearExtra(_FakeFP8Base):
    """状态是普通属性，经 get_extra_state / set_extra_state 进 state_dict。"""

    def __init__(self, in_features, out_features, history_len=4, algo="max"):
        super().__init__()
        self.algo = algo
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.002)
        self.scale = torch.ones(2)
        self.amax_history = torch.zeros(history_len, 2)

    def get_extra_state(self):
        return {
            "algo": self.algo,
            "scale": self.scale.clone(),
            "amax_history": self.amax_history.clone(),
        }

    def set_extra_state(self, state):
        self.algo = state["algo"]
        self.scale = state["scale"].clone()
        self.amax_history = state["amax_history"].clone()


def run_steps(layer, xs):
    for x in xs:
        layer(x)
        layer.update_scale()


def roundtrip(obj):
    """torch.save 再 torch.load，模拟写 checkpoint、读 checkpoint。"""
    buf = io.BytesIO()
    torch.save(obj, buf)
    buf.seek(0)
    return torch.load(buf)


def checkpoint_demo(cls, xs):
    torch.manual_seed(0)
    layer_a = cls(8, 4)
    run_steps(layer_a, xs[:3])
    sd = roundtrip(layer_a.state_dict())
    print("state_dict 的键：", list(sd.keys()))

    layer_b = cls(8, 4)
    layer_b.load_state_dict(sd)
    layer_c = cls(8, 4)
    missing = layer_c.load_state_dict({"weight": sd["weight"]}, strict=False)
    print("只读权重时缺的键：", missing.missing_keys)

    y_a = layer_a(xs[3])
    y_b = layer_b(xs[3])
    y_c = layer_c(xs[3])
    print("第 4 步用的 scale：a =", layer_a.scale.tolist(), " c =", layer_c.scale.tolist())
    print(f"恢复了状态，第 4 步输出与不中断的差：{(y_a - y_b).abs().max().item():.3e}")
    print(f"只恢复权重，第 4 步输出与不中断的差：{(y_a - y_c).abs().max().item():.3e}")


def main():
    torch.set_printoptions(precision=5, sci_mode=False)

    # 1. 手算例子：只看输入这个量化点（第 0 列）
    print("== 1. 手算例子 ==")
    layer = FakeFP8Linear(3, 1, history_len=4, algo="max")
    steps = [
        torch.tensor([[2.0, 0.1, -0.3]]),
        torch.tensor([[-2.5, 1.0, 0.2]]),
        torch.tensor([[1.6, -0.4, 0.8]]),
        torch.tensor([[0.5, 1.9, -3.0]]),
    ]
    for t, x in enumerate(steps, start=1):
        used = layer.scale[0].item()
        x_q = fake_quant(x, layer.scale[0])
        layer(x)
        layer.update_scale()
        print(
            f"step {t}: 用的 scale = {used:.4f}  输入量化后 = {x_q.flatten().tolist()}"
            f"  更新后 scale = {layer.scale[0].item():.4f}"
            f"  历史 = {layer.amax_history[:, 0].tolist()}"
        )

    # 四步的输入是同一个随机张量乘不同的系数：第 4 步的 amax 是历史最大值的 1.5 倍
    torch.manual_seed(1)
    base_x = torch.randn(2, 8)
    xs = [base_x * s for s in (1.0, 2.0, 0.5, 3.0)]

    # 2. buffer
    print("== 2. 状态注册成 buffer ==")
    checkpoint_demo(FakeFP8Linear, xs)

    # 3. extra state
    print("== 3. 状态经 get_extra_state 进 state_dict ==")
    checkpoint_demo(FakeFP8LinearExtra, xs)

    # 4. 重计算
    print("== 4. 重计算 ==")
    torch.manual_seed(0)
    base = FakeFP8Linear(8, 4)
    run_steps(base, xs[:3])
    x = xs[3]

    wrong = copy.deepcopy(base)
    y1 = wrong(x)  # 第一遍前向
    wrong.update_scale()  # 前向结束，scale 已更新
    y2 = wrong(x)  # 反向里重算：用的是新 scale
    print(f"不暂存：两遍前向输出的最大差 = {(y1 - y2).abs().max().item():.3e}")

    right = copy.deepcopy(base)
    stash = (right.scale.clone(), right.amax_history.clone())  # 第一遍前向之前
    y1 = right(x)
    right.update_scale()
    updated = (right.scale.clone(), right.amax_history.clone())
    right.scale.copy_(stash[0])  # 重算之前换回第一遍的状态
    right.amax_history.copy_(stash[1])
    y2 = right(x)
    right.scale.copy_(updated[0])  # 重算之后恢复成更新后的状态
    right.amax_history.copy_(updated[1])
    print(f"暂存并换回：两遍前向输出的最大差 = {(y1 - y2).abs().max().item():.3e}")
    print("重算之后的 scale 与不重算时一致：", torch.equal(right.scale, wrong.scale))


if __name__ == "__main__":
    main()
