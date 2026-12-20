"""四种定 FP8 缩放系数的办法：delayed、current、按块（1x128 / 128x128）、MXFP8（1x32，E8M0）。

依赖：torch（CPU 即可）+ 标准库。用到 torch.float8_e4m3fn 这个类型，PyTorch 2.1 起有；
      在 PyTorch 2.2.2 上跑过，文章里的输出来自这个版本。
运行：python fp8_scaling_recipes.py
      随机数都固定了种子，重跑输出不变。

对应文章：《算子开发（13）：FP8 训练算子：缩放系数从哪来》第六、七章。

和 fake_fp8_linear.py 的区别：那里的量化是「舍入到整数」的模拟，只为看清状态的读写；
这里比较的是缩放的粒度，结果取决于 E4M3 真实的非均匀间距，所以用 torch.float8_e4m3fn
做真正的转换（先饱和到 ±448，再按最近偶数舍入），矩阵乘仍是 float32 的。

脚本分五段：
  1. 手算例子：三种 scale 的求法与量化结果；
  2. 同一组带尖峰的输入，四种 recipe 各走 4 步：输出误差与状态；
  3. 宽动态范围的输入：每行一个量级，逐行比误差；
  4. 两份布局：行方向与列方向分别量化，结果是否相同；
  5. 无状态的 recipe：state_dict 与重算两遍。
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

FP8_MAX = 448.0  # E4M3 能表示的最大值
E4M3 = torch.float8_e4m3fn


def cast_e4m3(t):
    """先饱和到 ±448（torch 的转换不饱和，超出会变成 NaN），再转成 E4M3、转回 float32。"""
    return t.clamp(-FP8_MAX, FP8_MAX).to(E4M3).to(torch.float32)


def scale_from_amax(amax, pow2):
    """scale = 448 / amax；pow2 时向下取到 2 的整数次幂（TE 的做法：把尾数位清零）。

    amax 为 0 时 scale 取 1（TE 的 compute_scale_from_amax 也是这样）。
    """
    amax = amax.to(torch.float32)
    safe = torch.where(amax > 0, amax, torch.ones_like(amax))
    scale = FP8_MAX / safe
    if pow2:
        scale = torch.exp2(torch.floor(torch.log2(scale)))
    return torch.where(amax > 0, scale, torch.ones_like(scale))


# ---------- 四种粒度的「量化再还原」 ----------

def qdq_per_tensor(t, scale):
    """整个张量一个 scale。"""
    return cast_e4m3(t * scale) / scale


def qdq_1d(t, block, pow2=True):
    """沿最后一维每 block 个元素一个 scale（1 x block）。返回还原值和 scale 张量。"""
    *lead, k = t.shape
    tb = t.reshape(*lead, k // block, block)
    scale = scale_from_amax(tb.abs().amax(dim=-1, keepdim=True), pow2)
    return (cast_e4m3(tb * scale) / scale).reshape(t.shape), scale.squeeze(-1)


def qdq_2d(t, block, pow2=True):
    """二维张量每 block x block 个元素一个 scale。返回还原值和 scale 张量。"""
    n, k = t.shape
    tb = t.reshape(n // block, block, k // block, block)
    scale = scale_from_amax(tb.abs().amax(dim=(1, 3), keepdim=True), pow2)
    return (cast_e4m3(tb * scale) / scale).reshape(n, k), scale.reshape(n // block, k // block)


def qdq_mxfp8(t, block=32):
    """MXFP8：沿最后一维每 32 个元素一个 E8M0 scale。

    TE 存的是还原用的系数 X = 2 ** ceil(log2(amax / 448))（向上取整，保证 amax / X <= 448），
    E8M0 编码 = log2(X) + 127。量化：x / X 转 E4M3；还原：乘回 X。
    """
    *lead, k = t.shape
    tb = t.reshape(*lead, k // block, block)
    amax = tb.abs().amax(dim=-1, keepdim=True)
    safe = torch.where(amax > 0, amax, torch.ones_like(amax))
    x_exp = torch.ceil(torch.log2(safe / FP8_MAX))
    x_exp = torch.where(amax > 0, x_exp, torch.full_like(x_exp, -127.0))
    scale_inv = torch.exp2(x_exp)
    code = (x_exp + 127).to(torch.int64)
    return (cast_e4m3(tb / scale_inv) * scale_inv).reshape(t.shape), code.squeeze(-1)


# ---------- 假 FP8 线性层：四种 recipe ----------

class FakeFP8LinearRecipe(nn.Module):
    """前向里把输入和权重各量化一次，再做 float32 的矩阵乘。

    recipe：
      "delayed"  整个张量一个 scale，取自 amax 历史（长度 4、取最大）；状态登记成 buffer；
      "current"  整个张量一个 scale，取自这一步的 amax；
      "block"    输入 1 x 128、权重 128 x 128，scale 取 2 的整数次幂（TE Float8BlockScaling 的默认）；
      "mxfp8"    输入、权重都沿 K 每 32 个一块，scale 是 E8M0。
    """

    def __init__(self, in_features, out_features, recipe, history_len=4):
        super().__init__()
        self.recipe = recipe
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.05)
        if recipe == "delayed":
            self.register_buffer("scale", torch.ones(2))
            self.register_buffer("amax_history", torch.zeros(history_len, 2))

    def quantize_input(self, x):
        if self.recipe == "delayed":
            return qdq_per_tensor(x, self.scale[0])
        if self.recipe == "current":
            return qdq_per_tensor(x, scale_from_amax(x.abs().max(), pow2=False))
        if self.recipe == "block":
            return qdq_1d(x, 128)[0]
        return qdq_mxfp8(x)[0]

    def quantize_weight(self):
        w = self.weight
        if self.recipe == "delayed":
            return qdq_per_tensor(w, self.scale[1])
        if self.recipe == "current":
            return qdq_per_tensor(w, scale_from_amax(w.abs().max(), pow2=False))
        if self.recipe == "block":
            return qdq_2d(w, 128)[0]
        return qdq_mxfp8(w)[0]

    def forward(self, x):
        y = F.linear(self.quantize_input(x), self.quantize_weight())
        if self.recipe == "delayed" and self.training:
            with torch.no_grad():
                self.amax_history[0, 0] = x.abs().max()
                self.amax_history[0, 1] = self.weight.abs().max()
        return y

    @torch.no_grad()
    def end_step(self):
        """一步结束时调用。只有 delayed 有事可做：由历史定下一步的 scale，滚动历史。"""
        if self.recipe != "delayed":
            return
        amax = self.amax_history.max(dim=0).values
        ok = torch.isfinite(amax) & (amax > 0)
        self.scale.copy_(torch.where(ok, FP8_MAX / amax, self.scale))
        self.amax_history.copy_(torch.roll(self.amax_history, -1, 0))
        self.amax_history[0].zero_()


def rel_err(a, ref):
    return ((a - ref).norm() / ref.norm()).item()


def section1():
    print("== 1. 手算例子 ==")
    x = torch.tensor([0.5, 1.9, -3.0])
    s = scale_from_amax(x.abs().max(), pow2=False)
    print(f"current，scale = {s.item():.4f}：{qdq_per_tensor(x, s).tolist()}")
    s2 = scale_from_amax(x.abs().max(), pow2=True)
    print(f"current，scale 取 2 的幂 = {s2.item():.0f}：{qdq_per_tensor(x, s2).tolist()}")

    v = torch.tensor([[0.5, 1.9, -3.0, 0.2, 2e-5, -1.2e-5, 6e-6, 1.5e-5]])
    s_t = scale_from_amax(v.abs().max(), pow2=True)
    print(f"整个张量一个 scale（{s_t.item():.0f}）：{[f'{a:.4g}' for a in qdq_per_tensor(v, s_t)[0].tolist()]}")
    out, sc = qdq_1d(v, 4)
    print(f"每 4 个一块，scale = {sc[0].tolist()}：{[f'{a:.4g}' for a in out[0].tolist()]}")
    out, code = qdq_mxfp8(v, block=4)
    print(f"MXFP8 式（每 4 个一块），E8M0 编码 = {code[0].tolist()}：{[f'{a:.4g}' for a in out[0].tolist()]}")


def make_inputs():
    torch.manual_seed(1)
    base = torch.randn(4, 256)
    xs = [base * s for s in (1.0, 2.0, 0.5, 1.0)]
    xs[3] = xs[3].clone()
    xs[3][0, 5] = 40.0  # 第 4 步：一个比历史 amax 大得多的尖峰
    return xs


def section2():
    print("== 2. 同一组带尖峰的输入，四种 recipe 各走 4 步 ==")
    xs = make_inputs()
    print("各步输入的 amax：", [round(x.abs().max().item(), 3) for x in xs])
    for recipe in ("delayed", "current", "block", "mxfp8"):
        torch.manual_seed(0)
        layer = FakeFP8LinearRecipe(256, 256, recipe)
        errs = []
        for x in xs:
            y = layer(x)
            ref = F.linear(x, layer.weight)
            errs.append(rel_err(y, ref))
            spike = layer.quantize_input(x)[0, 5].item()
            layer.end_step()
        n_state = sum(b.numel() for b in layer.buffers())
        print(f"{recipe:8s} 输出相对误差 = {['%.4f' % e for e in errs]}"
              f"  第 4 步尖峰 40.0 还原成 {spike:.3f}  跨步状态 {n_state} 个数")


def section3():
    print("== 3. 宽动态范围：8 行，第 i 行的量级是 10 的 -i 次方 ==")
    torch.manual_seed(2)
    g = torch.randn(8, 256) * torch.tensor([10.0 ** -i for i in range(8)]).unsqueeze(1)
    cur = qdq_per_tensor(g, scale_from_amax(g.abs().max(), pow2=False))
    blk = qdq_1d(g, 128)[0]
    mx = qdq_mxfp8(g)[0]
    print("行  量级     current  1x128   MXFP8   current 下变成 0 的元素")
    for i in range(8):
        zeros = int((cur[i] == 0).sum().item())
        print(f"{i}   1e-{i}   {rel_err(cur[i], g[i]):7.4f}  {rel_err(blk[i], g[i]):6.4f}  "
              f"{rel_err(mx[i], g[i]):6.4f}  {zeros:3d} / 256")


def section4():
    print("== 4. 两份布局：行方向量化与列方向量化 ==")
    torch.manual_seed(3)
    x = torch.randn(256, 256)
    x[7, 200] = 30.0
    row = qdq_1d(x, 128)[0]                 # 行方向：每行 128 个一块
    col = qdq_1d(x.t().contiguous(), 128)[0].t()  # 列方向：每列 128 个一块
    print(f"1x128：两份结果不同的元素 {int((row != col).sum())} / {x.numel()}")
    row = qdq_1d(x, 128, pow2=False)[0]
    col = qdq_1d(x.t().contiguous(), 128, pow2=False)[0].t()
    print(f"1x128，scale 不取 2 的幂：两份结果不同的元素 {int((row != col).sum())} / {x.numel()}")
    row = qdq_mxfp8(x)[0]
    col = qdq_mxfp8(x.t().contiguous())[0].t()
    print(f"MXFP8（1x32）：两份结果不同的元素 {int((row != col).sum())} / {x.numel()}")
    a = qdq_2d(x, 128)[0]
    b = qdq_2d(x.t().contiguous(), 128)[0].t()
    print(f"128x128：两份结果不同的元素 {int((a != b).sum())} / {x.numel()}")
    s = scale_from_amax(x.abs().max(), pow2=False)
    a = qdq_per_tensor(x, s)
    b = qdq_per_tensor(x.t().contiguous(), s).t()
    print(f"整个张量一个 scale：两份结果不同的元素 {int((a != b).sum())} / {x.numel()}")


def section5():
    print("== 5. 无状态的 recipe：state_dict 与重算 ==")
    xs = make_inputs()
    for recipe in ("delayed", "current", "block", "mxfp8"):
        torch.manual_seed(0)
        layer = FakeFP8LinearRecipe(256, 256, recipe)
        for x in xs[:3]:
            layer(x)
            layer.end_step()
        y1 = layer(xs[3])      # 第一遍前向
        layer.end_step()       # 一步结束（delayed 在这里改了 scale）
        y2 = layer(xs[3])      # 重算：不暂存、不换回
        print(f"{recipe:8s} state_dict 的键 = {list(layer.state_dict().keys())}"
              f"  不暂存时重算两遍的最大差 = {(y1 - y2).abs().max().item():.3e}")


if __name__ == "__main__":
    section1()
    section2()
    section3()
    section4()
    section5()
