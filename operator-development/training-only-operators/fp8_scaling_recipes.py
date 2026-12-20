"""四种定 FP8 缩放系数的办法：delayed、current、按块（1x128 / 128x128）、MXFP8（1x32，E8M0）。

依赖：torch（CPU 即可）+ 标准库。用到 torch.float8_e4m3fn 这个类型，PyTorch 2.1 起有；
      在 PyTorch 2.2.2 上跑过，文章里的输出来自这个版本。
运行：python fp8_scaling_recipes.py
      随机数都固定了种子，重跑输出不变。

对应文章：《算子开发（13）：FP8 训练算子：缩放系数从哪来》第六、七章。

和 fake_fp8_linear.py 的区别：那里的量化是「舍入到整数」的模拟，只为看清状态的读写；
这里比较的是缩放的粒度，结果取决于 E4M3 真实的非均匀间距，所以用 torch.float8_e4m3fn
做真正的转换（先饱和到 ±448，再按最近偶数舍入），矩阵乘仍是 float32 的。

脚本分八段：
  1. 手算例子：三种 scale 的求法与量化结果；
  2. 同一组带尖峰的输入，四种 recipe（current 分 scale 取不取 2 的幂两种）各走 4 步：输出误差与状态；
  3. 第 4 步的尖峰取 40 与 40000：尖峰行、无尖峰行分开统计误差和变成 0 的元素；
  4. 跨行的量级差：每行一个量级，逐行比误差；
  5. 行内的通道异常值：每行第 5 列是 50000，按与异常值的距离分组比误差；
  6. 反向的梯度：current 默认的 E5M2 与按块、MXFP8 默认的 E4M3；
  7. 两份布局：行方向与列方向分别量化，结果是否相同；
  8. 无状态的 recipe：state_dict 与重算两遍。

矩阵乘是 float32 的 F.linear，不模拟 FP8 Tensor Core 内部的有限精度累加。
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


E5M2_MAX = 57344.0  # E5M2 能表示的最大值
E5M2 = torch.float8_e5m2


def qdq_per_tensor_e5m2(t):
    """整个张量一个 scale，转成 E5M2：scale = 57344 / amax（不取 2 的幂），先饱和再转换。"""
    scale = E5M2_MAX / t.abs().max()
    return (t * scale).clamp(-E5M2_MAX, E5M2_MAX).to(E5M2).to(torch.float32) / scale


def scale_from_amax(amax, pow2):
    """scale = 448 / amax；pow2 时向下取到 2 的整数次幂（TE 的做法：把尾数位清零）。

    amax 为 0 时 scale 取 1（TE 的 compute_scale_from_amax 也是这样）。MXFP8 另有规则，见 qdq_mxfp8。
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
    全 0 的块：TE 的 float_to_e8m0（非 Blackwell 分支）对 0 直接返回编码 0，即 X = 2 ** -127；
    块里全是 0，除以 X 还是 0，这里照它写。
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
      "current"  整个张量一个 scale，取自这一步的 amax；pow2=True 时 scale 取 2 的整数次幂
                 （TE 里设 NVTE_FP8_CURRENT_SCALING_POWER_2_SCALES=1），默认不取；
      "block"    输入 1 x 128、权重 128 x 128，scale 取 2 的整数次幂（TE Float8BlockScaling 的默认）；
      "mxfp8"    输入、权重都沿 K 每 32 个一块，scale 是 E8M0。
    只模拟前向（输入和权重都是 E4M3）；反向梯度的格式见 section6。
    """

    def __init__(self, in_features, out_features, recipe, history_len=4, pow2=False):
        super().__init__()
        self.recipe = recipe
        self.pow2 = pow2
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.05)
        if recipe == "delayed":
            self.register_buffer("scale", torch.ones(2))
            self.register_buffer("amax_history", torch.zeros(history_len, 2))

    def quantize_input(self, x):
        if self.recipe == "delayed":
            return qdq_per_tensor(x, self.scale[0])
        if self.recipe == "current":
            return qdq_per_tensor(x, scale_from_amax(x.abs().max(), pow2=self.pow2))
        if self.recipe == "block":
            return qdq_1d(x, 128)[0]
        return qdq_mxfp8(x)[0]

    def quantize_weight(self):
        w = self.weight
        if self.recipe == "delayed":
            return qdq_per_tensor(w, self.scale[1])
        if self.recipe == "current":
            return qdq_per_tensor(w, scale_from_amax(w.abs().max(), pow2=self.pow2))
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


# scale 取自这一步的三种 recipe；current 分 scale 取不取 2 的幂两种，和按块、MXFP8 只差粒度
STATELESS = (("current", "current", False),
             ("current-pow2", "current", True),
             ("block", "block", True),
             ("mxfp8", "mxfp8", True))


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
    print("== 2. 同一组带尖峰的输入，各 recipe 走 4 步 ==")
    xs = make_inputs()
    print("各步输入的 amax：", [round(x.abs().max().item(), 3) for x in xs])
    for name, recipe, pow2 in (("delayed", "delayed", False),) + STATELESS:
        torch.manual_seed(0)
        layer = FakeFP8LinearRecipe(256, 256, recipe, pow2=pow2)
        errs = []
        for x in xs:
            y = layer(x)
            ref = F.linear(x, layer.weight)
            errs.append(rel_err(y, ref))
            spike = layer.quantize_input(x)[0, 5].item()
            layer.end_step()
        n_state = sum(b.numel() for b in layer.buffers())
        print(f"{name:12s} 输出相对误差 = {['%.4f' % e for e in errs]}"
              f"  第 4 步尖峰 40.0 还原成 {spike:.3f}  跨步状态 {n_state} 个数")


def section3():
    print("== 3. 第 4 步的尖峰取 40 与 40000：第 0 行有尖峰，第 1 至 3 行没有 ==")
    x4 = make_inputs()[3]
    print("尖峰     recipe        尖峰还原成  第 0 行误差  第 1-3 行误差  第 1-3 行变成 0  全局误差")
    for spike in (40.0, 40000.0):
        x = x4.clone()
        x[0, 5] = spike
        for name, recipe, pow2 in STATELESS:
            torch.manual_seed(0)
            layer = FakeFP8LinearRecipe(256, 256, recipe, pow2=pow2)
            y = layer(x)
            ref = F.linear(x, layer.weight)
            qx = layer.quantize_input(x)
            zeros = int((qx[1:] == 0).sum())
            print(f"{spike:<8g} {name:12s} {qx[0, 5].item():10.1f}  {rel_err(y[0], ref[0]):10.4f}"
                  f"  {rel_err(y[1:], ref[1:]):12.4f}  {zeros:6d} / 768  {rel_err(y, ref):8.4f}")


def section4():
    print("== 4. 跨行的量级差：8 行，第 i 行的量级是 10 的 -i 次方 ==")
    torch.manual_seed(2)
    g = torch.randn(8, 256) * torch.tensor([10.0 ** -i for i in range(8)]).unsqueeze(1)
    cur = qdq_per_tensor(g, scale_from_amax(g.abs().max(), pow2=False))
    cur2 = qdq_per_tensor(g, scale_from_amax(g.abs().max(), pow2=True))
    blk = qdq_1d(g, 128)[0]
    mx = qdq_mxfp8(g)[0]
    print("行  量级    current  current-pow2  1x128   MXFP8   current 下变成 0 的元素")
    for i in range(8):
        zeros = int((cur[i] == 0).sum().item())
        print(f"{i}   1e-{i}  {rel_err(cur[i], g[i]):7.4f}  {rel_err(cur2[i], g[i]):12.4f}  "
              f"{rel_err(blk[i], g[i]):6.4f}  {rel_err(mx[i], g[i]):6.4f}  {zeros:3d} / 256")


def section5():
    print("== 5. 行内的通道异常值：8 行，每行第 5 列是 50000，其余 255 列标准正态 ==")
    torch.manual_seed(4)
    g = torch.randn(8, 256)
    g[:, 5] = 50000.0
    col = torch.arange(256)
    rest = col != 5
    groups = (rest & (col < 32),                 # 和异常值同一个 32 块
              (col >= 32) & (col < 128),         # 和异常值同一个 128 块、不同 32 块
              col >= 128,                        # 另一个 128 块
              rest)                              # 其余 255 列合计
    outs = (("current", qdq_per_tensor(g, scale_from_amax(g.abs().max(), pow2=False))),
            ("current-pow2", qdq_per_tensor(g, scale_from_amax(g.abs().max(), pow2=True))),
            ("1x128", qdq_1d(g, 128)[0]),
            ("MXFP8", qdq_mxfp8(g)[0]))
    print("              第 0-31 列  第 32-127 列  第 128-255 列  其余 255 列  其余列变成 0")
    for name, q in outs:
        errs = [rel_err(q[:, m], g[:, m]) for m in groups]
        zeros = int((q[:, rest] == 0).sum())
        print(f"{name:12s}  {errs[0]:9.4f}  {errs[1]:11.4f}  {errs[2]:12.4f}  {errs[3]:10.4f}"
              f"  {zeros:5d} / {8 * 255}")


def section6():
    print("== 6. 反向的梯度：current 默认 E5M2，按块与 MXFP8 默认 E4M3 ==")
    torch.manual_seed(5)
    dy = torch.randn(8, 256)
    torch.manual_seed(2)
    wide = torch.randn(8, 256) * torch.tensor([10.0 ** -i for i in range(8)]).unsqueeze(1)
    names = ("current E5M2", "current E4M3", "1x128 E4M3", "MXFP8 E4M3")
    for label, g in (("标准正态 8x256", dy), ("8 行，第 i 行的量级是 10 的 -i 次方", wide)):
        print(f"-- {label} --")
        print("格式与粒度      整体误差  最差一行误差  变成 0 的元素")
        qs = (qdq_per_tensor_e5m2(g),
              qdq_per_tensor(g, scale_from_amax(g.abs().max(), pow2=False)),
              qdq_1d(g, 128)[0],
              qdq_mxfp8(g)[0])
        for name, q in zip(names, qs):
            worst = max(rel_err(q[i], g[i]) for i in range(8))
            zeros = int((q == 0).sum())
            print(f"{name:12s}  {rel_err(q, g):10.4f}  {worst:12.4f}  {zeros:6d} / {g.numel()}")


def section7():
    print("== 7. 两份布局：行方向量化与列方向量化 ==")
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


def section8():
    print("== 8. 无状态的 recipe：state_dict 与重算 ==")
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
    section6()
    section7()
    section8()
