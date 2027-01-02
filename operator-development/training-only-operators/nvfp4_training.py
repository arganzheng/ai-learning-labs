"""NVFP4 训练比 FP8 多做的三件事：权重按方块定 scale、梯度随机舍入、随机 Hadamard 变换。

依赖：torch（CPU 即可，2.1 及以上）。在 PyTorch 2.2.2 上跑过，文章里的输出来自这个版本。
运行：python nvfp4_training.py

E2M1 的舍入自己写（PyTorch 没有能在 CPU 上转换的 4 位浮点类型），块 scale 用真实的 E4M3 舍入，
矩阵乘是 float32 的。符号向量和 Hadamard 矩阵的定义与 Transformer Engine v2.22.0 相同。
对应文章：《低精度训练算子：FP8 与 NVFP4》第九章。
"""

import torch

LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])   # E2M1 的 8 个非负值
SIGNS = torch.tensor([1, 1, 1, -1, 1, -1, -1, -1, -1, -1, -1, 1, -1, 1, -1, -1.0])


def round_e2m1(t, stochastic=False):
    """舍入到 E2M1。就近：正好在中间时取尾数位是 0 的那个；随机：按离两边的距离定概率。"""
    a = t.abs().clamp(max=6.0)
    hi = torch.searchsorted(LEVELS, a.contiguous()).clamp(max=7)     # 第一个 >= a 的格子
    lo = (hi - 1).clamp(min=0)
    vlo, vhi = LEVELS[lo], LEVELS[hi]
    p = torch.where(vhi > vlo, (a - vlo) / (vhi - vlo).clamp(min=1e-9), torch.ones_like(a))
    if stochastic:
        up = torch.rand_like(a) < p
    else:
        up = (p > 0.5) | ((p == 0.5) & (hi % 2 == 0))                # 下标是偶数，尾数位就是 0
    return torch.where(up, vhi, vlo) * t.sign()


def block_scale(amax, global_amax):
    """两级 scale：整个张量一个 float32，每块一个 E4M3。返回两级相乘的结果。"""
    s_global = global_amax / (448.0 * 6.0)
    s_block = (amax / 6.0 / s_global).to(torch.float8_e4m3fn).float()
    return s_block * s_global


def nvfp4_1d(t, stochastic=False):
    """每行连续 16 个数一块，返回还原后的值。"""
    b = t.reshape(*t.shape[:-1], -1, 16)
    s = block_scale(b.abs().amax(-1, keepdim=True), t.abs().max())
    q = torch.where(s > 0, round_e2m1(b / s.clamp(min=1e-30), stochastic) * s, torch.zeros_like(b))
    return q.reshape(t.shape)


def nvfp4_2d(w):
    """16 × 16 一块。"""
    m, n = w.shape
    b = w.reshape(m // 16, 16, n // 16, 16)
    s = block_scale(b.abs().amax((1, 3), keepdim=True), w.abs().max())
    return (round_e2m1(b / s) * s).reshape(m, n)


def hadamard16():
    h = torch.ones(1, 1)
    for _ in range(4):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / 4.0


H = torch.diag(SIGNS) @ hadamard16()


def rht(t):
    """每 16 个数一组，右乘 16 × 16 的变换矩阵。"""
    return (t.reshape(*t.shape[:-1], -1, 16) @ H).reshape(t.shape)


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def show(t, n=3):
    return [round(v, n) + 0.0 for v in t.tolist()]


def part1():
    print("== 1. 权重：4 × 4 的小矩阵，按行、按列、整块各定一次 scale（只做 E2M1 舍入） ==")
    w = torch.tensor([[0.30, -0.10, 0.05, 0.20], [0.02, 0.05, -0.03, 0.04],
                      [0.60, -0.25, 0.15, 0.40], [-0.12, 0.08, 0.24, -0.06]])
    by = {}
    for name, dim in (("按行", 1), ("按列", 0), ("整块", (0, 1))):
        s = w.abs().amax(dim, keepdim=True) / 6.0
        by[name] = round_e2m1(w / s) * s
        print(name, "scale", show(s.flatten(), 4))
        for row in by[name]:
            print("   ", show(row, 3))
    print("按行和按列不同的格子：", int(((by["按行"] - by["按列"]).abs() > 1e-6).sum()), "/ 16")


def part2():
    print("== 2. 梯度：同一个数 0.2（最近的两格是 0 和 0.5）反复累加 ==")
    x = torch.full((10000,), 0.2)
    torch.manual_seed(0)
    near, sto = round_e2m1(x), round_e2m1(x, stochastic=True)
    print("前 10 次  就近", show(near[:10], 1), " 随机", show(sto[:10], 1))
    for n in (10, 100, 1000, 10000):
        print(f"  累加 {n:5d} 次：真值 {0.2 * n:7.1f}  就近 {near[:n].sum():6.1f}  随机 {sto[:n].sum():7.1f}")


def part3():
    print("== 3. 激活的一个通道，16 个 token，第 0 个特别大 ==")
    x = torch.tensor([24.0, 0.8, -0.6, 0.9, 0.5, -0.7, 0.4, 0.9, -0.3, 0.6, 0.8, -0.5, 0.7, 0.2, -0.9, 0.6])
    s = x.abs().max() / 6
    q = round_e2m1(x / s) * s
    print(f"直接量化：scale {s:.2f}  变成 0 的 {int((q == 0).sum())} 个")
    xr = x @ H
    sr = xr.abs().max() / 6
    qr = round_e2m1(xr / sr) * sr
    print("变换后", show(xr, 2), f" scale {sr:.3f}")
    print("量化后", show(qr, 2))
    back = qr @ H.t()
    print("变换回来看", show(back, 2))
    print(f"误差的平方和：直接量化 {((q - x) ** 2).sum():.2f}，先变换 {((back - x) ** 2).sum():.2f}")
    print("H 乘自己的转置是单位阵：", torch.allclose(H @ H.t(), torch.eye(16), atol=1e-6))


def part4():
    print("== 4. 一个线性层：256 个 token，256 → 128 ==")
    torch.manual_seed(0)
    x = torch.randn(256, 256)
    x[::16, :64] *= 30                       # 四分之一的通道，每 16 个 token 有一个特别大
    w = torch.randn(128, 256) * 0.02
    g = torch.randn(256, 128) * 1e-3
    y, dx, dw = x @ w.t(), g @ w, g.t() @ x
    qw, qx = nvfp4_2d(w), nvfp4_1d(rht(x.t()))
    for name, sto in (("就近舍入", False), ("随机舍入", True)):
        dxs = [nvfp4_1d(g, sto) @ qw for _ in range(64)]
        dws = [nvfp4_1d(rht(g.t()), sto) @ qx.t() for _ in range(64)]
        print(f"  g {name}：dx 一次 {rel(dxs[0], dx):.1%}，平均 64 次 {rel(sum(dxs) / 64, dx):.1%}；"
              f"dw 一次 {rel(dws[0], dw):.1%}，平均 64 次 {rel(sum(dws) / 64, dw):.1%}")
    print(f"  y 的误差 {rel(nvfp4_1d(x) @ qw.t(), y):.1%}")
    for name, q in (("不变换", nvfp4_1d(x.t())), ("先变换", qx)):
        print(f"  有大数的通道里，x 变成 0 的：{name} {(q[:64] == 0).float().mean():.0%}")


if __name__ == "__main__":
    part1()
    part2()
    part3()
    part4()
